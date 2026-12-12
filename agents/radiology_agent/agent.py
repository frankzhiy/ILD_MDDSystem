"""影像专科 Agent 初评入口（仅消费 RadiologyView，输出 SpecialistOpinion）。"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, field
import json
from pathlib import Path
from threading import Lock
from typing import Literal, Protocol, get_args

from pydantic import Field
from pydantic_ai import Agent, ModelRetry, RunContext, UsageLimits
from pydantic_ai.models import Model

from agents import load_shared_mental_model
from agents.specialist_runtime import (
    GuidelineRetriever,
    SpecialistRagDeps,
    SpecialistRecheckRunResult,
    SpecialistRunResult,
    align_recheck_result,
    execute_guideline_search,
    format_targeted_queries,
    infer_population_group,
    resolve_effective_max_steps,
    resolve_specialist_model,
    validate_guideline_citations,
    validate_recheck_output,
)
from configs.ct_quant_config import CTQuantConfig
from configs.ct_reader_config import CTReaderConfig
from configs.llm_config import LLMConfig, LLMParams
from schemas.case_views import ClinicalFact, RadiologyView
from schemas.mdd_state import SpecialistRecheckResult, TargetedQuery
from schemas.specialist_opinion import SpecialistOpinion
from tools.ct_input import DicomSeriesInfo, open_ct_session
from tools.ct_metadata import format_scan_metadata, record_visual_geometry
from tools.ct_quant import CTQuantRecord, format_quant_for_prompt, run_ct_quant
from tools.ct_reader.cache import CTObservationRecord
from tools.ct_reader.dicom import CTSeriesInfo
from tools.ct_reader.session import CTReadSession
from tools.ragflow.retrieve import (
    DiagnosticClinicalStage,
    DiseaseDomain,
    RagFlowRetriever,
    RetrievalResult,
    SpecialScenario,
)

# 影像科开放全部 11 个诊断域，按影像形态学模式标准按需查证
RadiologyDiseaseDomain = DiseaseDomain
_RADIOLOGY_ALLOWED_DOMAINS: tuple[RadiologyDiseaseDomain, ...] = get_args(
    RadiologyDiseaseDomain
)

_PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"


class CTReaderSession(Protocol):
    """ct_reader 会话契约，供真实 MLX 会话与单测替身共用。"""

    @property
    def series_info(self) -> CTSeriesInfo: ...

    @property
    def observations(self) -> list[CTObservationRecord]: ...

    def read_overview(self, *, prompt: str | None = None) -> CTObservationRecord: ...

    def ask(self, question: str) -> CTObservationRecord: ...


class RadiologyRunResult(SpecialistRunResult):
    """影像科初评完整产出，含结构化意见、序列元数据、视觉观察、定量清单与检索留痕。"""

    series: DicomSeriesInfo | CTSeriesInfo | None = None
    ct_trace: list[CTObservationRecord] = Field(default_factory=list)
    ct_quant: CTQuantRecord | None = None


class RadiologyRecheckRunResult(SpecialistRecheckRunResult):
    """影像科 Pass 2 复核产出，含逐条答复、更新后意见与本轮新增 CT 观察、定量清单及检索留痕。"""

    series: DicomSeriesInfo | CTSeriesInfo | None = None
    ct_trace: list[CTObservationRecord] = Field(default_factory=list)
    ct_quant: CTQuantRecord | None = None


@dataclass
class RadiologyDeps(SpecialistRagDeps):
    """影像科单次运行的工具依赖与留痕容器。"""

    ct_session: CTReaderSession | None = None
    ct_trace: list[CTObservationRecord] = field(default_factory=list)
    quant_record: CTQuantRecord | None = None
    prior_imaging_facts: list[ClinicalFact] = field(default_factory=list)
    max_ct_probes: int = 3
    ct_probe_count: int = 0
    on_progress: Callable[[str], None] | None = None
    _ct_lock: Lock = field(default_factory=Lock, repr=False)


def _prompt_files(
    *,
    has_ct: bool,
    mode: Literal["initial", "recheck"] = "initial",
) -> tuple[str, ...]:
    task_file = "initial_review.md" if mode == "initial" else "recheck_review.md"
    files = ["clinical_reasoning.md"]
    if has_ct:
        files.append("ct_tool.md")
        if mode == "recheck":
            files.append("ct_probe.md")
    return (*files, "rag_tool.md", task_file)


def build_system_prompt(
    *,
    has_ct: bool = True,
    mode: Literal["initial", "recheck"] = "initial",
) -> str:
    """拼接全队静态规约与影像科模块化提示词。"""
    sections = [
        load_shared_mental_model(),
        *[
            (_PROMPTS_DIR / filename).read_text(encoding="utf-8").strip()
            for filename in _prompt_files(has_ct=has_ct, mode=mode)
        ],
    ]
    return "\n\n".join(sections)


def _validate_ct_ids(
    referenced_ids: Sequence[str],
    ct_trace: Sequence[CTObservationRecord],
    prior_imaging_facts: Sequence[ClinicalFact] = (),
    quant_record: CTQuantRecord | None = None,
) -> None:
    """校验所有事实引用仅来自真实产生过的 CT* 观察编号、Q1 定量编号或既往历史影像事实编号。"""
    valid_ids = {record.obs_id for record in ct_trace} | {
        fact.fact_id for fact in prior_imaging_facts
    }
    if quant_record is not None:
        valid_ids.add(quant_record.obs_id)
    unknown_ids = sorted(set(referenced_ids) - valid_ids)
    if unknown_ids:
        if not valid_ids:
            raise ModelRetry(
                f"当前未提供任何胸部 CT 影像或既往历史影像记录，不存在可引用的事实编号: {unknown_ids}。"
                "请清空 supporting_fact_ids。"
            )
        raise ModelRetry(
            f"存在未产生过的影像事实编号: {unknown_ids}。"
            f"仅允许引用真实返回过的 CT 观察编号、定量测量编号或既往历史影像事实编号: {sorted(valid_ids)}。"
        )


def _opinion_ct_ids(opinion: SpecialistOpinion) -> list[str]:
    return [
        fid
        for item in opinion.reasoning_chain
        for fid in item.supporting_fact_ids
    ] + [
        fid
        for candidate in opinion.differential_diagnoses
        for fid in candidate.supporting_fact_ids
    ]


def _validate_ct_citations(
    output: SpecialistOpinion,
    ct_trace: Sequence[CTObservationRecord],
    prior_imaging_facts: Sequence[ClinicalFact] = (),
    quant_record: CTQuantRecord | None = None,
) -> SpecialistOpinion:
    """校验初评意见所有 supporting_fact_ids 仅引用真实 CT* 观察编号、Q1 定量编号或 I* 既往历史影像编号。"""
    _validate_ct_ids(
        _opinion_ct_ids(output), ct_trace, prior_imaging_facts, quant_record
    )
    return output


def _register_radiology_tools(
    agent: Agent[RadiologyDeps, SpecialistOpinion] | Agent[RadiologyDeps, SpecialistRecheckResult],
    *,
    allow_ct_probe: bool,
) -> None:
    if allow_ct_probe:

        @agent.tool
        def inspect_ct(ctx: RunContext[RadiologyDeps], question: str) -> str:
            """向 3D CT 视觉工具发起聚焦英文客观征象追问以核查细节。

            Args:
                question: 简短、聚焦的英文客观征象问句（每次聚焦 1 到 2 个明确观察点），禁止带入疾病名称或诱导性结论。
            """
            clean_question = question.strip()
            if not clean_question:
                raise ModelRetry("追问内容不能为空，请提供聚焦的英文客观影像征象问题。")
            assert ctx.deps.ct_session is not None
            with ctx.deps._ct_lock:
                if ctx.deps.ct_probe_count >= ctx.deps.max_ct_probes:
                    raise ModelRetry(
                        "已达到本轮影像追问上限，请基于已有 CT 观察编号完成影像评估。"
                    )
                if ctx.deps.on_progress is not None:
                    ctx.deps.on_progress(f"影像追问：{clean_question}")
                record = ctx.deps.ct_session.ask(clean_question)
                ctx.deps.ct_probe_count += 1
                ctx.deps.ct_trace.append(record)
            return f"[{record.obs_id}]\n{record.text}"

    @agent.tool
    def search_guidelines(
        ctx: RunContext[RadiologyDeps],
        query: str,
        disease_domains: list[RadiologyDiseaseDomain],
        special_scenarios: list[SpecialScenario] | None = None,
        clinical_stages: list[DiagnosticClinicalStage] | None = None,
    ) -> str:
        """检索 ILD 胸部 HRCT 影像诊断与检查判读指南片段。

        Args:
            query: 影像检索问句，聚焦 HRCT 征象定义、影像模式分级标准或鉴别要点，建议同时包含中英文核心放射学术语。
            disease_domains: 必传非空列表；查通用术语、多学科分类或检查规范传 ["通用ILD"]，查特定病种 HRCT 模式标准按当前影像疑点选择对应疾病领域。
            special_scenarios: 可选特殊情境过滤，仅在指向明确时传入，非必要不叠加以免过度收窄。
            clinical_stages: 可选诊断阶段过滤，仅在明确聚焦筛查或检查判读时传入，通常可留空以免过度筛选。
        """
        if ctx.deps.on_progress is not None:
            ctx.deps.on_progress(f"指南检索：{query}")
        return execute_guideline_search(
            ctx.deps,
            query=query,
            disease_domains=disease_domains,
            allowed_domains=_RADIOLOGY_ALLOWED_DOMAINS,
            special_scenarios=special_scenarios,
            clinical_stages=clinical_stages,
            empty_domains_hint=(
                "disease_domains 不能为空，请至少指定 1 个与当前影像疑点最相关的疾病领域；"
                "检索通用 HRCT 术语、多学科分类或检查规范时请传 ['通用ILD']。"
            ),
        )


def _build_agent(
    model: Model,
    *,
    has_ct: bool,
) -> Agent[RadiologyDeps, SpecialistOpinion]:
    agent = Agent(
        model=model,
        deps_type=RadiologyDeps,
        output_type=SpecialistOpinion,
        system_prompt=build_system_prompt(has_ct=has_ct, mode="initial"),
    )
    _register_radiology_tools(agent, allow_ct_probe=False)

    @agent.output_validator
    def _validate_outputs(
        ctx: RunContext[RadiologyDeps],
        output: SpecialistOpinion,
    ) -> SpecialistOpinion:
        validated = validate_guideline_citations(output, ctx.deps.retrieval_trace)
        return _validate_ct_citations(
            validated,
            ctx.deps.ct_trace,
            ctx.deps.prior_imaging_facts,
            ctx.deps.quant_record,
        )

    return agent


def _build_recheck_agent(
    model: Model,
    *,
    has_ct: bool,
    prior_ct_trace: Sequence[CTObservationRecord],
    prior_retrieval_trace: Sequence[RetrievalResult],
    queries: Sequence[TargetedQuery],
) -> Agent[RadiologyDeps, SpecialistRecheckResult]:
    agent = Agent(
        model=model,
        deps_type=RadiologyDeps,
        output_type=SpecialistRecheckResult,
        system_prompt=build_system_prompt(has_ct=has_ct, mode="recheck"),
    )
    _register_radiology_tools(agent, allow_ct_probe=has_ct)

    @agent.output_validator
    def _validate_outputs(
        ctx: RunContext[RadiologyDeps],
        output: SpecialistRecheckResult,
    ) -> SpecialistRecheckResult:
        validated = validate_recheck_output(
            output,
            expected_queries=queries,
            retrieval_traces=[*prior_retrieval_trace, *ctx.deps.retrieval_trace],
        )
        all_ct_ids = [
            fid for resp in validated.responses for fid in resp.supporting_fact_ids
        ] + _opinion_ct_ids(validated.updated_opinion)
        _validate_ct_ids(
            all_ct_ids,
            [*prior_ct_trace, *ctx.deps.ct_trace],
            ctx.deps.prior_imaging_facts,
            ctx.deps.quant_record,
        )
        if has_ct and ctx.deps.max_ct_probes > 0:
            new_ct_ids = {rec.obs_id for rec in ctx.deps.ct_trace}
            direct_non_probe_ids = {
                fact.fact_id for fact in ctx.deps.prior_imaging_facts
            }
            if ctx.deps.quant_record is not None:
                direct_non_probe_ids.add(ctx.deps.quant_record.obs_id)
            for resp in validated.responses:
                if resp.status not in ("confirmed", "excluded"):
                    continue
                if not resp.supporting_fact_ids:
                    raise ModelRetry(
                        f"核查请求 {resp.query_id} 给出 {resp.status!r} 结论时，"
                        "必须提供支撑依据编号；若未调用工具核查本次 CT 或受条件限制无法判读，"
                        "请先调用 inspect_ct 核实或改判为 limited_by_exam / not_recorded。"
                    )
                refs = set(resp.supporting_fact_ids)
                purely_direct = refs.issubset(direct_non_probe_ids)
                if not purely_direct and not (refs & new_ct_ids):
                    raise ModelRetry(
                        f"核查请求 {resp.query_id} 涉及本次胸部 CT 判读并给出 {resp.status!r} 结论，"
                        "但仅引用了初评旧观察而未调用 inspect_ct 进行 Pass 2 定向看片。"
                        "请先调用 inspect_ct 核查目标征象并引用本轮新产生的 CT 观察编号；"
                        "若因扫描条件受限无法判断，请改判为 limited_by_exam。"
                    )
        return validated

    return agent


def _format_prior_imaging(view: RadiologyView) -> str:
    """格式化带时间的既往历史影像文字记录（若无可比文字则显式说明）。"""
    if not view.prior_imaging_facts:
        return "prior_imaging_facts: 未提供既往历史影像文字记录"
    payload = [fact.model_dump() for fact in view.prior_imaging_facts]
    return "prior_imaging_facts:\n" + json.dumps(payload, ensure_ascii=False, indent=2)


def _format_quant_block(quant_record: CTQuantRecord | None) -> str:
    if quant_record is None:
        return ""
    return f"ct_quant_measurements:\n{format_quant_for_prompt(quant_record)}"


def _build_user_prompt(
    case_id: str,
    view: RadiologyView,
    series: CTSeriesInfo | None,
    overview: CTObservationRecord | None,
    quant_record: CTQuantRecord | None = None,
) -> str:
    anchors_json = view.base_anchors.model_dump_json(indent=2)
    prior_block = _format_prior_imaging(view)
    if overview is None:
        return (
            f"case_id: {case_id}\n\n"
            f"base_anchors:\n{anchors_json}\n\n"
            f"{prior_block}\n\n"
            "chest_hrct: 未提供本次胸部 HRCT 影像（hrct_dicom_path 为空）。"
        )

    assert series is not None
    parts = [
        f"case_id: {case_id}",
        f"base_anchors:\n{anchors_json}",
        prior_block,
        "scan_metadata:\n" + format_scan_metadata(series, [overview], quant_record),
        f"ct_observations:\n[{overview.obs_id}]\n{overview.text}",
    ]
    quant_block = _format_quant_block(quant_record)
    if quant_block:
        parts.append(quant_block)
    return "\n\n".join(parts)


def run_radiology_review(
    case_id: str,
    view: RadiologyView,
    *,
    model: Model | None = None,
    config: LLMConfig | LLMParams | None = None,
    retriever: GuidelineRetriever | None = None,
    ct_session: CTReaderSession | None = None,
    ct_config: CTReaderConfig | None = None,
    use_ct_cache: bool = True,
    quant_record: CTQuantRecord | None = None,
    quant_config: CTQuantConfig | None = None,
    use_quant_cache: bool = True,
    max_steps: int | None = None,
    on_progress: Callable[[str], None] | None = None,
) -> RadiologyRunResult:
    """执行影像专科独立初评，返回强校验 SpecialistOpinion 及视觉、定量与检索留痕。"""
    resolved_model, params = resolve_specialist_model("radiology", model, config)
    effective_max_steps = resolve_effective_max_steps("radiology", params, max_steps)

    has_dicom_path = view.hrct_dicom_path is not None and bool(view.hrct_dicom_path.strip())
    has_ct = ct_session is not None or has_dicom_path

    # 先独立跑完 3D 定量分割与几何测量（子进程退出释放显存），再开启 3D 视觉盲读（CT1）
    active_quant = quant_record
    if active_quant is None and ct_session is None and has_dicom_path:
        assert view.hrct_dicom_path is not None
        if on_progress is not None:
            on_progress("正在进行 3D CT 定量分割与几何测量（Q1）……")
        active_quant = run_ct_quant(
            view.hrct_dicom_path,
            config=quant_config,
            use_cache=use_quant_cache,
        )

    agent = _build_agent(resolved_model, has_ct=has_ct)
    population_group = infer_population_group(view.base_anchors.age)

    rag_cm = nullcontext(retriever) if retriever is not None else RagFlowRetriever()
    if has_ct:
        if ct_session is not None:
            ct_cm = nullcontext(ct_session)
        else:
            assert view.hrct_dicom_path is not None
            ct_cm = open_ct_session(
                view.hrct_dicom_path,
                config=ct_config,
                use_cache=use_ct_cache,
            )
    else:
        ct_cm = nullcontext(None)

    with rag_cm as active_retriever, ct_cm as active_ct:
        series_info: CTSeriesInfo | None = None
        overview: CTObservationRecord | None = None
        ct_trace: list[CTObservationRecord] = []

        if active_ct is not None:
            if on_progress is not None:
                on_progress("正在进行基线全胸 CT 视觉观察（CT1）……")
            series_info = active_ct.series_info
            prompt = (_PROMPTS_DIR / "ct_overview.md").read_text(encoding="utf-8").strip()
            overview = active_ct.read_overview(prompt=prompt)
            if isinstance(active_ct, CTReadSession):
                overview = record_visual_geometry(overview)
            ct_trace.append(overview)

        deps = RadiologyDeps(
            retriever=active_retriever,
            population_group=population_group,
            ct_trace=ct_trace,
            quant_record=active_quant,
            prior_imaging_facts=list(view.prior_imaging_facts),
            on_progress=on_progress,
        )
        user_prompt = _build_user_prompt(
            case_id, view, series_info, overview, active_quant
        )
        if on_progress is not None:
            on_progress("影像科正在融合观察结果、定量测量与指南标准……")
        run_result = agent.run_sync(
            user_prompt,
            deps=deps,
            model_settings=params.model_settings(),
            usage_limits=UsageLimits(request_limit=effective_max_steps),
        )

    opinion = run_result.output.model_copy(
        update={"case_id": case_id, "specialty": "radiology"}
    )
    return RadiologyRunResult(
        opinion=opinion,
        series=series_info,
        ct_trace=list(deps.ct_trace),
        ct_quant=active_quant,
        retrieval_trace=list(deps.retrieval_trace),
    )


def _build_recheck_user_prompt(
    case_id: str,
    view: RadiologyView,
    series: CTSeriesInfo | None,
    prior_ct_trace: Sequence[CTObservationRecord],
    prior_opinion: SpecialistOpinion,
    queries: Sequence[TargetedQuery],
    quant_record: CTQuantRecord | None = None,
) -> str:
    anchors_json = view.base_anchors.model_dump_json(indent=2)
    scan_block = "scan_metadata:\n" + format_scan_metadata(series, prior_ct_trace, quant_record)
    obs_block = "\n\n".join(f"[{rec.obs_id}]\n{rec.text}" for rec in prior_ct_trace)
    prior_block = _format_prior_imaging(view)
    parts = [
        f"case_id: {case_id}",
        f"base_anchors:\n{anchors_json}",
        prior_block,
        scan_block,
        f"prior_ct_observations:\n{obs_block}",
    ]
    quant_block = _format_quant_block(quant_record)
    if quant_block:
        parts.append(quant_block)
    parts.extend(
        [
            f"prior_radiology_opinion:\n{prior_opinion.model_dump_json(indent=2)}",
            f"targeted_queries:\n{format_targeted_queries(queries)}",
        ]
    )
    return "\n\n".join(parts)


def run_radiology_recheck(
    case_id: str,
    view: RadiologyView,
    *,
    prior_opinion: SpecialistOpinion,
    prior_ct_trace: Sequence[CTObservationRecord],
    queries: Sequence[TargetedQuery],
    prior_retrieval_trace: Sequence[RetrievalResult] = (),
    series: CTSeriesInfo | None = None,
    quant_record: CTQuantRecord | None = None,
    model: Model | None = None,
    config: LLMConfig | LLMParams | None = None,
    retriever: GuidelineRetriever | None = None,
    ct_session: CTReaderSession | None = None,
    max_steps: int | None = None,
    max_ct_probes: int = 3,
    on_progress: Callable[[str], None] | None = None,
) -> RadiologyRecheckRunResult:
    """执行影像专科 Pass 2 定向复核，复用现有 CT 会话与定量测量结果并更新影像评估意见。"""
    if not queries:
        raise ValueError("queries 不能为空")
    if max_ct_probes < 0:
        raise ValueError("max_ct_probes 不能为负数")
    if ct_session is None and not prior_ct_trace:
        raise ValueError("影像 Pass 2 复核需要有效 CT 会话或既往 CT 观察记录")

    resolved_model, params = resolve_specialist_model("radiology", model, config)
    effective_max_steps = resolve_effective_max_steps("radiology", params, max_steps)

    has_ct = ct_session is not None
    effective_series = series or (ct_session.series_info if ct_session is not None else None)
    agent = _build_recheck_agent(
        resolved_model,
        has_ct=has_ct,
        prior_ct_trace=prior_ct_trace,
        prior_retrieval_trace=prior_retrieval_trace,
        queries=queries,
    )
    population_group = infer_population_group(view.base_anchors.age)
    rag_cm = nullcontext(retriever) if retriever is not None else RagFlowRetriever()

    with rag_cm as active_retriever:
        deps = RadiologyDeps(
            retriever=active_retriever,
            population_group=population_group,
            ct_session=ct_session,
            ct_trace=[],
            quant_record=quant_record,
            prior_imaging_facts=list(view.prior_imaging_facts),
            max_ct_probes=max_ct_probes,
            on_progress=on_progress,
        )
        user_prompt = _build_recheck_user_prompt(
            case_id,
            view,
            effective_series,
            prior_ct_trace,
            prior_opinion,
            queries,
            quant_record=quant_record,
        )
        if on_progress is not None:
            on_progress("影像科正在开展 Pass 2 定向核查……")
        run_result = agent.run_sync(
            user_prompt,
            deps=deps,
            model_settings=params.model_settings(),
            usage_limits=UsageLimits(request_limit=effective_max_steps),
        )

    aligned = align_recheck_result(
        run_result.output,
        case_id=case_id,
        specialty="radiology",
    )
    return RadiologyRecheckRunResult(
        result=aligned,
        series=effective_series,
        ct_trace=list(deps.ct_trace),
        ct_quant=quant_record,
        retrieval_trace=list(deps.retrieval_trace),
    )
