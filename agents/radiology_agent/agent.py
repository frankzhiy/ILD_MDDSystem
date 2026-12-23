"""影像专科 Agent 初评入口（仅消费 RadiologyView，输出 SpecialistOpinion）。"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Protocol, get_args

from pydantic import Field
from pydantic_ai import Agent, ModelRetry, RunContext, UsageLimits
from pydantic_ai.models import Model

from agents import load_shared_mental_model
from agents.radiology_agent.reading_sheet import (
    backfill_hrct_reading,
    format_reading_for_prompt,
)
from agents.specialist_runtime import (
    GuidelineRetriever,
    SpecialistRagDeps,
    SpecialistRecheckRunResult,
    SpecialistRunResult,
    align_recheck_result,
    collect_opinion_fact_ids,
    execute_guideline_search,
    format_prior_opinion,
    format_targeted_queries,
    infer_population_group,
    managed_specialist_model,
    resolve_effective_max_steps,
    validate_guideline_citations,
    validate_recheck_output,
)
from configs.ct_quant_config import CTQuantConfig
from configs.ct_reader_config import CTReaderConfig
from configs.llm_config import LLMConfig, LLMParams
from llm.client import run_agent_sync
from schemas.case_views import RadiologyView, normalize_case_id
from schemas.mdd_state import RecheckDraft, SpecialistRecheckResult, TargetedQuery
from schemas.radiology_reading import HRCTReadingRecord
from schemas.specialist_opinion import SpecialistOpinion
from tools.ct_input import DicomSeriesInfo, open_ct_session, research_series
from tools.ct_metadata import format_scan_metadata_for_agent, record_visual_geometry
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


CTRegion = Literal[
    "both lungs", "upper lobes", "lower lobes", "middle lobe", "lingula",
    "right lung", "left lung", "right upper lobe", "right lower lobe", "left upper lobe",
    "left lower lobe", "lung bases", "apices", "subpleural lung", "central lung",
    "airways", "pleura", "mediastinum", "hila", "chest wall", "thorax",
]
CTFinding = Literal[
    "distribution and symmetry", "reticulation", "honeycombing", "traction bronchiectasis",
    "bronchiolectasis", "architectural distortion", "volume loss", "ground-glass opacity",
    "consolidation", "nodules", "centrilobular nodules", "mosaic attenuation", "air trapping",
    "three-density sign", "cysts", "emphysema", "subpleural sparing", "septal thickening",
    "peribronchovascular abnormalities", "airway abnormalities", "pleural abnormality",
    "effusion", "calcifications", "lymphadenopathy", "esophageal abnormalities",
    "vascular abnormalities", "cardiac abnormalities", "extrapulmonary findings",
    "focal abnormality", "parenchymal abnormalities", "inspiratory quality", "artifacts",
]


def probe_question(
    region: CTRegion,
    finding: CTFinding,
    contrast_finding: CTFinding | None = None,
) -> str:
    """视觉工具只接收由解剖位置与客观观察目标组成的英文中立问题（支持互斥对比式核查）。"""
    if contrast_finding is not None and contrast_finding != finding:
        return (
            f"Compare {finding} versus {contrast_finding} in the {region}. "
            "State in complete sentences whether either, both, or neither is clearly present "
            "or uncertain due to scan limitations, citing location and distinguishing morphological features."
        )
    return (
        f"Evaluate whether {finding} is clearly present, clearly absent, or uncertain due to scan limitations "
        f"in the {region}. Answer in complete sentences naming the finding, its location, morphological features, and any limitations."
    )


class CTReaderSession(Protocol):
    """ct_reader 会话契约，供真实 MLX 会话与单测替身共用。"""

    @property
    def series_info(self) -> CTSeriesInfo: ...

    def read_overview(self, *, prompt: str | None = None) -> CTObservationRecord: ...

    def ask(self, question: str) -> CTObservationRecord: ...


class RadiologyRunResult(SpecialistRunResult):
    """影像科初评完整产出，含结构化意见、后置回填表单、序列元数据、视觉观察、定量清单与检索留痕。"""

    reading_record: HRCTReadingRecord | None = None
    series: DicomSeriesInfo | CTSeriesInfo | None = None
    ct_trace: list[CTObservationRecord] = Field(default_factory=list)
    ct_quant: CTQuantRecord | None = None


class RadiologyRecheckRunResult(SpecialistRecheckRunResult):
    """影像科 Pass 2 复核产出，含逐条答复、更新后意见与回填表单及本轮新增 CT 观察、定量清单与检索留痕。"""

    reading_record: HRCTReadingRecord | None = None
    series: DicomSeriesInfo | CTSeriesInfo | None = None
    ct_trace: list[CTObservationRecord] = Field(default_factory=list)
    ct_quant: CTQuantRecord | None = None


@dataclass
class RadiologyDeps(SpecialistRagDeps):
    """影像科单次运行的工具依赖与留痕容器。"""

    ct_session: CTReaderSession | None = None
    ct_trace: list[CTObservationRecord] = field(default_factory=list)
    quant_record: CTQuantRecord | None = None
    max_ct_probes: int | None = None
    ct_probe_count: int = 0
    on_progress: Callable[[str], None] | None = None


def _load_pass1_probe_prompts() -> list[str]:
    """读取 Pass 1 固定顺序的多维度 CT 预读短问清单。"""
    text = (_PROMPTS_DIR / "ct_pass1_probes.md").read_text(encoding="utf-8")
    return [line.strip() for line in text.splitlines() if line.strip()]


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
    quant_record: CTQuantRecord | None = None,
) -> None:
    """仅接受本次影像实际产生的观察或定量编号。"""
    valid_ids = {record.obs_id for record in ct_trace}
    if quant_record is not None:
        valid_ids.add(quant_record.obs_id)
    unknown_ids = sorted(set(referenced_ids) - valid_ids)
    if unknown_ids:
        if not valid_ids:
            raise ModelRetry(
                f"当前未提供任何胸部 CT 影像，不存在可引用的事实编号: {unknown_ids}。"
                "请清空 supporting_fact_ids。"
            )
        raise ModelRetry(
            f"存在未产生过的影像事实编号: {unknown_ids}。"
            f"仅允许引用真实返回过的 CT 观察编号或定量测量编号: {sorted(valid_ids)}。"
        )


def _validate_ct_citations(
    output: SpecialistOpinion,
    ct_trace: Sequence[CTObservationRecord],
    quant_record: CTQuantRecord | None = None,
) -> SpecialistOpinion:
    _validate_ct_ids(collect_opinion_fact_ids(output), ct_trace, quant_record)
    return output


def _register_radiology_tools(
    agent: Agent[RadiologyDeps, SpecialistOpinion] | Agent[RadiologyDeps, SpecialistRecheckResult],
    *,
    allow_ct_probe: bool,
) -> None:
    if allow_ct_probe:

        # 一个 CT 会话按顺序分配编号。首次加载失败时不再调度后续原生调用。
        @agent.tool(sequential=True)
        def inspect_ct(
            ctx: RunContext[RadiologyDeps],
            region: CTRegion,
            finding: CTFinding,
            contrast_finding: CTFinding | None = None,
        ) -> str:
            """针对 Pass 1 未充分明确或存在前后矛盾的关键疑点，选择解剖区域和客观征象进行聚焦复核；易混淆或冲突征象可传入 contrast_finding 做互斥对比观察。"""
            clean_question = probe_question(region, finding, contrast_finding=contrast_finding)
            assert ctx.deps.ct_session is not None
            if (
                ctx.deps.max_ct_probes is not None
                and ctx.deps.ct_probe_count >= ctx.deps.max_ct_probes
            ):
                return "已达到本轮影像追问上限，请基于已有 CT 观察编号完成影像评估。"
            for existing in ctx.deps.ct_trace:
                if existing.prompt == clean_question:
                    return f"[{existing.obs_id}]\n{existing.text}"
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
    retries: int,
) -> Agent[RadiologyDeps, SpecialistOpinion]:
    agent = Agent(
        model=model,
        deps_type=RadiologyDeps,
        output_type=SpecialistOpinion,
        system_prompt=build_system_prompt(has_ct=has_ct, mode="initial"),
        retries=retries,
    )
    _register_radiology_tools(agent, allow_ct_probe=False)

    @agent.output_validator
    def _validate_outputs(
        ctx: RunContext[RadiologyDeps],
        output: SpecialistOpinion,
    ) -> SpecialistOpinion:
        if not has_ct and output.differential_diagnoses:
            raise ModelRetry("本次缺图，请留空影像候选结论。")
        validated = validate_guideline_citations(output, ctx.deps.retrieval_trace)
        return _validate_ct_citations(
            validated,
            ctx.deps.ct_trace,
            ctx.deps.quant_record,
        )

    return agent


def _build_recheck_agent(
    model: Model,
    *,
    has_ct: bool,
    prior_opinion: SpecialistOpinion,
    prior_ct_trace: Sequence[CTObservationRecord],
    prior_retrieval_trace: Sequence[RetrievalResult],
    queries: Sequence[TargetedQuery],
    retries: int,
) -> Agent[RadiologyDeps, SpecialistRecheckResult]:
    query_by_id = {q.query_id: q for q in queries}
    agent = Agent(
        model=model,
        deps_type=RadiologyDeps,
        output_type=RecheckDraft,
        system_prompt=build_system_prompt(has_ct=has_ct, mode="recheck"),
        retries=retries,
    )
    _register_radiology_tools(agent, allow_ct_probe=has_ct)

    @agent.output_validator
    def _validate_outputs(
        ctx: RunContext[RadiologyDeps],
        output: RecheckDraft,
    ) -> SpecialistRecheckResult:
        validated = validate_recheck_output(
            output,
            prior_opinion=prior_opinion,
            expected_queries=queries,
            retrieval_traces=[*prior_retrieval_trace, *ctx.deps.retrieval_trace],
        )
        all_ct_ids = [
            fid for resp in validated.responses for fid in resp.supporting_fact_ids
        ] + collect_opinion_fact_ids(validated.updated_opinion)
        _validate_ct_ids(
            all_ct_ids,
            [*prior_ct_trace, *ctx.deps.ct_trace],
            ctx.deps.quant_record,
        )
        new_ct_ids = {rec.obs_id for rec in ctx.deps.ct_trace}
        for resp in validated.responses:
            if resp.status not in ("confirmed", "excluded"):
                continue
            refs = set(resp.supporting_fact_ids)
            if not refs:
                raise ModelRetry("确认或排除必须提供对应的影像观察编号")
            query = query_by_id[resp.query_id]
            if query.quantitative_only:
                if not ctx.deps.quant_record or refs != {ctx.deps.quant_record.obs_id}:
                    raise ModelRetry("纯定量核查须引用实际测量编号")
            elif query.intent == "verify_conflict" and not (refs & new_ct_ids):
                raise ModelRetry(
                    f"复核 {resp.query_id} 必须引用本轮新增 CT 观察。无法追问时请说明限制，不能确认或排除。"
                )
        return validated

    return agent


def _format_quant_block(quant_record: CTQuantRecord | None) -> str:
    if quant_record is None:
        return ""
    return f"ct_quant_measurements:\n{format_quant_for_prompt(quant_record)}"


def _build_user_prompt(
    case_id: str,
    view: RadiologyView,
    series: CTSeriesInfo | None,
    ct_trace: Sequence[CTObservationRecord],
    quant_record: CTQuantRecord | None = None,
) -> str:
    anchors_json = view.base_anchors.model_dump_json(indent=2)
    if not ct_trace:
        return (
            f"case_id: {case_id}\n\n"
            f"base_anchors:\n{anchors_json}\n\n"
            "chest_hrct: 未提供本次胸部 HRCT 影像（hrct_dicom_path 为空）。"
        )

    obs_block = "\n\n".join(f"[{rec.obs_id}]\n{rec.text}" for rec in ct_trace)
    parts = [
        f"case_id: {case_id}",
        f"base_anchors:\n{anchors_json}",
        "scan_metadata:\n" + format_scan_metadata_for_agent(series, quant_record),
        f"ct_observations:\n{obs_block}",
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
    quant_record: CTQuantRecord | None = None,
    quant_config: CTQuantConfig | None = None,
    max_steps: int | None = None,
    on_progress: Callable[[str], None] | None = None,
) -> RadiologyRunResult:
    """执行影像专科独立初评，返回强校验 SpecialistOpinion 及视觉、定量与检索留痕。"""
    case_id = normalize_case_id(case_id)
    with managed_specialist_model("radiology", model, config) as (
        resolved_model,
        params,
    ):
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
            )

        agent = _build_agent(
            resolved_model,
            has_ct=has_ct,
            retries=params.max_retries,
        )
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
                )
        else:
            ct_cm = nullcontext(None)

        with rag_cm as active_retriever, ct_cm as active_ct:
            series_info: CTSeriesInfo | None = None
            ct_trace: list[CTObservationRecord] = []

            if active_ct is not None:
                if on_progress is not None:
                    on_progress("正在进行基线全胸 CT 视觉观察（CT1）……")
                series_info = research_series(active_ct.series_info)
                prompt = (_PROMPTS_DIR / "ct_overview.md").read_text(encoding="utf-8").strip()
                overview = active_ct.read_overview(prompt=prompt)
                if isinstance(active_ct, CTReadSession):
                    overview = record_visual_geometry(overview)
                ct_trace.append(overview)
                pass1_probes = _load_pass1_probe_prompts()
                for idx, probe_prompt in enumerate(pass1_probes, start=1):
                    if on_progress is not None:
                        on_progress(f"正在进行基线 CT 多维度预读（{idx}/{len(pass1_probes)}）……")
                    ct_trace.append(active_ct.ask(probe_prompt))

            deps = RadiologyDeps(
                retriever=active_retriever,
                population_group=population_group,
                ct_trace=ct_trace,
                quant_record=active_quant,
                on_progress=on_progress,
            )
            user_prompt = _build_user_prompt(
                case_id, view, series_info, ct_trace, active_quant
            )
            if on_progress is not None:
                on_progress("影像科正在融合观察结果、定量测量与指南标准……")
            run_result = run_agent_sync(
                agent,
                user_prompt,
                deps=deps,
                model_settings=params.model_settings(),
                usage_limits=UsageLimits(request_limit=effective_max_steps),
                on_progress=on_progress,
                label="radiology",
            )

        opinion = run_result.output.model_copy(
            update={"case_id": case_id, "specialty": "radiology"}
        )
        reading_record: HRCTReadingRecord | None = None
        if deps.ct_trace:
            if on_progress is not None:
                on_progress("正在回填医生审阅结构化阅片表单……")
            reading_record = backfill_hrct_reading(
                case_id=case_id,
                view=view,
                series=series_info,
                ct_trace=deps.ct_trace,
                quant_record=active_quant,
                opinion=opinion,
                model=resolved_model,
                params=params,
                on_progress=on_progress,
            )

    return RadiologyRunResult(
        opinion=opinion,
        reading_record=reading_record,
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
    prior_reading: HRCTReadingRecord | None = None,
) -> str:
    anchors_json = view.base_anchors.model_dump_json(indent=2)
    scan_block = "scan_metadata:\n" + format_scan_metadata_for_agent(series, quant_record)
    obs_block = "\n\n".join(f"[{rec.obs_id}]\n{rec.text}" for rec in prior_ct_trace)
    parts = [
        f"case_id: {case_id}",
        f"base_anchors:\n{anchors_json}",
        scan_block,
        f"prior_ct_observations:\n{obs_block}",
    ]
    quant_block = _format_quant_block(quant_record)
    if quant_block:
        parts.append(quant_block)
    if prior_reading is not None:
        parts.append(
            f"prior_hrct_reading_record:\n{format_reading_for_prompt(prior_reading)}"
        )
    parts.extend(
        [
            f"prior_radiology_opinion:\n{format_prior_opinion(prior_opinion)}",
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
    prior_reading: HRCTReadingRecord | None = None,
    prior_retrieval_trace: Sequence[RetrievalResult] = (),
    series: CTSeriesInfo | None = None,
    quant_record: CTQuantRecord | None = None,
    model: Model | None = None,
    config: LLMConfig | LLMParams | None = None,
    retriever: GuidelineRetriever | None = None,
    ct_session: CTReaderSession | None = None,
    max_steps: int | None = None,
    max_ct_probes: int | None = None,
    run_backfill: bool = True,
    on_progress: Callable[[str], None] | None = None,
) -> RadiologyRecheckRunResult:
    """执行影像专科 Pass 2 定向复核，复用现有 CT 会话与定量测量结果并更新影像评估意见与后置表单。"""
    if not queries:
        raise ValueError("queries 不能为空")
    if max_ct_probes is not None and max_ct_probes < 0:
        raise ValueError("max_ct_probes 不能为负数")
    if ct_session is None and not prior_ct_trace:
        raise ValueError("影像 Pass 2 复核需要有效 CT 会话或本次初评 CT 观察记录")

    case_id = normalize_case_id(case_id)
    with managed_specialist_model("radiology", model, config) as (
        resolved_model,
        params,
    ):
        effective_max_steps = resolve_effective_max_steps("radiology", params, max_steps)

        has_ct = ct_session is not None
        effective_series = series or (ct_session.series_info if ct_session is not None else None)
        if effective_series:
            effective_series = research_series(effective_series)
        agent = _build_recheck_agent(
            resolved_model,
            has_ct=has_ct and (max_ct_probes is None or max_ct_probes > 0),
            prior_opinion=prior_opinion,
            prior_ct_trace=prior_ct_trace,
            prior_retrieval_trace=prior_retrieval_trace,
            queries=queries,
            retries=params.max_retries,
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
                prior_reading=prior_reading,
            )
            if on_progress is not None:
                on_progress("影像科正在开展 Pass 2 定向核查……")
            run_result = run_agent_sync(
                agent,
                user_prompt,
                deps=deps,
                model_settings=params.model_settings(),
                usage_limits=UsageLimits(request_limit=effective_max_steps),
                on_progress=on_progress,
                label="radiology:recheck",
                validated_type=SpecialistRecheckResult,
            )

        aligned = align_recheck_result(
            run_result.output,
            case_id=case_id,
            specialty="radiology",
        )
        reading_record = prior_reading
        if has_ct and run_backfill:
            if on_progress is not None:
                on_progress("正在同步更新医生审阅结构化阅片表单……")
            reading_record = backfill_hrct_reading(
                case_id=case_id,
                view=view,
                series=effective_series,
                ct_trace=[*prior_ct_trace, *deps.ct_trace],
                quant_record=quant_record,
                opinion=aligned.updated_opinion,
                model=resolved_model,
                params=params,
                prior_reading=prior_reading,
                recheck_queries=queries,
                recheck_responses=aligned.responses,
                on_progress=on_progress,
            )

    return RadiologyRecheckRunResult(
        result=aligned,
        reading_record=reading_record,
        series=effective_series,
        ct_trace=list(deps.ct_trace),
        ct_quant=quant_record,
        retrieval_trace=list(deps.retrieval_trace),
    )
