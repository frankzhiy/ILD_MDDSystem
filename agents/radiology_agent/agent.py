"""影像专科 Agent 初评入口（仅消费 RadiologyView，输出 SpecialistOpinion）。"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Literal, Protocol, get_args

from pydantic import BaseModel, ConfigDict, Field, PositiveInt
from pydantic_ai import Agent, ModelRetry, RunContext, ToolDefinition, UsageLimits
from pydantic_ai.models import Model

from agents import load_shared_mental_model
from agents.radiology_agent.fixed_reading import SeriesSelection, read_fixed, validate_fixed_reading
from agents.radiology_agent.observations import observe, source_ref
from agents.specialist_runtime import (
    fact_choices,
    guideline_choices,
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
    validate_pending_status,
    validate_recheck_output,
)
from configs.ct_quant_config import CTQuantConfig
from configs.ct_reader_config import CTReaderConfig
from configs.llm_config import LLMConfig, LLMParams
from llm.client import current_exploration, run_agent_sync
from schemas.case_views import RadiologyView, normalize_case_id
from schemas.comparison import check_pattern_question
from schemas.mdd_state import QueryResponse, RecheckDraft, SpecialistRecheckResult, TargetedQuery
from schemas.radiology_reading import CT_OBSERVATION_ID, ScanPhaseAnnotation
from schemas.specialist_opinion import EvidenceGap, GuidelineCitation, ObjectiveFinding, SpecialistOpinion
from schemas.ct_observation import VisualObservation
from tools.ct_input import CTStudySession, DicomSeriesInfo, open_ct_session, research_series
from tools.ct_metadata import (
    ct_view_status,
    describe_ct_views,
    format_observations,
    format_scan_metadata_for_agent,
    is_usable_observation,
)
from tools.ct_quant import CTQuantRecord, format_quant_for_prompt, run_ct_quant
from tools.ct_reader.cache import CTObservationRecord
from tools.ct_reader.dicom import CTSeriesInfo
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
    "air bronchogram", "bullae", "cyst wall", "vascular displacement", "pulmonary artery caliber",
    "focal abnormality", "parenchymal abnormalities", "inspiratory quality", "artifacts",
    "expiratory quality", "reversed halo sign", "tree-in-bud opacities", "cavitation",
    "pleural plaques", "pleural thickening", "wall thickness", "esophageal dilatation",
]


CTDetail = Literal[
    "size, count and morphology", "wall thickness and shape", "margins and internal density",
    "lobar distribution and relative extent", "spatial overlap and separation",
    "reticulation coarseness and distribution", "airway distortion and continuity",
    "number of layers, wall thickness, diameter and arrangement", "internal density and relationship to reticulation",
    "air bronchograms and distribution", "lobular position, distribution and density",
    "relationship to the pleural surface", "expiratory phase and lobular extent",
    "airway continuity", "extent outside regions of fibrosis", "image quality and coverage",
]


def probe_question(
    region: CTRegion,
    finding: CTFinding,
    contrast_finding: CTFinding | None = None,
    detail: CTDetail | None = None,
) -> str:
    """视觉工具只接收由解剖位置与客观观察目标组成的英文中立问题（支持互斥对比式核查）。"""
    if detail:
        target = f"{finding} and {contrast_finding}" if contrast_finding and contrast_finding != finding else finding
        return (
            f"In complete sentences, evaluate {target} in {region} on this chest CT, "
            f"focusing specifically on {detail}. "
            "Describe what is directly visible, including location, and state what is absent or cannot be assessed."
        )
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
    """影像科初评完整产出，含独立署名模式候选、序列元数据、视觉观察、定量清单与检索留痕。"""

    series: DicomSeriesInfo | CTSeriesInfo | None = None
    ct_trace: list[VisualObservation] = Field(default_factory=list)
    ct_quant: CTQuantRecord | None = None


class RadiologyRecheckRunResult(SpecialistRecheckRunResult):
    """定向复核产出，保留独立初评候选与本轮答复、证据更新。"""

    series: DicomSeriesInfo | CTSeriesInfo | None = None
    ct_trace: list[VisualObservation] = Field(default_factory=list)
    ct_quant: CTQuantRecord | None = None
    catalog_only: bool = False


class ObservationUpdate(BaseModel):
    """影像复核只登记可以追溯的所见、撤回和资料限制。"""

    model_config = ConfigDict(extra="forbid")
    objective_findings: list[ObjectiveFinding] = Field(default_factory=list, description="仅登记新增或更正的客观所见。")
    withdrawn_findings: list[PositiveInt] = Field(default_factory=list, description="更正旧所见时列其原始序号。")
    evidence_gaps: list[EvidenceGap] | None = Field(default=None, description="仅缺口改变时提交完整列表。")
    cited_guidelines: list[GuidelineCitation] = Field(default_factory=list)


class ObservationReply(BaseModel):
    """封闭影像复核的写入范围，保留公共复核契约的逐问答复。"""

    model_config = ConfigDict(extra="forbid")
    responses: list[QueryResponse]
    updated_opinion: ObservationUpdate = Field(default_factory=ObservationUpdate)


@dataclass
class RadiologyDeps(SpecialistRagDeps):
    """影像科单次运行的工具依赖与留痕容器。"""

    ct_session: CTReaderSession | None = None
    ct_trace: list[VisualObservation] = field(default_factory=list)
    quant_record: CTQuantRecord | None = None
    max_ct_probes: int | None = None
    ct_probe_count: int = 0
    prior_ct_trace: Sequence[CTObservationRecord] = ()
    query_ids: tuple[str, ...] = ()
    required_series: dict[str, tuple[ScanPhaseAnnotation, set[str]]] = field(default_factory=dict)
    on_progress: Callable[[str], None] | None = None

    def restore_observations(self, records: list[VisualObservation]) -> None:
        assert self.ct_session is not None
        if records[0].kind == "overview" and isinstance(self.ct_session, CTStudySession):
            if self.ct_session.series_info.alternatives:
                self.ct_session.select_primary(records[0].series_ref)
        for record in records:
            source_ref(self.ct_session, record.series_ref)
        if self.ct_trace and records[0].text != self.ct_trace[0].text:
            raise ValueError("断点与本次全胸观察不一致")
        self.ct_trace[:] = records


def _prompt_files(
    *,
    has_ct: bool,
    mode: Literal["initial", "recheck"] = "initial",
) -> tuple[str, ...]:
    task_file = "initial_review.md" if mode == "initial" else "recheck_review.md"
    files = ["clinical_reasoning.md"] if mode == "initial" else ["review_findings.md"]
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


def _ct_ids(trace, quant_record):
    ids = {record.obs_id for record in trace if is_usable_observation(record)}
    if quant_record is not None:
        ids.add(quant_record.obs_id)
    return ids


def _validate_ct_ids(
    referenced_ids: Sequence[str],
    ct_trace: Sequence[CTObservationRecord],
    quant_record: CTQuantRecord | None = None,
) -> None:
    """仅接受本次影像实际产生的观察或定量编号。"""
    valid_ids = _ct_ids(ct_trace, quant_record)
    unknown_ids = sorted(set(referenced_ids) - valid_ids)
    if unknown_ids:
        if not valid_ids:
            raise ModelRetry(
                f"当前没有可引用的有效观察或测量，以下编号不能作为依据: {unknown_ids}。"
                "请清空 supporting_fact_ids。"
            )
        raise ModelRetry(
            f"存在未产生过的影像事实编号: {unknown_ids}。"
            f"仅允许引用真实返回过的 CT 观察编号或定量测量编号: {sorted(valid_ids)}。"
        )


def validate_initial_image_evidence(opinion: SpecialistOpinion) -> None:
    """团队只看已登记的 CT 所见及独立共享的 Q1。复核可撤回原始所见。"""
    visible = {
        fid for finding in opinion.objective_findings if finding.finding.strip()
        for fid in finding.supporting_fact_ids
    }
    missing = {fid for fid in collect_opinion_fact_ids(opinion) if CT_OBSERVATION_ID.fullmatch(fid)} - visible
    if missing:
        raise ValueError(
            f"团队无法核对 {sorted(missing)}。请在 objective_findings 登记相应的客观所见及其原编号，"
            "或删除无对应所见的引用。"
        )


def _validate_initial_opinion(
    output: SpecialistOpinion,
    ct_trace: Sequence[CTObservationRecord],
    quant_record: CTQuantRecord | None = None,
) -> SpecialistOpinion:
    _validate_ct_ids(collect_opinion_fact_ids(output), ct_trace, quant_record)
    try:
        validate_initial_image_evidence(output)
        check_pattern_question(output.clinical_summary, output.pattern_candidates[:1])
        for entry in output.differential_diagnoses:
            check_pattern_question(entry.diagnosis, output.pattern_candidates)
    except ValueError as exc:
        raise ModelRetry(f"{exc}。临床摘要可只写客观所见，模式鉴别放在 pattern_comparisons，病因名称中不追加模式。") from exc
    return output


def _series_refs(info: DicomSeriesInfo) -> list[str]:
    return [info.parameters.reference, *(s.reference for s in info.alternatives)]


async def _prepare_inspect_ct(ctx: RunContext[RadiologyDeps], tool: ToolDefinition) -> ToolDefinition | None:
    """只对复核开放本批可答问题。单个问题可由程序绑定。"""
    if (current_exploration.get() is not None and ctx.deps.max_ct_probes is not None
            and ctx.deps.ct_probe_count >= ctx.deps.max_ct_probes):
        return None
    schema = tool.parameters_json_schema.copy()
    properties = schema["properties"] = schema["properties"].copy()
    ids = ctx.deps.query_ids
    if not ids:
        return None
    properties["query_id"] = {"type": "string", "enum": list(ids)}
    required = schema["required"] = list(schema.get("required", ()))
    if len(ids) > 1:
        required.append("query_id")
    choices = {
        key: sorted(refs) for key, (_, refs) in ctx.deps.required_series.items()
        if key in ids and len(refs) > 1
    }
    if choices:
        properties["series_ref"] = {
            "type": "string", "enum": _series_refs(ctx.deps.ct_session.series_info),
            "description": f"以下问题有多套图像，须逐问选择相应序列代号。其他问题可省略。{choices}",
        }
        if len(choices) == len(ids):
            required.append("series_ref")
    return replace(tool, parameters_json_schema=schema)


def _register_radiology_tools(
    agent: Agent[RadiologyDeps, SpecialistOpinion] | Agent[RadiologyDeps, SpecialistRecheckResult],
    *,
    allow_ct_probe: bool,
) -> None:
    if allow_ct_probe:

        # 一个 CT 会话按顺序分配编号。首次加载失败时不再调度后续原生调用。
        @agent.tool(sequential=True, prepare=_prepare_inspect_ct)
        def inspect_ct(
            ctx: RunContext[RadiologyDeps],
            region: CTRegion,
            finding: CTFinding,
            contrast_finding: CTFinding | None = None,
            detail: CTDetail | None = None,
            series_ref: str | None = None,
            query_id: str | None = None,
        ) -> str:
            """针对 Pass 1 未充分明确或存在前后矛盾的关键疑点，选择解剖区域和客观征象进行聚焦复核；易混淆或冲突征象可传入 contrast_finding 做互斥对比观察。"""
            clean_question = probe_question(region, finding, contrast_finding, detail)
            assert ctx.deps.ct_session is not None
            history = [*ctx.deps.prior_ct_trace, *ctx.deps.ct_trace]
            if not history:
                raise ModelRetry("请先选择主序列完成全胸观察")
            ids = ctx.deps.query_ids
            if query_id is None and len(ids) == 1:
                query_id = ids[0]
            if query_id not in ids:
                raise ModelRetry(f"须指定本次核查的问题编号，选自 {list(ids)}")
            if not series_ref and query_id and query_id in ctx.deps.required_series:
                _, candidates = ctx.deps.required_series[query_id]
                if len(candidates) > 1:
                    raise ModelRetry(f"有多套候选图像，请指定序列代号，候选为 {sorted(candidates)}")
                if candidates:
                    series_ref = next(iter(candidates))
            if (
                ctx.deps.max_ct_probes is not None
                and ctx.deps.ct_probe_count >= ctx.deps.max_ct_probes
            ):
                return "已达到本轮影像追问上限，请基于已有 CT 观察编号完成影像评估。"
            if ctx.deps.on_progress is not None:
                ctx.deps.on_progress(f"影像追问：{clean_question}")
            record = observe(
                ctx.deps.ct_session, history, clean_question, series_ref=series_ref, query_id=query_id
            )
            if any(item.obs_id == record.obs_id for item in history):
                if not is_usable_observation(record):
                    return format_observations([record])
                return f"沿用已有观察 [{record.obs_id}]，本次没有新增观察。"
            ctx.deps.ct_probe_count += 1
            ctx.deps.ct_trace.append(record)
            return f"本轮问题 {query_id} 的新增观察\n" + format_observations([record])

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


def _register_primary_selection(agent: Agent) -> None:
    async def available_series(ctx: RunContext[RadiologyDeps], tool: ToolDefinition) -> ToolDefinition | None:
        if ctx.deps.ct_trace:
            return None
        refs = _series_refs(ctx.deps.ct_session.series_info)
        schema = deepcopy(tool.parameters_json_schema)
        schema["properties"]["series_ref"]["enum"] = refs
        schema["$defs"]["SeriesSelection"]["properties"]["series_ref"]["enum"] = refs
        return replace(tool, parameters_json_schema=schema)

    @agent.tool(sequential=True, prepare=available_series)
    def read_primary(
        ctx: RunContext[RadiologyDeps],
        series_ref: str,
        other_views: list[SeriesSelection] | None = None,
    ) -> str:
        """一次选择主序列完成全胸及固定阅片，按需给特定任务指定其他序列，每项限一套。

        未指定的任务沿用主序列。quality 技术质量，distribution 上下分布，axial 轴位分布，
        fibrosis 纤维化，parenchyma 肺实质，airways 小气道，trapping 空气潴留，
        cysts 囊性改变，associated 伴随所见。
        """
        session = ctx.deps.ct_session
        assert isinstance(session, CTStudySession)
        if ctx.deps.ct_trace:
            raise ModelRetry("固定阅片已完成，请沿用观察。")
        main = source_ref(session, series_ref)
        routes = {}
        for choice in other_views or ():
            if choice.task in routes:
                raise ModelRetry("同一观察任务只能指定一套图像。")
            routes[choice.task] = source_ref(session, choice.series_ref)
        session.select_primary(main)
        ctx.deps.ct_trace = read_fixed(session, routes, ctx.deps.on_progress)
        status = describe_ct_views(session.series_info, ctx.deps.ct_trace)
        return f"已选主序列 {main}。{status}\n" + format_observations(ctx.deps.ct_trace)


def _build_agent(
    model: Model,
    *,
    retries: int,
) -> Agent[RadiologyDeps, SpecialistOpinion]:
    agent = Agent(
        model=model,
        deps_type=RadiologyDeps,
        output_type=SpecialistOpinion,
        capabilities=[
            fact_choices(lambda d: _ct_ids(d.ct_trace, d.quant_record)),
            guideline_choices(),
        ],
        system_prompt=build_system_prompt(has_ct=True, mode="initial"),
        retries=retries,
    )
    _register_radiology_tools(agent, allow_ct_probe=False)

    @agent.output_validator
    def _validate_outputs(
        ctx: RunContext[RadiologyDeps],
        output: SpecialistOpinion,
    ) -> SpecialistOpinion:
        if not ctx.deps.ct_trace:
            raise ModelRetry("请先用 read_primary 选择主序列完成全胸观察")
        validated = validate_guideline_citations(output, ctx.deps.retrieval_trace)
        validate_pending_status(validated, {})
        return _validate_initial_opinion(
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
        output_type=ObservationReply,
        capabilities=[
            fact_choices(lambda d: _ct_ids([*prior_ct_trace, *d.ct_trace], d.quant_record)),
            guideline_choices(prior_opinion),
        ],
        system_prompt=build_system_prompt(has_ct=has_ct, mode="recheck"),
        retries=retries,
    )
    _register_radiology_tools(agent, allow_ct_probe=has_ct)

    @agent.output_validator
    def _validate_outputs(
        ctx: RunContext[RadiologyDeps],
        output: ObservationReply,
    ) -> SpecialistRecheckResult:
        try:
            for response in output.responses:
                check_pattern_question(response.answer, prior_opinion.pattern_candidates)
            for finding in output.updated_opinion.objective_findings:
                check_pattern_question(finding.statement, prior_opinion.pattern_candidates)
        except ValueError as exc:
            raise ModelRetry(str(exc)) from exc
        validated = validate_recheck_output(
            RecheckDraft.model_validate(output.model_dump()),
            prior_opinion=prior_opinion,
            expected_queries=queries,
            retrieval_traces=[*prior_retrieval_trace, *ctx.deps.retrieval_trace],
            seen_chunk_ids=ctx.deps.seen_chunk_ids,
        )
        validate_pending_status(validated.updated_opinion, {}, validated.responses)
        all_ct_ids = [
            fid for resp in validated.responses for fid in resp.supporting_fact_ids
        ] + collect_opinion_fact_ids(validated.updated_opinion)
        _validate_ct_ids(
            all_ct_ids,
            [*prior_ct_trace, *ctx.deps.ct_trace],
            ctx.deps.quant_record,
        )
        new_ct_ids = {
            rec.obs_id: rec.query_id for rec in ctx.deps.ct_trace if is_usable_observation(rec)
        }
        covered = {
            fid for finding in validated.updated_opinion.objective_findings
            for fid in finding.supporting_fact_ids
        }
        for resp in validated.responses:
            if resp.status not in ("confirmed", "excluded"):
                continue
            refs = set(resp.supporting_fact_ids)
            if not refs:
                raise ModelRetry("确认或排除必须提供有效影像观察编号，不能引用拒答或空回答")
            if (refs & new_ct_ids.keys()) - covered:
                raise ModelRetry("新增观察用于确认或排除时，请同步登记客观所见及其对应的观察编号。")
            query = query_by_id[resp.query_id]
            if query.required_ct_view:
                status, allowed = ctx.deps.required_series[resp.query_id]
                if status in ("not_annotated", "suspected"):
                    raise ModelRetry("目录无法确认所需时相或体位，请说明判断受限。")
            if query.quantitative_only:
                quant = ctx.deps.quant_record
                if not quant or refs != {quant.obs_id}:
                    raise ModelRetry("纯定量核查须引用实际测量编号")
                if query.required_ct_view and (
                    not isinstance(quant.series, DicomSeriesInfo)
                    or quant.series.parameters.reference not in allowed
                ):
                    raise ModelRetry("定量原始序列未能匹配指定时相或体位，请说明受限。")
                continue
            if query.required_ct_view:
                matched = {
                    r.obs_id for r in [*prior_ct_trace, *ctx.deps.ct_trace]
                    if getattr(r, "series_ref", None) in allowed and r.obs_id in refs
                }
                if not matched:
                    raise ModelRetry(f"须引用明确对应{query.required_ct_view}的有效观察，否则说明受限。")
                refs = matched
            if refs <= new_ct_ids.keys() and all(new_ct_ids[fid] != resp.query_id for fid in refs):
                raise ModelRetry("本次新增影像证据须对应当前问题，不能以其他问题的观察代答。")
            if query.intent == "verify_conflict" and not any(
                new_ct_ids.get(fid) == resp.query_id for fid in refs
            ):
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
    obs_block = format_observations(ct_trace)
    parts = [
        f"case_id: {case_id}",
        f"base_anchors:\n{anchors_json}",
        "scan_metadata:\n" + format_scan_metadata_for_agent(series, quant_record, ct_trace),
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
    if ct_session is None and not (view.hrct_dicom_path or "").strip():
        return RadiologyRunResult(opinion=SpecialistOpinion(
            case_id=case_id,
            specialty="radiology",
            clinical_summary="未提供本次胸部 CT，无法判断影像模式。",
            evidence_gaps=[EvidenceGap(item="本次胸部 CT", reason_needed="明确肺部病变的形态与分布。")],
        ))
    with managed_specialist_model("radiology", model, config) as (
        resolved_model,
        params,
    ):
        effective_max_steps = resolve_effective_max_steps("radiology", params, max_steps)
        # 先独立跑完 3D 定量分割与几何测量（子进程退出释放显存），再开启 3D 视觉盲读（CT1）
        active_quant = quant_record
        if active_quant is None and ct_session is None:
            assert view.hrct_dicom_path is not None
            if on_progress is not None:
                on_progress("正在进行 3D CT 定量分割与几何测量（Q1）……")
            active_quant = run_ct_quant(
                view.hrct_dicom_path,
                config=quant_config,
            )

        agent = _build_agent(
            resolved_model,
            retries=params.max_retries,
        )
        population_group = infer_population_group(view.base_anchors.age)

        rag_cm = nullcontext(retriever) if retriever is not None else RagFlowRetriever()
        if ct_session is not None:
            ct_cm = nullcontext(ct_session)
        else:
            assert view.hrct_dicom_path is not None
            ct_cm = open_ct_session(view.hrct_dicom_path, config=ct_config)

        with rag_cm as active_retriever, ct_cm as active_ct:
            deps = RadiologyDeps(
                retriever=active_retriever,
                population_group=population_group,
                ct_session=active_ct,
                quant_record=active_quant,
                on_progress=on_progress,
            )
            choose = isinstance(active_ct, CTStudySession) and bool(active_ct.series_info.alternatives)
            if choose:
                _register_primary_selection(agent)
            else:
                deps.ct_trace = read_fixed(active_ct, {}, on_progress)
            user_prompt = _build_user_prompt(
                case_id, view, research_series(active_ct.series_info), deps.ct_trace, active_quant
            )
            if choose:
                user_prompt += (
                    "\n目录的主序列仅为推荐。先调用 read_primary 自选一套主序列完成全胸观察。"
                    "可在同一次调用中按需为固定任务选择其他序列，目录及定量信息均不表示已目视核实。"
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

            series_info = research_series(active_ct.series_info)

        opinion = run_result.output.model_copy(
            update={"case_id": case_id, "specialty": "radiology"}
        )
        # 断点恢复也必须满足相同的阅片任务与证据来源约束。
        validate_fixed_reading(deps.ct_trace)
        _validate_initial_opinion(opinion, deps.ct_trace, active_quant)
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
    scan_block = "scan_metadata:\n" + format_scan_metadata_for_agent(series, quant_record, prior_ct_trace)
    obs_block = format_observations(prior_ct_trace)
    parts = [
        f"case_id: {case_id}",
        f"base_anchors:\n{anchors_json}",
        scan_block,
        f"prior_ct_observations:\n{obs_block}",
    ]
    quant_block = _format_quant_block(quant_record)
    if quant_block:
        parts.append(quant_block)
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
    prior_retrieval_trace: Sequence[RetrievalResult] = (),
    series: CTSeriesInfo | None = None,
    quant_record: CTQuantRecord | None = None,
    model: Model | None = None,
    config: LLMConfig | LLMParams | None = None,
    retriever: GuidelineRetriever | None = None,
    ct_session: CTReaderSession | None = None,
    max_steps: int | None = None,
    max_ct_probes: int | None = None,
    on_progress: Callable[[str], None] | None = None,
) -> RadiologyRecheckRunResult:
    """只核查派发问题涉及的客观事实，沿用初评模式候选。"""
    if not queries:
        raise ValueError("queries 不能为空")
    if max_ct_probes is not None and max_ct_probes < 0:
        raise ValueError("max_ct_probes 不能为负数")
    if ct_session is None and not prior_ct_trace:
        raise ValueError("影像 Pass 2 复核需要有效 CT 会话或本次初评 CT 观察记录")

    case_id = normalize_case_id(case_id)
    has_ct = ct_session is not None
    effective_series = series or (ct_session.series_info if ct_session is not None else None)
    if effective_series:
        effective_series = research_series(effective_series)

    # 可用目录已能回答的缺失项直接返回。其他疑问仍一次交给影像科。
    requested = list(queries)
    if len({q.query_id for q in requested}) != len(requested):
        raise ValueError("影像复核问题编号不能重复")
    missing: dict[str, QueryResponse] = {}
    required_series = {}
    for q in requested:
        if q.target_specialty != "radiology":
            raise ValueError("只能接收派发给影像科的核查问题")
        check_pattern_question(q.question, prior_opinion.pattern_candidates)
        if not q.required_ct_view:
            continue
        status, refs = ct_view_status(effective_series, q.required_ct_view, prior_ct_trace)
        if status == "not_provided":
            missing[q.query_id] = QueryResponse(
                query_id=q.query_id, target_specialty="radiology", status="limited_by_exam",
                answer=f"本次未提供{q.required_ct_view}序列，无法据此核实。",
            )
        else:
            required_series[q.query_id] = status, refs
    queries = [q for q in requested if q.query_id not in missing]
    if not queries:
        return RadiologyRecheckRunResult(
            result=SpecialistRecheckResult(responses=list(missing.values()), updated_opinion=prior_opinion),
            series=effective_series, ct_quant=quant_record, catalog_only=True,
        )

    with managed_specialist_model("radiology", model, config) as (
        resolved_model,
        params,
    ):
        effective_max_steps = resolve_effective_max_steps("radiology", params, max_steps)
        limits = current_exploration.get()
        if limits is not None:
            max_ct_probes = limits.max_ct_probes
        visual_queries = tuple(q.query_id for q in queries if not q.quantitative_only)
        agent = _build_recheck_agent(
            resolved_model,
            has_ct=has_ct and bool(visual_queries) and (max_ct_probes is None or max_ct_probes > 0),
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
                prior_ct_trace=prior_ct_trace,
                query_ids=visual_queries,
                required_series=required_series,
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
            if isinstance(ct_session, CTStudySession):
                ct_session.release_reader()

        # 断点恢复读回的是合并后完整署名，同样只能改变获准的客观字段。
        editable = {"objective_findings", "evidence_gaps", "cited_guidelines"}
        if run_result.output.updated_opinion.model_dump(exclude=editable) != prior_opinion.model_dump(exclude=editable):
            raise ValueError("影像复核不能覆盖初评判断、候选或比较。")
        aligned = align_recheck_result(
            run_result.output,
            case_id=case_id,
            specialty="radiology",
        )
        if missing:
            answers = {**missing, **{a.query_id: a for a in aligned.responses}}
            aligned = aligned.model_copy(update={"responses": [answers[q.query_id] for q in requested]})

    return RadiologyRecheckRunResult(
        result=aligned,
        series=effective_series,
        ct_trace=list(deps.ct_trace),
        ct_quant=quant_record,
        retrieval_trace=list(deps.retrieval_trace),
    )
