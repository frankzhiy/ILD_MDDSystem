"""团队会诊的 LangGraph 编排与配对消融。"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, nullcontext
from copy import deepcopy
from contextvars import copy_context
from datetime import datetime
from hashlib import sha256
from pathlib import Path
import json
import time
from typing import Any, TypedDict
from uuid import UUID, uuid4, uuid5

from langgraph.graph import END, START, StateGraph
from pydantic_ai.models import Model

from agents.pathology_agent import run_pathology_recheck, run_pathology_review
from agents.pulmonology_agent import run_pulmonology_recheck, run_pulmonology_review
from agents.radiology_agent import run_radiology_recheck, run_radiology_review
from agents.radiology_agent.agent import CTReaderSession
from agents.radiology_agent.reading_sheet import backfill_hrct_reading
from agents.rheumatology_agent import run_rheumatology_recheck, run_rheumatology_review
from agents.specialist_runtime import (
    GuidelineRetriever,
    SpecialistRecheckRunResult,
    infer_population_group,
    managed_specialist_model,
)
from configs.ct_quant_config import CTQuantConfig, load_ct_quant_config
from configs.ct_reader_config import CTReaderConfig, load_ct_reader_config
from configs.llm_config import LLMConfig, LLMParams, load_llm_config, load_llm_params
from configs.ragflow_config import load_ragflow_params
from intake.run import run_intake
from llm.client import capture_llm_usage
from schemas.deliberation import IntegrationAudit
from mdd_orchestrator.chair import (
    _board_records,
    collect_board_fact_ids,
    reassessment_queries,
    run_baseline_gating,
    run_chair_arbitration,
    run_evidence_merge,
)
from mdd_orchestrator.decision_review import audit_review, run_check
from schemas.decision_review import AttributionCheck, DecisionReview, ReviewInput, UpdateCheck
from mdd_orchestrator.belief import anticipate, propagate
from mdd_orchestrator.consensus import form_consensus
from schemas.belief import ForecastRound
from mdd_orchestrator.mechanism_b import build_evidence_map, extract_scopes
from mdd_orchestrator.mechanism_c import check_premises, plan_revision, review_without_ranking, revision_queries
from mdd_orchestrator.process_review import change_sources, current_sources, review_sources
from schemas.process_review import ProcessReview
from mdd_orchestrator.reporter import generate_narrative_report, save_mdd_outputs
from schemas.case_views import CaseInput, CaseViews
from schemas.mdd_decision import LLMCallMetrics, MDDDecision, MDDRunMetrics, MDDTrace
from schemas.mdd_state import (
    AblationMode,
    ArbitrationRoundRecord,
    DiagnosticConclusion,
    EstablishedPhenotype,
    QueryResponse,
    SharedMDDState,
    TargetedQuery,
)
from schemas.radiology_reading import HRCTReadingRecord
from schemas.specialist_opinion import SpecialistOpinion, Specialty
from tools.ct_input import CTStudySession, open_ct_session
from tools.ct_metadata import describe_ct_views, visual_review_scope
from tools.ct_quant import CTQuantRecord, run_ct_quant
from tools.ct_reader.cache import CTObservationRecord
from tools.ct_reader.dicom import CTSeriesInfo
from tools.ct_reader.session import CTReadSession
from tools.ragflow.retrieve import RagFlowRetriever, RetrievalResult

REVIEW_PRIVATE_CALLS = frozenset({"chair:ratify", "reporter"})

PRIVATE_CALLS = frozenset({
    "chair:ratify",
    "independent:process:B", "chair:evidence_first",
    "chair:evidence_merge", "chair:evidence_gating", "reporter",
    *(f"independent:scope:{role}" for role in ("pulmonology", "rheumatology", "radiology", "pathology")),
})


_ALL_ROLES = (
    "radiology",
    "pulmonology",
    "rheumatology",
    "pathology",
    "chair",
    "reporter",
)


class _GraphState(TypedDict, total=False):
    case_input: CaseInput | None
    case_views: CaseViews | None
    shared_state: SharedMDDState
    last_round_dispatched: bool
    radiology_reading_initial: HRCTReadingRecord | None
    radiology_reading_latest: HRCTReadingRecord | None
    radiology_reading_dirty: bool
    radiology_recheck_queries: list[TargetedQuery]
    radiology_recheck_responses: list[QueryResponse]
    ct_series: CTSeriesInfo | None
    ct_quant: CTQuantRecord | None
    raw_ct_observations: list[CTObservationRecord]
    retrieval_traces_by_role: dict[str, list[RetrievalResult]]
    recheck_calls_by_specialty: dict[Specialty, int]
    ct_probes_pass1: int
    ct_probes_pass2: int
    elapsed_seconds_by_node: dict[str, float]
    decision: MDDDecision
    trace: MDDTrace
    discussion_opinions: dict[Specialty, SpecialistOpinion]
    replayed_from: str
    decision_review: DecisionReview


class PairedRun(ExitStack):
    """同一病例、同一次采样的分支起点。仅在本次进程内持有影像会话和状态副本。"""

    def __init__(self, pair_id: str):
        super().__init__()
        self.pair_id = pair_id
        self._inputs: tuple[Any, ...] | None = None
        self._independent: dict[str, Any] | None = None
        self.ct_session: CTReadSession | CTStudySession | None = None
        self.checks: dict[str, tuple[AttributionCheck | UpdateCheck, LLMCallMetrics]] = {}
        self.before_queries: list[tuple[SharedMDDState, list[TargetedQuery]]] = []
        self.branches: dict[str, tuple[_GraphState, list[LLMCallMetrics]]] = {}

    def check_inputs(self, *inputs: Any, independent: dict[str, Any] | None = None) -> None:
        """同一配对只允许改变消融模式，失败后也不能换病例沿用已打开的影像。"""
        if self._inputs is None:
            self._inputs = deepcopy(inputs)
        elif inputs != self._inputs:
            raise ValueError("同一配对必须使用一致的病例、模型配置和预算")
        # A 无需加载独立模型。在首次开启 B 或 C 时固定独立评估条件。
        if independent is not None:
            if self._independent is None:
                self._independent = deepcopy(independent)
            elif independent != self._independent:
                raise ValueError("同一配对必须使用一致的独立评估配置")

    def run_id(self, mode: AblationMode) -> str:
        return uuid5(UUID(self.pair_id), mode).hex[:12]

    def remember(self, key: str, state: _GraphState, calls: list[LLMCallMetrics]) -> None:
        if key in self.branches:
            return
        origin = state["shared_state"].ablation_mode
        self.branches[key] = deepcopy(state), [
            c.model_copy(update={"shared_from": c.shared_from or origin, "restored": False}) for c in calls
            if key != "discussion" or not c.label.startswith("independent:anticipate:")
        ]


def _notify(on_progress: Callable[[str], None] | None, message: str) -> None:
    if on_progress is not None:
        on_progress(message)


def _collect_llm_metadata(
    *,
    independent: bool,
    role_models: dict[str, Model],
    role_configs: dict[str, LLMConfig | LLMParams],
) -> dict[str, dict[str, Any]]:
    metadata: dict[str, dict[str, Any]] = {}
    has_injected_models = bool(role_models)
    roles = (*_ALL_ROLES, "independent") if independent else _ALL_ROLES
    for role in roles:
        cfg = role_configs.get(role)
        if isinstance(cfg, LLMConfig):
            metadata[role] = cfg.safe_metadata()
        elif isinstance(cfg, LLMParams):
            metadata[role] = cfg.model_dump()
        elif role in role_models or has_injected_models:
            metadata[role] = load_llm_params(role).model_dump()
        else:
            metadata[role] = load_llm_config(role).safe_metadata()
    return metadata


def _trace_ct_settings(settings: dict[str, Any]) -> dict[str, Any]:
    """只在导出时隐藏本机目录。位置摘要用于比较配置，不校验权重内容。"""
    result = dict(settings)
    for name in ("weights_path", "totalseg_python"):
        if name in result:
            location = result.pop(name)
            result[f"{name}_id"] = sha256(location.encode()).hexdigest() if location else None
    result["cache_enabled"] = result.pop("cache_dir", None) is not None
    return result


def _collect_tool_metadata(
    *,
    active_retriever: GuidelineRetriever,
    has_hrct: bool,
    ct_config: CTReaderConfig | None,
    ct_session: CTReaderSession | None,
    owned_ct_session: CTReadSession | CTStudySession | None,
    ct_quant_config: CTQuantConfig | None,
) -> dict[str, dict[str, Any]]:
    metadata: dict[str, dict[str, Any]] = {}
    if isinstance(active_retriever, RagFlowRetriever):
        metadata["ragflow"] = active_retriever.config.safe_metadata()
    else:
        metadata["ragflow"] = load_ragflow_params().model_dump()

    if has_hrct:
        if ct_config is not None:
            metadata["ct_reader"] = ct_config.safe_metadata()
        elif isinstance(ct_session, (CTReadSession, CTStudySession)):
            metadata["ct_reader"] = ct_session.config.safe_metadata()
        elif owned_ct_session is not None:
            metadata["ct_reader"] = owned_ct_session.config.safe_metadata()
        else:
            metadata["ct_reader"] = load_ct_reader_config().safe_metadata()

        active_quant_cfg = ct_quant_config if ct_quant_config is not None else load_ct_quant_config()
        metadata["ct_reader"] = _trace_ct_settings(metadata["ct_reader"])
        metadata["ct_quant"] = _trace_ct_settings(active_quant_cfg.safe_metadata())
    return metadata


def _assemble_decision(shared: SharedMDDState) -> MDDDecision:
    """病因判断由终判产生。独立成立的肺部病变和影像模式沿用证据合并结果。"""
    merged, gating = shared.merged_evidence, shared.gating_decision
    assert merged is not None and gating is not None
    conclusions: list[DiagnosticConclusion | EstablishedPhenotype] = list(gating.conclusions)
    if merged.established_phenotype:
        conclusions.append(merged.established_phenotype)
    return MDDDecision(
        case_id=shared.case_id,
        ablation_mode=shared.ablation_mode,
        final_stage=gating.final_stage,
        stage_rationale=gating.stage_rationale,
        stage_cited_guidelines=gating.stage_cited_guidelines,
        conclusions=conclusions,
        working_pattern=merged.working_pattern,
        pattern_components=merged.pattern_components,
        recommended_workups=gating.recommended_workups,
        treatment_guidance=gating.treatment_guidance,
        unresolved_conflicts=[c for c in shared.conflicts if not c.resolved],
        resolved_conflicts=[c for c in shared.conflicts if c.resolved],
        resolved_false_gaps=merged.resolved_false_gaps,
        pending_gaps=merged.pending_gaps,
        true_gaps=merged.true_gaps,
        cited_guideline_ids=_collect_cited_guideline_ids(shared),
        narrative_report_md="",
    )


def _collect_cited_guideline_ids(
    shared: SharedMDDState,
) -> list[str]:
    assert shared.gating_decision is not None
    ordered: list[str] = []
    seen: set[str] = set()

    def _add(chunk_id: str) -> None:
        if chunk_id and chunk_id not in seen:
            seen.add(chunk_id)
            ordered.append(chunk_id)

    for cite in shared.gating_decision.stage_cited_guidelines:
        _add(cite.chunk_id)
    if shared.merged_evidence and shared.merged_evidence.established_phenotype:
        for cite in shared.merged_evidence.established_phenotype.cited_guidelines:
            _add(cite.chunk_id)
    for conclusion in shared.gating_decision.conclusions:
        for cite in conclusion.cited_guidelines:
            _add(cite.chunk_id)
    for workup in shared.gating_decision.recommended_workups:
        for cite in workup.cited_guidelines:
            _add(cite.chunk_id)
    if shared.gating_decision.treatment_guidance is not None:
        for cite in shared.gating_decision.treatment_guidance.cited_guidelines:
            _add(cite.chunk_id)
    for opinion in shared.latest_opinions.values():
        for cite in opinion.cited_guidelines:
            _add(cite.chunk_id)
    return ordered


def _run_recheck_for_specialty(
    specialty: Specialty,
    *,
    case_views: CaseViews,
    prior_opinion: SpecialistOpinion,
    prior_radiology_reading: HRCTReadingRecord | None,
    prior_ct_trace: Sequence[CTObservationRecord],
    prior_retrieval_trace: Sequence[RetrievalResult],
    queries: Sequence[TargetedQuery],
    ct_series: CTSeriesInfo | None,
    ct_quant: CTQuantRecord | None,
    ct_session: CTReaderSession | None,
    retriever: GuidelineRetriever,
    max_ct_probes: int | None,
    role_models: dict[str, Model],
    role_configs: dict[str, LLMConfig | LLMParams],
    on_progress: Callable[[str], None] | None,
) -> SpecialistRecheckRunResult:
    model = role_models.get(specialty)
    config = role_configs.get(specialty)
    if specialty == "radiology":
        return run_radiology_recheck(
            case_views.case_id,
            case_views.radiology_view,
            prior_opinion=prior_opinion,
            prior_reading=prior_radiology_reading,
            prior_ct_trace=prior_ct_trace,
            queries=queries,
            prior_retrieval_trace=prior_retrieval_trace,
            series=ct_series,
            quant_record=ct_quant,
            model=model,
            config=config,
            retriever=retriever,
            ct_session=ct_session,
            max_ct_probes=max_ct_probes,
            run_backfill=False,
            on_progress=on_progress,
        )
    if specialty == "pulmonology":
        return run_pulmonology_recheck(
            case_views.case_id,
            case_views.pulmonology_view,
            prior_opinion=prior_opinion,
            queries=queries,
            prior_retrieval_trace=prior_retrieval_trace,
            model=model,
            config=config,
            retriever=retriever,
            on_progress=on_progress,
        )
    if specialty == "rheumatology":
        return run_rheumatology_recheck(
            case_views.case_id,
            case_views.rheumatology_view,
            prior_opinion=prior_opinion,
            queries=queries,
            prior_retrieval_trace=prior_retrieval_trace,
            model=model,
            config=config,
            retriever=retriever,
            on_progress=on_progress,
        )
    if specialty == "pathology":
        if case_views.pathology_view is None:
            raise ValueError("当前病例未激活病理专科，禁止派发病理复核")
        return run_pathology_recheck(
            case_views.case_id,
            case_views.pathology_view,
            prior_opinion=prior_opinion,
            queries=queries,
            prior_retrieval_trace=prior_retrieval_trace,
            model=model,
            config=config,
            retriever=retriever,
            on_progress=on_progress,
        )
    raise ValueError(f"未知专科类型: {specialty!r}")


def run_mdd_workflow(
    case_input: CaseInput | None = None,
    *,
    case_views: CaseViews | None = None,
    ablation_mode: AblationMode = "A",
    review_draft: bool = False,
    process_review: bool = False,
    legacy: bool = False,
    paired: PairedRun | None = None,
    run_uuid: UUID | None = None,
    max_rounds: int = 2,
    max_ct_probes: int | None = None,
    output_dir: Path | None = None,
    save_outputs: bool = True,
    ct_config: CTReaderConfig | None = None,
    ct_quant_config: CTQuantConfig | None = None,
    on_progress: Callable[[str], None] | None = None,
    retriever: GuidelineRetriever | None = None,
    ct_session: CTReaderSession | None = None,
    ct_quant_record: CTQuantRecord | None = None,
    role_models: dict[str, Model] | None = None,
    role_configs: dict[str, LLMConfig | LLMParams] | None = None,
) -> tuple[MDDTrace, Path | None]:
    """执行确定性 ILD-MDD 状态机，返回完整 Trace 及可选落盘目录。"""
    if ablation_mode not in ("A", "A+B", "A+C", "A+B+C"):
        raise ValueError(f"不支持的消融模式: {ablation_mode!r}")
    if sum((review_draft, process_review, legacy)) > 1:
        raise ValueError("各版会诊协议须分别运行")
    staged = not (legacy or process_review or review_draft)
    forecasts: list[ForecastRound] = []
    # 同稿复审在四组常规初稿完成后才分叉。
    use_b = not review_draft and "B" in ablation_mode
    use_c = not review_draft and "C" in ablation_mode
    if (case_input is None) == (case_views is None):
        raise ValueError("必须且只能提供 case_input 或 case_views 之一")
    if max_rounds < 0:
        raise ValueError("max_rounds 不能为负数")
    if max_ct_probes is not None and max_ct_probes < 0:
        raise ValueError("max_ct_probes 不能为负数")

    models_map = dict(role_models or {})
    configs_map = dict(role_configs or {})
    llm_metadata = _collect_llm_metadata(
        independent=ablation_mode != "A",
        role_models=models_map,
        role_configs=configs_map,
    )

    if paired:
        paired.check_inputs(
            case_input, case_views, max_rounds, max_ct_probes, ct_config, ct_quant_config, review_draft,
            process_review, legacy, ct_quant_record, id(ct_session), {r: llm_metadata[r] for r in _ALL_ROLES},
            independent=llm_metadata.get("independent"),
        )

    run_start = time.perf_counter()
    rag_cm = nullcontext(retriever) if retriever is not None else RagFlowRetriever()
    owned_ct_session = paired.ct_session if paired else None

    with rag_cm as active_retriever:

        def _ensure_ct_session(views: CaseViews) -> CTReaderSession | None:
            nonlocal owned_ct_session
            if ct_session is not None:
                return ct_session
            if owned_ct_session is not None:
                return owned_ct_session
            dicom_path = views.radiology_view.hrct_dicom_path
            if dicom_path is not None and dicom_path.strip():
                owned_ct_session = open_ct_session(
                    dicom_path,
                    config=ct_config,
                )
                if paired:
                    paired.ct_session = owned_ct_session
                    paired.callback(owned_ct_session.close)
            return owned_ct_session

        def _node_intake(state: _GraphState) -> dict[str, Any]:
            t0 = time.perf_counter()
            _notify(on_progress, "[intake] 正在准备视角隔离视图……")
            views = state.get("case_views")
            if views is None:
                raw_input = state.get("case_input")
                assert raw_input is not None
                _, views = run_intake(raw_input)

            active_specs: list[Specialty] = ["radiology", "pulmonology", "rheumatology"]
            if views.pathology_view is not None:
                active_specs.append("pathology")

            dicom_path = views.radiology_view.hrct_dicom_path
            has_hrct = ct_session is not None or (
                dicom_path is not None and bool(dicom_path.strip())
            )
            shared = SharedMDDState(
                case_id=views.case_id,
                ablation_mode=ablation_mode,
                max_rounds=max_rounds,
                current_round=0,
                base_anchors=views.radiology_view.base_anchors,
                source_facts={
                    f.fact_id: f.content
                    for f in (
                        *views.pulmonology_view.clinical_facts,
                        *views.rheumatology_view.clinical_facts,
                        *(views.pathology_view.pathology_facts if views.pathology_view else []),
                    )
                    if f.polarity != "pending"
                },
                pending_facts={
                    f.fact_id: f.content
                    for f in (*views.pulmonology_view.clinical_facts, *views.rheumatology_view.clinical_facts)
                    if f.polarity == "pending"
                },
                active_specialties=active_specs,
                has_hrct=has_hrct,
            )
            elapsed = dict(state.get("elapsed_seconds_by_node", {}))
            elapsed["intake"] = round(time.perf_counter() - t0, 3)
            return {
                "case_views": views,
                "shared_state": shared,
                "last_round_dispatched": False,
                "radiology_reading_initial": None,
                "radiology_reading_latest": None,
                "radiology_reading_dirty": False,
                "radiology_recheck_queries": [],
                "radiology_recheck_responses": [],
                "raw_ct_observations": [],
                "retrieval_traces_by_role": {},
                "recheck_calls_by_specialty": {},
                "ct_probes_pass1": 0,
                "ct_probes_pass2": 0,
                "elapsed_seconds_by_node": elapsed,
            }

        def _node_specialist_review(state: _GraphState) -> dict[str, Any]:
            t0 = time.perf_counter()
            views = state["case_views"]
            assert views is not None
            shared = state["shared_state"]
            _notify(
                on_progress,
                f"[specialist_review] 各参会专科并行初评中（{', '.join(shared.active_specialties)}）……",
            )

            # 在其他专科发起请求前检查影像输入并完成必需的定量。
            active_ct = _ensure_ct_session(views)
            active_quant = ct_quant_record
            dicom_path = views.radiology_view.hrct_dicom_path
            if active_quant is None and ct_session is None and dicom_path and dicom_path.strip():
                _notify(on_progress, "正在进行 3D CT 定量分割与几何测量（Q1）……")
                active_quant = run_ct_quant(dicom_path, config=ct_quant_config)

            # 并发启动前在主线程预热 RAGFlow 目录，避免多线程重复请求 catalog
            if isinstance(active_retriever, RagFlowRetriever) and infer_population_group(
                shared.base_anchors.age
            ) is not None:
                active_retriever.load_catalog()

            def _run_radiology_initial() -> Any:
                return run_radiology_review(
                    views.case_id,
                    views.radiology_view,
                    model=models_map.get("radiology"),
                    config=configs_map.get("radiology"),
                    retriever=active_retriever,
                    ct_session=active_ct,
                    quant_record=active_quant,
                    max_ct_probes=max_ct_probes,
                    on_progress=on_progress,
                )

            with ThreadPoolExecutor(max_workers=len(shared.active_specialties)) as pool:
                futures: dict[Specialty, Any] = {
                    "radiology": pool.submit(copy_context().run, _run_radiology_initial),
                    "pulmonology": pool.submit(
                        copy_context().run,
                        run_pulmonology_review,
                        views.case_id,
                        views.pulmonology_view,
                        model=models_map.get("pulmonology"),
                        config=configs_map.get("pulmonology"),
                        retriever=active_retriever,
                        on_progress=on_progress,
                    ),
                    "rheumatology": pool.submit(
                        copy_context().run,
                        run_rheumatology_review,
                        views.case_id,
                        views.rheumatology_view,
                        model=models_map.get("rheumatology"),
                        config=configs_map.get("rheumatology"),
                        retriever=active_retriever,
                        on_progress=on_progress,
                    ),
                }
                if views.pathology_view is not None:
                    futures["pathology"] = pool.submit(
                        copy_context().run,
                        run_pathology_review,
                        views.case_id,
                        views.pathology_view,
                        model=models_map.get("pathology"),
                        config=configs_map.get("pathology"),
                        retriever=active_retriever,
                        on_progress=on_progress,
                    )

                initial_opinions: dict[Specialty, SpecialistOpinion] = {}
                retrieval_traces = dict(state.get("retrieval_traces_by_role", {}))
                radiology_reading: HRCTReadingRecord | None = None
                ct_series: CTSeriesInfo | None = None
                ct_quant: CTQuantRecord | None = None
                raw_ct_obs: list[CTObservationRecord] = []

                for spec in shared.active_specialties:
                    res = futures[spec].result()
                    initial_opinions[spec] = res.opinion
                    retrieval_traces[spec] = list(res.retrieval_trace)
                    if spec == "radiology":
                        radiology_reading = getattr(res, "reading_record", None)
                        ct_series = res.series
                        ct_quant = res.ct_quant
                        raw_ct_obs = list(res.ct_trace)

            ct_probes_pass1 = sum(1 for rec in raw_ct_obs if rec.kind == "probe")
            updated_shared = shared.model_copy(
                update={
                    "ct_quant": ct_quant,
                    "visual_review_scope": visual_review_scope(ct_series, raw_ct_obs) if ct_series else None,
                    "ct_availability": describe_ct_views(ct_series, raw_ct_obs),
                    "initial_opinions": initial_opinions,
                    "latest_opinions": dict(initial_opinions),
                }
            )
            elapsed = dict(state.get("elapsed_seconds_by_node", {}))
            elapsed["specialist_review"] = round(time.perf_counter() - t0, 3)
            return {
                "shared_state": updated_shared,
                "radiology_reading_initial": radiology_reading,
                "radiology_reading_latest": radiology_reading,
                "radiology_reading_dirty": False,
                "ct_series": ct_series,
                "ct_quant": ct_quant,
                "raw_ct_observations": raw_ct_obs,
                "ct_probes_pass1": ct_probes_pass1,
                "retrieval_traces_by_role": retrieval_traces,
                "elapsed_seconds_by_node": elapsed,
            }

        def _fill_radiology_context(
            queries: Sequence[TargetedQuery],
            views: CaseViews,
        ) -> list[TargetedQuery]:
            clinical = {
                f.fact_id: f.content
                for f in (
                    *views.pulmonology_view.clinical_facts,
                    *views.rheumatology_view.clinical_facts,
                    *(views.pathology_view.pathology_facts if views.pathology_view else []),
                )
            }
            return [
                q.model_copy(
                    update={
                        "objective_context": "\n".join(
                            clinical[fid] for fid in q.context_fact_ids
                        )
                    }
                )
                if q.target_specialty == "radiology"
                else q
                for q in queries
            ]

        def _dispatch_recheck_batch(
            dispatched: list[TargetedQuery],
            *,
            views: CaseViews,
            latest_opinions: dict[Specialty, SpecialistOpinion],
            radiology_reading_latest: HRCTReadingRecord | None,
            radiology_recheck_queries: list[TargetedQuery],
            radiology_recheck_responses: list[QueryResponse],
            raw_ct_obs: list[CTObservationRecord],
            retrieval_traces: dict[str, list[RetrievalResult]],
            recheck_calls: dict[Specialty, int],
            pass2_probes: int,
            ct_series: CTSeriesInfo | None,
            ct_quant: CTQuantRecord | None,
            label: str,
        ) -> tuple[list[QueryResponse], int, bool]:
            responses_out: list[QueryResponse] = []
            radiology_rechecked = False
            if not dispatched:
                return responses_out, pass2_probes, radiology_rechecked
            grouped: dict[Specialty, list[TargetedQuery]] = defaultdict(list)
            for query in dispatched:
                grouped[query.target_specialty].append(query)

            _notify(
                on_progress,
                f"[{label}] 唤醒专科进行定向复核（{', '.join(grouped.keys())}）……",
            )
            active_ct = _ensure_ct_session(views) if "radiology" in grouped else None
            prior_ct_snapshot = list(raw_ct_obs)

            def run_batch(batch: dict[Specialty, list[TargetedQuery]]) -> None:
                nonlocal pass2_probes, radiology_rechecked
                with ThreadPoolExecutor(max_workers=len(batch)) as pool:
                    recheck_futures = {
                        spec: pool.submit(
                            copy_context().run,
                            _run_recheck_for_specialty,
                            spec,
                            case_views=views,
                            prior_opinion=latest_opinions[spec],
                            prior_radiology_reading=(
                                radiology_reading_latest if spec == "radiology" else None
                            ),
                            prior_ct_trace=prior_ct_snapshot,
                            prior_retrieval_trace=retrieval_traces.get(spec, ()),
                            queries=spec_queries,
                            ct_series=ct_series,
                            ct_quant=ct_quant,
                            ct_session=active_ct,
                            retriever=active_retriever,
                            max_ct_probes=max_ct_probes,
                            role_models=models_map,
                            role_configs=configs_map,
                            on_progress=on_progress,
                        )
                        for spec, spec_queries in batch.items()
                    }
                    for spec, fut in recheck_futures.items():
                        rec_res = fut.result()
                        latest_opinions[spec] = rec_res.result.updated_opinion
                        responses_out.extend(rec_res.result.responses)
                        if spec == "radiology" and rec_res.catalog_only:
                            continue
                        retrieval_traces.setdefault(spec, []).extend(rec_res.retrieval_trace)
                        recheck_calls[spec] = recheck_calls.get(spec, 0) + 1
                        if spec == "radiology":
                            radiology_rechecked = True
                            radiology_recheck_queries.extend(batch[spec])
                            radiology_recheck_responses.extend(rec_res.result.responses)
                            new_ct_records = getattr(rec_res, "ct_trace", [])
                            raw_ct_obs.extend(new_ct_records)
                            pass2_probes += sum(
                                1 for rec in new_ct_records if rec.kind == "probe"
                            )

            # 有依赖时先收取原始资料核查结果，再合并同科问题，每科每轮至多唤醒一次。
            if any(q.reassess_by for q in dispatched):
                sources = {s: grouped.pop(s) for s in ("radiology", "pathology") if s in grouped}
                run_batch(sources)
                answers = {r.query_id: r for r in responses_out}
                ids = {q.query_id for q in dispatched}
                for q in list(dispatched):
                    if not q.reassess_by:
                        continue
                    reply = answers[q.query_id]
                    for feedback in reassessment_queries(q, reply, ids):
                        grouped[feedback.target_specialty].append(feedback)
                        dispatched.append(feedback)
            if grouped:
                run_batch(grouped)
            return responses_out, pass2_probes, radiology_rechecked

        def _backfill_reading(
            *,
            views: CaseViews,
            ct_series: CTSeriesInfo | None,
            raw_ct_obs: Sequence[CTObservationRecord],
            ct_quant: CTQuantRecord | None,
            opinion: SpecialistOpinion,
            prior_reading: HRCTReadingRecord | None,
            recheck_queries: Sequence[TargetedQuery],
            recheck_responses: Sequence[QueryResponse],
        ) -> HRCTReadingRecord:
            _notify(on_progress, "正在同步更新医生审阅最终结构化阅片表单……")
            with managed_specialist_model(
                "radiology",
                models_map.get("radiology"),
                configs_map.get("radiology"),
            ) as (resolved_model, rad_params):
                return backfill_hrct_reading(
                    case_id=views.case_id,
                    view=views.radiology_view,
                    series=ct_series,
                    ct_trace=raw_ct_obs,
                    quant_record=ct_quant,
                    opinion=opinion,
                    model=resolved_model,
                    params=rad_params,
                    prior_reading=prior_reading,
                    recheck_queries=recheck_queries,
                    recheck_responses=recheck_responses,
                    on_progress=on_progress,
                )

        def _anticipate(before: SharedMDDState, batch: list[TargetedQuery]) -> None:
            _notify(on_progress, "[anticipate] 固定本轮核查前的判断、依赖与条件预期……")
            forecasts.append(anticipate(
                before, batch, model=models_map.get("independent"),
                config=configs_map.get("independent"), on_progress=on_progress,
            ))

        def _node_chair_arbitration(state: _GraphState, *, revision: bool = False) -> dict[str, Any]:
            t0 = time.perf_counter()
            views = state["case_views"]
            assert views is not None
            shared = state["shared_state"]
            retrieval_traces = {
                k: list(v)
                for k, v in state.get("retrieval_traces_by_role", {}).items()
            }
            latest_opinions = dict(shared.latest_opinions)
            radiology_reading_latest = state.get("radiology_reading_latest")
            radiology_reading_dirty = state.get("radiology_reading_dirty", False)
            radiology_recheck_queries = list(state.get("radiology_recheck_queries", []))
            radiology_recheck_responses = list(state.get("radiology_recheck_responses", []))
            raw_ct_obs = list(state.get("raw_ct_observations", []))
            recheck_calls = dict(state.get("recheck_calls_by_specialty", {}))
            pass2_probes = state.get("ct_probes_pass2", 0)
            ct_series = state.get("ct_series")
            ct_quant = state.get("ct_quant")
            arbitration_rounds = list(shared.arbitration_rounds)
            conflicts = list(shared.conflicts)
            current_round = shared.current_round
            dispatched: list[TargetedQuery] = []

            round_idx = current_round + 1
            audit = None
            if revision:
                _notify(on_progress, "[revision] 复核哪些判断受到新信息或未决问题的影响……")
                if staged:
                    # CLI 的配对从 C 组启动。API 先运行 A 时只能在封存的派发前视图上回放。
                    masked = bool(state.get("replayed_from") or (paired and paired.before_queries and not forecasts))
                    if masked and paired:
                        for before, batch in paired.before_queries:
                            _anticipate(before, batch)
                    shared = shared.model_copy(update={
                        "belief": propagate(shared, forecasts),
                        "forecast_timing": "masked_replay" if masked else "prospective",
                    })
                audit = plan_revision(
                    shared, model=models_map.get("independent"),
                    config=configs_map.get("independent"), on_progress=on_progress,
                )
                dispatched = revision_queries(shared, audit, views=views, process_review=process_review)
            else:
                _notify(
                    on_progress,
                    f"[chair_arbitration] 主持人正在组织第 {round_idx} 轮跨学科仲裁……",
                )
                arb_res = run_chair_arbitration(
                    shared,
                    age=views.radiology_view.base_anchors.age,
                    model=models_map.get("chair"),
                    config=configs_map.get("chair"),
                    retriever=active_retriever,
                    on_progress=on_progress,
                )
                retrieval_traces.setdefault("chair", []).extend(arb_res.retrieval_trace)

                can_dispatch = round_idx <= shared.max_rounds
                active_set = set(shared.active_specialties)
                dispatched = (
                    [
                        q
                        for q in arb_res.plan.dispatched_queries
                        if q.target_specialty in active_set
                        and not (q.target_specialty == "radiology" and not shared.has_hrct)
                    ]
                    if can_dispatch
                    else []
                )
                dispatched = _fill_radiology_context(dispatched, views)
                if staged and dispatched:
                    if use_c:
                        _anticipate(shared, dispatched)
                    elif paired:
                        paired.before_queries.append(deepcopy((shared, dispatched)))
            all_responses, pass2_probes, rad_rechecked = _dispatch_recheck_batch(
                dispatched,
                views=views,
                latest_opinions=latest_opinions,
                radiology_reading_latest=radiology_reading_latest,
                radiology_recheck_queries=radiology_recheck_queries,
                radiology_recheck_responses=radiology_recheck_responses,
                raw_ct_obs=raw_ct_obs,
                retrieval_traces=retrieval_traces,
                recheck_calls=recheck_calls,
                pass2_probes=pass2_probes,
                ct_series=ct_series,
                ct_quant=ct_quant,
                label="revision" if revision else "chair_arbitration",
            )
            if rad_rechecked:
                radiology_reading_dirty = True
            changes = {
                role: op for role, op in latest_opinions.items()
                if op != shared.latest_opinions.get(role)
            }
            if audit is not None:
                if dispatched:
                    audit.dispatched = {
                        q.query_id: list(json.loads(q.objective_context)["本科既有判断"]) for q in dispatched
                    }
                    _notify(on_progress, "[revision] 核对复议答复中的前提与原始材料……")
                    audit.checks = check_premises(
                        shared, views, dispatched, all_responses, model=models_map.get("independent"),
                        config=configs_map.get("independent"), on_progress=on_progress,
                    )
                    current_round = round_idx
                    arbitration_rounds.append(ArbitrationRoundRecord(
                        round_index=current_round, round_source="revision", conflicts=list(conflicts),
                        opinion_updates=changes,
                        dispatched_queries=dispatched, responses=all_responses,
                        chair_notes=audit.plan.stop_reason,
                    ))
            else:
                round_record = ArbitrationRoundRecord(
                    round_index=round_idx,
                    round_source="chair",
                    opinion_updates=changes,
                    conflicts=list(arb_res.plan.conflicts),
                    consensus_points=list(arb_res.plan.consensus_points),
                    identified_conflicts=list(arb_res.plan.identified_conflicts),
                    auto_resolved_queries=list(arb_res.plan.auto_resolved_queries),
                    dispatched_queries=dispatched,
                    responses=all_responses,
                    chair_notes=arb_res.plan.chair_notes,
                )
                arbitration_rounds.append(round_record)
                conflicts = list(arb_res.plan.conflicts)
                current_round = round_idx

            updated_shared = shared.model_copy(
                update={
                    "visual_review_scope": visual_review_scope(ct_series, raw_ct_obs) if ct_series else None,
                    "ct_availability": describe_ct_views(ct_series, raw_ct_obs),
                    "current_round": current_round,
                    "revision": audit,
                    "latest_opinions": latest_opinions,
                    "arbitration_rounds": arbitration_rounds,
                    "conflicts": conflicts,
                }
            )

            if audit is not None and audit.plan.dependencies:
                _notify(on_progress, "[revision] 独立检验撤去疑点后的支持范围与可区分的条件……")
                audit.fresh_review = review_without_ranking(
                    updated_shared, _board_records(updated_shared, collect_board_fact_ids(updated_shared)),
                    model=models_map.get("independent"), config=configs_map.get("independent"), on_progress=on_progress,
                )
            if process_review and revision:
                compared = review_sources(
                    change_sources(updated_shared, shared.latest_opinions), "C",
                    model=models_map.get("independent"), config=configs_map.get("independent"), on_progress=on_progress,
                )
                updated_shared = updated_shared.model_copy(update={"process_review": compared})
            elapsed = dict(state.get("elapsed_seconds_by_node", {}))
            node = "revision" if revision else "chair_arbitration"
            elapsed[node] = round(
                elapsed.get(node, 0.0) + (time.perf_counter() - t0),
                3,
            )
            return {
                "shared_state": updated_shared,
                "last_round_dispatched": recheck_calls != state.get("recheck_calls_by_specialty", {}),
                "radiology_reading_latest": radiology_reading_latest,
                "radiology_reading_dirty": radiology_reading_dirty,
                "radiology_recheck_queries": radiology_recheck_queries,
                "radiology_recheck_responses": radiology_recheck_responses,
                "raw_ct_observations": raw_ct_obs,
                "retrieval_traces_by_role": retrieval_traces,
                "recheck_calls_by_specialty": recheck_calls,
                "ct_probes_pass2": pass2_probes,
                "elapsed_seconds_by_node": elapsed,
            }

        def _route_after_arbitration(state: _GraphState) -> str:
            shared = state["shared_state"]
            if state.get("last_round_dispatched") and shared.current_round < shared.max_rounds:
                return "chair_arbitration"
            return "after_discussion"

        def _after_discussion(state: _GraphState) -> dict[str, Any]:
            # 先完成共同阅片表。后续临床复议不改变原片或影像署名。
            t0 = time.perf_counter()
            views = state["case_views"]
            shared = state["shared_state"]
            radiology_reading_latest = state.get("radiology_reading_latest")
            raw_ct_obs = state.get("raw_ct_observations", [])
            radiology_reading_dirty = state.get("radiology_reading_dirty", False)
            need_reading_backfill = (
                radiology_reading_dirty
                and bool(raw_ct_obs)
                and "radiology" in shared.latest_opinions
            )

            if need_reading_backfill:
                radiology_reading_latest = _backfill_reading(
                    views=views,
                    ct_series=state.get("ct_series"),
                    raw_ct_obs=raw_ct_obs,
                    ct_quant=state.get("ct_quant"),
                    opinion=shared.latest_opinions["radiology"],
                    prior_reading=state.get("radiology_reading_initial"),
                    recheck_queries=state.get("radiology_recheck_queries", ()),
                    recheck_responses=state.get("radiology_recheck_responses", ()),
                )
                radiology_reading_dirty = False
            elapsed = dict(state.get("elapsed_seconds_by_node", {}))
            elapsed["after_discussion"] = round(time.perf_counter()-t0, 3)
            completed = {
                "discussion_opinions": deepcopy(shared.latest_opinions),
                "radiology_reading_latest": radiology_reading_latest,
                "radiology_reading_dirty": radiology_reading_dirty,
                "elapsed_seconds_by_node": elapsed,
            }
            if paired:
                paired.remember("discussion", {**state, **completed}, llm_calls)
            return completed

        def _node_revision(state: _GraphState) -> dict[str, Any]:
            return _node_chair_arbitration(state, revision=True)

        def _node_evidence_merge(state: _GraphState) -> dict[str, Any]:
            if paired and use_c:
                paired.remember("revised", state, llm_calls)
            t0 = time.perf_counter()
            shared = state["shared_state"]
            reading = state.get("radiology_reading_latest")
            if use_b:
                shared = shared.model_copy(update={"evidence_map": build_evidence_map(shared)})
                if staged:
                    _notify(on_progress, "[evidence_first] 按来源合并观察，隐藏专科立场后独立综合……")
                    consensus = form_consensus(
                        shared, raw_ct_observations=state.get("raw_ct_observations", []),
                        model=models_map.get("chair"), config=configs_map.get("chair"), on_progress=on_progress,
                    )
                    shared = shared.model_copy(update={"consensus": consensus})
            if process_review:
                process = shared.process_review or ProcessReview()
                if use_b:
                    contrast = review_sources(
                        current_sources(shared), "B", model=models_map.get("independent"),
                        config=configs_map.get("independent"), on_progress=on_progress,
                    )
                    process = ProcessReview(
                        dissent=contrast.dissent, reconsideration=process.reconsideration,
                        passages={**process.passages, **contrast.passages},
                    )
                shared = shared.model_copy(update={"process_review": process})
            _notify(on_progress, "[evidence_merge] 正在合并专科意见与全局证据……")
            result = run_evidence_merge(
                shared, pattern=reading.pattern_synthesis if reading else None,
                model=models_map.get("chair"), config=configs_map.get("chair"), on_progress=on_progress,
            )
            updated = shared.model_copy(update={
                "merged_evidence": result.merged, "conflicts": list(result.merged.updated_conflicts),
                "merge_attributions": result.attributions, "merge_comparison": result.comparison,
                "process_review": shared.process_review.model_copy(update={
                    "merge": result.process_responses,
                }) if process_review else None,
                "revision": shared.revision.model_copy(update={
                    "merge": result.updates, "merge_resolutions": result.resolutions,
                }) if shared.revision else None,
            })
            elapsed = dict(state.get("elapsed_seconds_by_node", {}))
            elapsed["evidence_merge"] = round(time.perf_counter()-t0, 3)
            return {"shared_state": updated, "elapsed_seconds_by_node": elapsed}

        def _node_evidence_gating(state: _GraphState) -> dict[str, Any]:
            t0 = time.perf_counter()
            views = state["case_views"]
            assert views is not None
            shared = state["shared_state"]
            if use_b:
                _notify(on_progress, "[evidence_gating] 按各科自己的原话区分表态层次……")
                scopes = extract_scopes(
                    shared, model=models_map.get("independent"), config=configs_map.get("independent"),
                    on_progress=on_progress,
                )
                shared = shared.model_copy(update={"scopes": scopes})
            _notify(on_progress, "[evidence_gating] 正在判定决策深度（Stage 1–3）与检查计划……")

            retrieval_traces = {
                k: list(v)
                for k, v in state.get("retrieval_traces_by_role", {}).items()
            }
            all_prior_traces = [
                res for traces in retrieval_traces.values() for res in traces
            ]
            gating_res = run_baseline_gating(
                shared,
                call_label="chair:evidence_gating",
                age=views.radiology_view.base_anchors.age,
                prior_retrieval_traces=all_prior_traces,
                model=models_map.get("chair"),
                config=configs_map.get("chair"),
                retriever=active_retriever,
                on_progress=on_progress,
            )
            retrieval_traces.setdefault("chair", []).extend(gating_res.retrieval_trace)
            updated_shared = shared.model_copy(
                update={
                    "decision_comparison": gating_res.comparison,
                    "gating_decision": gating_res.decision, "final_attributions": gating_res.attributions,
                    "process_review": shared.process_review.model_copy(update={
                        "decision": gating_res.process_responses,
                    }) if process_review else None,
                    "revision": shared.revision.model_copy(update={
                        "impact_audit": gating_res.impact_audit,
                        "decision": gating_res.updates, "decision_resolutions": gating_res.resolutions,
                    }) if shared.revision else None,
                }
            )
            elapsed = dict(state.get("elapsed_seconds_by_node", {}))
            elapsed["evidence_gating"] = round(time.perf_counter() - t0, 3)
            return {
                "shared_state": updated_shared,
                "retrieval_traces_by_role": retrieval_traces,
                "elapsed_seconds_by_node": elapsed,
            }

        def _node_ratify(state: _GraphState) -> dict[str, Any]:
            # 配对保存点位于两项核查之前。每个核查只处理共同原稿。
            if paired:
                paired.remember("draft", state, llm_calls)
            t0 = time.perf_counter()
            shared = state["shared_state"]
            draft = shared.gating_decision
            views = state["case_views"]
            assert draft is not None and views is not None
            checks = {}
            for key, field in (("B", "attribution"), ("C", "update")):
                if key not in ablation_mode:
                    continue
                if paired and key in paired.checks:
                    check, usage = paired.checks[key]
                    checks[field] = check.model_copy(deep=True)
                    llm_calls.append(usage.model_copy(deep=True))
                    continue
                _notify(on_progress, f"[ratify] 复核共同初稿（{key}）……")
                check = run_check(
                    shared, draft, key, model=models_map.get("independent"),
                    config=configs_map.get("independent"), on_progress=on_progress,
                )
                checks[field] = check
                if paired:
                    call = llm_calls[-1]
                    origin = call.shared_from or ablation_mode
                    paired.checks[key] = (check.model_copy(deep=True), call.model_copy(
                        update={"shared_from": origin, "restored": False},
                    ))
            review = ReviewInput(draft=draft, **checks)
            traces = {role: list(rows) for role, rows in state["retrieval_traces_by_role"].items()}
            _notify(on_progress, "[ratify] 主持人独立终判……")
            result = run_baseline_gating(
                shared, call_label="chair:ratify", review_input=review,
                age=views.radiology_view.base_anchors.age,
                prior_retrieval_traces=[r for rows in traces.values() for r in rows],
                model=models_map.get("chair"), config=configs_map.get("chair"),
                retriever=active_retriever, on_progress=on_progress,
            )
            traces.setdefault("chair", []).extend(result.retrieval_trace)
            return {
                "shared_state": shared.model_copy(update={"gating_decision": result.decision}),
                "decision_review": audit_review(shared, review, result.answers),
                "retrieval_traces_by_role": traces,
                "elapsed_seconds_by_node": {
                    **state["elapsed_seconds_by_node"], "ratify": round(time.perf_counter() - t0, 3),
                },
            }

        def _node_emit_decision(state: _GraphState) -> dict[str, Any]:
            t0 = time.perf_counter()
            views = state["case_views"]
            assert views is not None
            shared = state["shared_state"]
            assert shared.merged_evidence is not None
            assert shared.gating_decision is not None
            _notify(on_progress, "[emit_decision] 正在生成临床会诊纪要与离线报告……")

            decision_core = _assemble_decision(shared)
            retrieval_traces = state.get("retrieval_traces_by_role", {})
            narrative_md = generate_narrative_report(
                decision_core,
                latest_opinions=shared.latest_opinions,
                base_anchors=shared.base_anchors,
                clinical_facts=(
                    *views.pulmonology_view.clinical_facts, *views.rheumatology_view.clinical_facts,
                ),
                source_facts=shared.source_facts,
                model=models_map.get("reporter"),
                config=configs_map.get("reporter"),
                on_progress=on_progress,
            )
            decision = decision_core.model_copy(
                update={"narrative_report_md": narrative_md}
            )

            elapsed = dict(state.get("elapsed_seconds_by_node", {}))
            elapsed["emit_decision"] = round(time.perf_counter() - t0, 3)
            total_elapsed = round(time.perf_counter() - run_start, 3)

            metrics = MDDRunMetrics(
                ablation_mode=shared.ablation_mode,
                active_specialties=list(shared.active_specialties),
                has_hrct=shared.has_hrct,
                arbitration_rounds_used=len(shared.arbitration_rounds),
                recheck_calls_by_specialty=dict(
                    state.get("recheck_calls_by_specialty", {})
                ),
                ct_probes_pass1=state.get("ct_probes_pass1", 0),
                ct_probes_pass2=state.get("ct_probes_pass2", 0),
                rag_calls_by_role={
                    role: len(traces) for role, traces in retrieval_traces.items()
                },
                unique_guidelines_cited=len(decision.cited_guideline_ids),
                conflicts_identified=len(shared.conflicts),
                conflicts_resolved=len(decision.resolved_conflicts),
                conflicts_unresolved=len(decision.unresolved_conflicts),
                false_gaps_resolved=len(shared.merged_evidence.resolved_false_gaps),
                pending_gaps_count=len(shared.merged_evidence.pending_gaps),
                true_gaps_count=len(shared.merged_evidence.true_gaps),
                elapsed_seconds_by_node=elapsed,
                total_elapsed_seconds=total_elapsed,
            )

            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            tool_metadata = _collect_tool_metadata(
                active_retriever=active_retriever,
                has_hrct=shared.has_hrct,
                ct_config=ct_config,
                ct_session=ct_session,
                owned_ct_session=owned_ct_session,
                ct_quant_config=ct_quant_config,
            )
            trace = MDDTrace(
                run_id=paired.run_id(ablation_mode) if paired else (run_uuid or uuid4()).hex[:12],
                pair_id=paired.pair_id if paired else None,
                timestamp=timestamp,
                case_id=shared.case_id,
                ablation_mode=shared.ablation_mode,
                llm_metadata=llm_metadata,
                tool_metadata=tool_metadata,
                ct_series=state.get("ct_series"),
                ct_quant=state.get("ct_quant"),
                case_views=views.model_copy(update={
                    "radiology_view": views.radiology_view.model_copy(update={"hrct_dicom_path": None})
                }),
                initial_opinions=shared.initial_opinions,
                latest_opinions=shared.latest_opinions,
                radiology_reading_initial=state.get("radiology_reading_initial"),
                radiology_reading_latest=state.get("radiology_reading_latest"),
                arbitration_rounds=shared.arbitration_rounds,
                conflicts=shared.conflicts,
                merged_evidence=shared.merged_evidence,
                protocol=("deliberation-11" if staged else "deliberation-10" if process_review else
                          "deliberation-8" if review_draft else "deliberation-7"),
                consensus=shared.consensus, merge_comparison=shared.merge_comparison,
                decision_comparison=shared.decision_comparison,
                belief=shared.belief, forecast_timing=shared.forecast_timing,
                process_review=shared.process_review,
                decision_review=state.get("decision_review"),
                replayed_from=state.get("replayed_from"),
                discussion_opinions=state["discussion_opinions"],
                integration=IntegrationAudit(
                    scopes=shared.scopes, evidence=shared.evidence_map, merge=shared.merge_attributions,
                    decision=shared.final_attributions,
                ) if shared.evidence_map is not None else None,
                revision=shared.revision,
                raw_ct_observations=list(state.get("raw_ct_observations", [])),
                retrieval_traces_by_role=retrieval_traces,
                decision=decision,
                metrics=metrics,
            )
            return {
                "decision": decision,
                "trace": trace,
                "elapsed_seconds_by_node": elapsed,
            }

        graph = StateGraph(_GraphState)
        graph.add_node("intake", _node_intake)
        graph.add_node("specialist_review", _node_specialist_review)
        graph.add_node("chair_arbitration", _node_chair_arbitration)
        graph.add_node("after_discussion", _after_discussion)
        graph.add_node("evidence_merge", _node_evidence_merge)
        graph.add_node("evidence_gating", _node_evidence_gating)
        if use_c:
            graph.add_node("revision", _node_revision)
        if review_draft:
            graph.add_node("ratify", _node_ratify)
        graph.add_node("emit_decision", _node_emit_decision)

        start = "intake"
        initial: _GraphState = {"case_input": case_input, "case_views": case_views}
        shared_calls = []
        if review_draft and paired and "draft" in paired.branches:
            saved, shared_calls = paired.branches["draft"]
            initial = deepcopy(saved)
            initial["shared_state"].ablation_mode = ablation_mode
            initial["elapsed_seconds_by_node"] = {}
            start = "ratify"
        elif paired and "discussion" in paired.branches:
            revised = use_c and "revised" in paired.branches
            saved, shared_calls = paired.branches["revised" if revised else "discussion"]
            initial = deepcopy(saved)
            initial["shared_state"].ablation_mode = ablation_mode
            initial["elapsed_seconds_by_node"] = {}
            start = "revision" if use_c and not revised else "evidence_merge"
            _notify(on_progress, f"[paired] 复用已完成的{'判断复议' if revised else '常规讨论'}。")
        graph.add_edge(START, start)
        graph.add_edge("intake", "specialist_review")
        graph.add_edge("specialist_review", "chair_arbitration" if max_rounds else "after_discussion")
        graph.add_conditional_edges(
            "chair_arbitration", _route_after_arbitration, ["chair_arbitration", "after_discussion"],
        )
        if use_c:
            graph.add_edge("after_discussion", "revision")
            graph.add_edge("revision", "evidence_merge")
        else:
            graph.add_edge("after_discussion", "evidence_merge")
        graph.add_edge("evidence_merge", "evidence_gating")
        if review_draft:
            graph.add_edge("evidence_gating", "ratify")
            graph.add_edge("ratify", "emit_decision")
        else:
            graph.add_edge("evidence_gating", "emit_decision")
        graph.add_edge("emit_decision", END)

        compiled = graph.compile()
        try:
            with capture_llm_usage() as llm_calls:
                llm_calls.extend(shared_calls)
                final_state = compiled.invoke(initial)
        finally:
            if owned_ct_session is not None and not paired:
                owned_ct_session.close()

    trace_result: MDDTrace = final_state["trace"]
    updated_metrics = trace_result.metrics.model_copy(
        update={
            "llm_calls": list(llm_calls),
            "total_llm_requests": sum(c.requests for c in llm_calls),
            "new_llm_requests": sum(c.requests for c in llm_calls if not c.restored and not c.shared_from),
            "total_llm_retries": sum(c.retries for c in llm_calls),
            "total_input_tokens": sum(c.input_tokens for c in llm_calls),
            "total_output_tokens": sum(c.output_tokens for c in llm_calls),
            "total_reasoning_tokens": sum(c.reasoning_tokens for c in llm_calls),
        }
    )
    trace_result = trace_result.model_copy(
        update={
            "metrics": updated_metrics,
            "decision": trace_result.decision.model_copy(update={"metrics": updated_metrics}),
        }
    )
    saved_dir: Path | None = None
    if save_outputs:
        saved_dir = save_mdd_outputs(trace_result, output_root=output_dir)
        _notify(on_progress, f"[emit_decision] 已落盘全部会诊产物至：{saved_dir}")
    return trace_result, saved_dir
