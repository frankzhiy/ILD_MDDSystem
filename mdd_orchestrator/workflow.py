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
    recheck_history,
    infer_population_group,
    managed_specialist_model,
)
from configs.ct_quant_config import CTQuantConfig, load_ct_quant_config
from configs.ct_reader_config import CTReaderConfig, load_ct_reader_config
from configs.llm_config import LLMConfig, LLMParams, load_llm_config, load_llm_params
from configs.ragflow_config import load_ragflow_params
from intake.run import run_intake
from llm.client import capture_llm_usage, exploration_limits
from llm.checkpoint import shared_calls
from schemas.protocol import GROUPS, PROTOCOL, AblationMode, ProtocolId
from schemas.metacognition import MetaAudit, MetaBudget
from mdd_orchestrator.metacognition import Team
from mdd_orchestrator.chair import reassessment_queries, run_chair_arbitration, run_evidence_merge
from mdd_orchestrator.meta_final import render_clinical
from mdd_orchestrator.reporter import save_mdd_outputs
from schemas.case_views import CaseInput, CaseViews
from schemas.mdd_decision import LLMCallMetrics, MDDDecision, MDDRunMetrics, MDDTrace
from schemas.mdd_state import (
    ArbitrationRoundRecord,
    DiagnosticConclusion,
    EstablishedPhenotype,
    QueryResponse,
    SharedMDDState,
    reported_clinical_ids,
    TargetedQuery,
)
from schemas.radiology_reading import HRCTReadingRecord, PatternCandidate
from schemas.specialist_opinion import SpecialistOpinion, Specialty
from tools.ct_input import CTStudySession, open_ct_session
from tools.ct_metadata import describe_ct_views, visual_review_scope
from tools.ct_quant import CTQuantRecord, run_ct_quant
from tools.ct_reader.cache import CTObservationRecord
from tools.ct_reader.dicom import CTSeriesInfo
from tools.ct_reader.session import CTReadSession
from tools.ragflow.retrieve import RagFlowRetriever, RetrievalResult


_ALL_ROLES = (
    "radiology",
    "pulmonology",
    "rheumatology",
    "pathology",
    "chair",
)


class _GraphState(TypedDict, total=False):
    case_input: CaseInput | None
    case_views: CaseViews | None
    shared_state: SharedMDDState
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
    trace: MDDTrace
    metacognition: MetaAudit


class PairedRun(ExitStack):
    """同一病例与采样条件下的初评快照。各分支单独持有会诊和工具状态。"""

    def __init__(self, pair_id: str):
        super().__init__()
        self.pair_id = pair_id
        self._inputs: tuple[Any, ...] | None = None
        self._independent: dict[str, Any] | None = None
        self.meta_snapshots: dict = {}
        self.initial_reader = None
        self.initial: tuple[_GraphState, list[LLMCallMetrics]] | None = None

    def check_inputs(self, *inputs: Any, independent: dict[str, Any] | None = None) -> None:
        """仅允许改变会诊组别，防止不同条件共用同一份初评。"""
        if self._inputs is None:
            self._inputs = deepcopy(inputs)
        elif inputs != self._inputs:
            raise ValueError("同一配对必须使用一致的病例、模型配置和预算")
        # 仅启用监控反馈的组需要独立模型，首次启用时固定其配置。
        if independent is not None:
            if self._independent is None:
                self._independent = deepcopy(independent)
            elif independent != self._independent:
                raise ValueError("同一配对必须使用一致的独立评估配置")

    def run_id(self, mode: AblationMode) -> str:
        return uuid5(UUID(self.pair_id), mode).hex[:12]

    def remember_initial(self, state: _GraphState, calls: list[LLMCallMetrics]) -> None:
        if self.initial is not None:
            return
        origin = state["shared_state"].ablation_mode
        self.initial = deepcopy(state), [
            c.model_copy(update={"shared_from": c.shared_from or origin, "restored": False}) for c in calls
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
    roles = (*_ALL_ROLES, "independent") if independent else _ALL_ROLES
    for role in roles:
        cfg = role_configs.get(role)
        if isinstance(cfg, LLMConfig):
            metadata[role] = cfg.safe_metadata()
        elif isinstance(cfg, LLMParams):
            metadata[role] = cfg.model_dump()
        elif role_models:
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


def _usage(metrics, llm_calls):
    return metrics.model_copy(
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


def _assemble_decision(shared: SharedMDDState) -> MDDDecision:
    """病因判断由终判产生。独立成立的肺部病变和影像模式沿用证据合并结果。"""
    merged, gating = shared.merged_evidence, shared.gating_decision
    assert merged is not None and gating is not None
    conclusions: list[DiagnosticConclusion | EstablishedPhenotype] = list(gating.conclusions)
    if merged.established_phenotype:
        conclusions.append(merged.established_phenotype)
    selected = merged.selected_pattern(shared.initial_opinions.get("radiology"))
    return MDDDecision(
        case_id=shared.case_id,
        ablation_mode=shared.ablation_mode,
        protocol=PROTOCOL,
        final_stage=gating.final_stage,
        stage_rationale=gating.stage_rationale,
        stage_cited_guidelines=gating.stage_cited_guidelines,
        conclusions=conclusions,
        admission=gating.admission,
        comparisons=gating.comparisons,
        opposing_fact_ids=gating.opposing_fact_ids,
        pattern_choice=merged.pattern_choice,
        pattern_reason=merged.pattern_reason,
        pattern_fact_ids=merged.pattern_fact_ids,
        working_pattern=selected.pattern if selected else None,
        pattern_components=selected.components if selected else [],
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

    if admission := shared.gating_decision.admission:
        for cid in admission.guideline_ids:
            _add(cid)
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
    ablation_mode: AblationMode = "full",
    protocol: ProtocolId = PROTOCOL,
    budget: MetaBudget | None = None,
    task_digest: str | None = None,
    paired: PairedRun | None = None,
    run_uuid: UUID | None = None,
    max_rounds: int | None = None,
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
    if protocol != PROTOCOL:
        raise ValueError(f"不支持的会诊协议: {protocol!r}")
    if ablation_mode not in GROUPS:
        raise ValueError(f"不支持的消融模式: {ablation_mode!r}")
    budget = budget or MetaBudget()
    group = GROUPS[ablation_mode]
    if (case_input is None) == (case_views is None):
        raise ValueError("必须且只能提供 case_input 或 case_views 之一")
    if max_rounds is not None and max_rounds < 0:
        raise ValueError("max_rounds 不能为负数")
    if max_ct_probes is not None and max_ct_probes < 0:
        raise ValueError("max_ct_probes 不能为负数")

    models_map = dict(role_models or {})
    configs_map = dict(role_configs or {})
    llm_metadata = _collect_llm_metadata(
        independent=group.feedback,
        role_models=models_map,
        role_configs=configs_map,
    )

    for settings in llm_metadata.values():
        settings.update(profile_max_steps=settings.get("max_steps"), profile_max_tokens=settings.get("max_tokens"),
                        max_steps=budget.max_model_requests, max_tokens=None)
    if paired:
        paired.check_inputs(
            protocol, budget, task_digest, case_input, case_views, max_rounds, max_ct_probes,
            ct_config, ct_quant_config, ct_quant_record, id(ct_session), {r: llm_metadata[r] for r in _ALL_ROLES},
            independent=llm_metadata.get("independent"),
        )

    run_start = time.perf_counter()
    rag_cm = nullcontext(retriever) if retriever is not None else RagFlowRetriever()
    owned_ct_session = None
    branch_reader = None
    execution_id = paired.pair_id if paired else (run_uuid or uuid4()).hex
    if not task_digest:
        # 直接调用没有 CLI 为本次任务建立的私有初评目录。
        def scoped_cache(cfg, leaf):
            if cfg.cache_dir is None:
                return cfg
            return cfg.model_copy(update={"cache_dir": cfg.cache_dir / execution_id / leaf})

        if ct_session is None:
            ct_config = scoped_cache(ct_config or load_ct_reader_config(), "initial")
        if ct_quant_record is None:
            ct_quant_config = scoped_cache(ct_quant_config or load_ct_quant_config(), "quant")

    with rag_cm as active_retriever:

        def _ensure_ct_session(views: CaseViews) -> CTReaderSession | None:
            nonlocal owned_ct_session
            if branch_reader is not None:
                return branch_reader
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
                clinical_fact_ids=reported_clinical_ids(views),
                polarities={f.fact_id: f.polarity for f in (
                    *views.pulmonology_view.clinical_facts, *views.rheumatology_view.clinical_facts,
                    *(views.pathology_view.pathology_facts if views.pathology_view else []),
                )},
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
            with shared_calls():
                return _independent_reviews(state)

        def _independent_reviews(state: _GraphState) -> dict[str, Any]:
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
                ct_series: CTSeriesInfo | None = None
                ct_quant: CTQuantRecord | None = None
                raw_ct_obs: list[CTObservationRecord] = []

                for spec in shared.active_specialties:
                    res = futures[spec].result()
                    initial_opinions[spec] = res.opinion
                    retrieval_traces[spec] = list(res.retrieval_trace)
                    if spec == "radiology":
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
                "ct_series": ct_series,
                "ct_quant": ct_quant,
                "raw_ct_observations": raw_ct_obs,
                "ct_probes_pass1": ct_probes_pass1,
                "retrieval_traces_by_role": retrieval_traces,
                "elapsed_seconds_by_node": elapsed,
            }

        def _fill_radiology_context(
            queries: Sequence[TargetedQuery], shared: SharedMDDState,
        ) -> list[TargetedQuery]:
            """只回填主持人从本轮共享板的临床和病理原文中选出的记录。"""
            return [
                q.model_copy(
                    update={
                        "objective_context": "\n".join(
                            shared.source_facts[fid] for fid in q.context_fact_ids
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
            radiology_recheck_queries: list[TargetedQuery],
            radiology_recheck_responses: list[QueryResponse],
            raw_ct_obs: list[CTObservationRecord],
            retrieval_traces: dict[str, list[RetrievalResult]],
            recheck_calls: dict[Specialty, int],
            pass2_probes: int,
            ct_series: CTSeriesInfo | None,
            ct_quant: CTQuantRecord | None,
        ) -> tuple[list[QueryResponse], int]:
            responses_out: list[QueryResponse] = []
            if not dispatched:
                return responses_out, pass2_probes
            grouped: dict[Specialty, list[TargetedQuery]] = defaultdict(list)
            for query in dispatched:
                grouped[query.target_specialty].append(query)

            _notify(
                on_progress,
                f"[chair_arbitration] 唤醒专科进行定向复核（{', '.join(grouped.keys())}）……",
            )
            active_ct = _ensure_ct_session(views) if "radiology" in grouped else None
            prior_ct_snapshot = list(raw_ct_obs)

            def run_batch(batch: dict[Specialty, list[TargetedQuery]]) -> None:
                nonlocal pass2_probes
                with ThreadPoolExecutor(max_workers=len(batch)) as pool:
                    recheck_futures = {
                        spec: pool.submit(
                            copy_context().run,
                            _run_recheck_for_specialty,
                            spec,
                            case_views=views,
                            prior_opinion=latest_opinions[spec],
                            prior_ct_trace=prior_ct_snapshot,
                            prior_retrieval_trace=recheck_history(
                                latest_opinions[spec], retrieval_traces.get(spec, ())
                            ),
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
            return responses_out, pass2_probes

        def _backfill_reading(
            *,
            views: CaseViews,
            ct_series: CTSeriesInfo | None,
            raw_ct_obs: Sequence[CTObservationRecord],
            ct_quant: CTQuantRecord | None,
            opinion: SpecialistOpinion,
            final_candidate: PatternCandidate | None,
            final_fact_ids: list[str],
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
                    final_candidate=final_candidate, final_fact_ids=final_fact_ids,
                    recheck_queries=recheck_queries,
                    recheck_responses=recheck_responses,
                    on_progress=on_progress,
                )

        def _node_chair_arbitration(state: _GraphState) -> dict[str, Any]:
            t0 = time.perf_counter()
            views = state["case_views"]
            assert views is not None
            shared = state["shared_state"]
            retrieval_traces = {
                k: list(v)
                for k, v in state.get("retrieval_traces_by_role", {}).items()
            }
            latest_opinions = dict(shared.latest_opinions)
            radiology_recheck_queries = list(state.get("radiology_recheck_queries", []))
            radiology_recheck_responses = list(state.get("radiology_recheck_responses", []))
            raw_ct_obs = list(state.get("raw_ct_observations", []))
            recheck_calls = dict(state.get("recheck_calls_by_specialty", {}))
            pass2_probes = state.get("ct_probes_pass2", 0)
            ct_series = state.get("ct_series")
            ct_quant = state.get("ct_quant")
            arbitration_rounds = list(shared.arbitration_rounds)
            round_idx = shared.current_round + 1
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

            can_dispatch = shared.max_rounds is None or round_idx <= shared.max_rounds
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
            dispatched = _fill_radiology_context(dispatched, shared)
            all_responses, pass2_probes = _dispatch_recheck_batch(
                dispatched,
                views=views,
                latest_opinions=latest_opinions,
                radiology_recheck_queries=radiology_recheck_queries,
                radiology_recheck_responses=radiology_recheck_responses,
                raw_ct_obs=raw_ct_obs,
                retrieval_traces=retrieval_traces,
                recheck_calls=recheck_calls,
                pass2_probes=pass2_probes,
                ct_series=ct_series,
                ct_quant=ct_quant,
            )
            changes = {
                role: op for role, op in latest_opinions.items()
                if op != shared.latest_opinions.get(role)
            }
            round_record = ArbitrationRoundRecord(
                round_index=round_idx,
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

            updated_shared = shared.model_copy(
                update={
                    "visual_review_scope": visual_review_scope(ct_series, raw_ct_obs) if ct_series else None,
                    "ct_availability": describe_ct_views(ct_series, raw_ct_obs),
                    "current_round": round_idx,
                    "latest_opinions": latest_opinions,
                    "arbitration_rounds": arbitration_rounds,
                    "conflicts": conflicts,
                }
            )

            elapsed = dict(state.get("elapsed_seconds_by_node", {}))
            node = "chair_arbitration"
            elapsed[node] = round(
                elapsed.get(node, 0.0) + (time.perf_counter() - t0),
                3,
            )
            return {
                "shared_state": updated_shared,
                "radiology_recheck_queries": radiology_recheck_queries,
                "radiology_recheck_responses": radiology_recheck_responses,
                "raw_ct_observations": raw_ct_obs,
                "retrieval_traces_by_role": retrieval_traces,
                "recheck_calls_by_specialty": recheck_calls,
                "ct_probes_pass2": pass2_probes,
                "elapsed_seconds_by_node": elapsed,
            }

        def _usual_discussion(state: _GraphState) -> _GraphState:
            # 由主持人结束讨论，避免图递归深度成为隐含的仲裁轮次上限。
            while True:
                state.update(_node_chair_arbitration(state))
                state["metacognition"].usual_retrieval_counts.append({
                    role: len(rows) for role, rows in state["retrieval_traces_by_role"].items()
                })
                shared = state["shared_state"]
                if not shared.arbitration_rounds[-1].dispatched_queries or (
                    shared.max_rounds is not None and shared.current_round >= shared.max_rounds
                ):
                    return state

        def _node_evidence_merge(state: _GraphState) -> dict[str, Any]:
            t0 = time.perf_counter()
            shared = state["shared_state"]
            _notify(on_progress, "[evidence_merge] 正在合并专科意见与全局证据……")
            result = run_evidence_merge(
                shared,
                model=models_map.get("chair"), config=configs_map.get("chair"), on_progress=on_progress,
            )
            updated = shared.model_copy(update={
                "merged_evidence": result.merged, "conflicts": list(result.merged.updated_conflicts),
            })
            elapsed = dict(state.get("elapsed_seconds_by_node", {}))
            elapsed["evidence_merge"] = round(time.perf_counter()-t0, 3)
            return {"shared_state": updated, "elapsed_seconds_by_node": elapsed}

        def _fork(state: _GraphState) -> dict[str, MetaAudit]:
            """仅初评可跨五组复用。任何后续工具状态都不写回初评。"""
            nonlocal branch_reader, owned_ct_session
            if paired:
                paired.remember_initial(state, llm_calls)
            shared = state["shared_state"]
            if shared.has_hrct:
                if ct_session is not None:
                    if paired and paired.initial_reader is None:
                        paired.initial_reader = deepcopy(ct_session)
                    branch_reader = deepcopy(paired.initial_reader) if paired else ct_session
                else:
                    if owned_ct_session is not None:
                        owned_ct_session.close()
                        owned_ct_session = None
                    cfg = ct_config or load_ct_reader_config()
                    if cfg.cache_dir:
                        cfg = cfg.model_copy(update={
                            "cache_dir": cfg.cache_dir / execution_id / ablation_mode,
                        })
                    path = state["case_views"].radiology_view.hrct_dicom_path
                    branch_reader = owned_ct_session = open_ct_session(path, config=cfg)
                    if isinstance(branch_reader, CTStudySession):
                        branch_reader.select_primary(state["ct_series"].parameters.reference)
            return {"metacognition": MetaAudit(
                budget=budget, max_ct_probes=max_ct_probes, usual_rounds=max_rounds,
                initial_retrieval_counts={k: len(v) for k, v in state["retrieval_traces_by_role"].items()},
            )}

        def _team_cycle(state: _GraphState) -> _GraphState:
            started = time.perf_counter()
            team = Team(
                state, state["metacognition"], active_retriever, models_map, configs_map,
                on_progress, llm_calls, paired,
            )
            if group.usual:
                if team.finish(None):
                    raise ValueError("常规组终判未完成")
                rounds = team.shared.arbitration_rounds
                exhausted = not rounds or bool(rounds[-1].dispatched_queries and len(rounds) == max_rounds)
                team.audit.stop_kind = "resource_limited" if exhausted else "normal"
                team.audit.stop_reason = ("已达到常规核查轮次上限，按实际答复完成综合" if exhausted
                                          else rounds[-1].chair_notes or "常规讨论无进一步派发")
            else:
                team.run(branch_reader)
            state["elapsed_seconds_by_node"]["team"] = round(time.perf_counter() - started, 3)
            return state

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
            narrative_md = render_clinical(decision_core, shared.latest_opinions)
            decision = decision_core.model_copy(
                update={"narrative_report_md": narrative_md}
            )

            # 临床终判已经生成。报告补录不参与选序、复核、综合或配对共享。
            report_sheet = None
            if shared.has_hrct:
                report_sheet = _backfill_reading(
                    views=views, ct_series=state["ct_series"], raw_ct_obs=state["raw_ct_observations"],
                    ct_quant=state["ct_quant"], opinion=shared.latest_opinions["radiology"],
                    final_fact_ids=decision.pattern_fact_ids,
                    final_candidate=shared.merged_evidence.selected_pattern(shared.initial_opinions["radiology"]),
                    recheck_queries=state["radiology_recheck_queries"],
                    recheck_responses=state["radiology_recheck_responses"],
                )

            elapsed = dict(state.get("elapsed_seconds_by_node", {}))
            elapsed["emit_decision"] = round(time.perf_counter() - t0, 3)
            total_elapsed = round(time.perf_counter() - run_start, 3)

            metrics = MDDRunMetrics(
                protocol=protocol,
                action_batches=None if group.usual else len(state["metacognition"].states) - 1,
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

            metrics = _usage(metrics, llm_calls)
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
                run_id=paired.run_id(ablation_mode) if paired else execution_id[:12],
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
                radiology_reading_latest=report_sheet,
                arbitration_rounds=shared.arbitration_rounds,
                conflicts=shared.conflicts,
                merged_evidence=shared.merged_evidence,
                metacognition=state["metacognition"],
                task_digest=task_digest,
                protocol=protocol,
                raw_ct_observations=list(state.get("raw_ct_observations", [])),
                retrieval_traces_by_role=retrieval_traces,
                decision=decision,
                metrics=metrics,
            )
            return {
                "trace": trace,
                "elapsed_seconds_by_node": elapsed,
            }

        graph = StateGraph(_GraphState)
        graph.add_node("intake", _node_intake)
        graph.add_node("specialist_review", _node_specialist_review)
        graph.add_node("fork", _fork)
        graph.add_node("team", _team_cycle)
        graph.add_node("emit_decision", _node_emit_decision)

        start = "intake"
        initial: _GraphState = {"case_input": case_input, "case_views": case_views}
        shared_usage = []
        if paired and paired.initial is not None:
            saved, shared_usage = paired.initial
            initial = deepcopy(saved)
            initial["shared_state"].ablation_mode = ablation_mode
            initial["elapsed_seconds_by_node"] = {}
            start = "fork"
        graph.add_edge(START, start)
        graph.add_edge("intake", "specialist_review")
        graph.add_edge("specialist_review", "fork")
        if group.usual:
            graph.add_node("evidence_merge", _node_evidence_merge)
            if max_rounds == 0:
                graph.add_edge("fork", "evidence_merge")
            else:
                graph.add_node("chair_arbitration", _usual_discussion)
                graph.add_edge("fork", "chair_arbitration")
                graph.add_edge("chair_arbitration", "evidence_merge")
            graph.add_edge("evidence_merge", "team")
        else:
            graph.add_edge("fork", "team")
        graph.add_edge("team", "emit_decision")
        graph.add_edge("emit_decision", END)

        compiled = graph.compile()
        try:
            with (
                capture_llm_usage() as llm_calls,
                exploration_limits(max_model_requests=budget.max_model_requests, max_ct_probes=max_ct_probes),
            ):
                llm_calls.extend(shared_usage)
                final_state = compiled.invoke(initial)
        finally:
            if owned_ct_session is not None:
                owned_ct_session.close()

    trace_result: MDDTrace = final_state["trace"]
    saved_dir: Path | None = None
    if save_outputs:
        saved_dir = save_mdd_outputs(trace_result, output_root=output_dir)
        _notify(on_progress, f"[emit_decision] 已落盘全部会诊产物至：{saved_dir}")
    return trace_result, saved_dir
