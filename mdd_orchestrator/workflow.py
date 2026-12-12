"""团队级确定性状态机编排（LangGraph StateGraph，支持消融模式路由与机制 B/C 乐高式插拔）。"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path
import time
from typing import Any, Literal, TypedDict
from uuid import uuid4

from langgraph.graph import END, START, StateGraph
from pydantic_ai.models import Model

from agents.pathology_agent import run_pathology_recheck, run_pathology_review
from agents.pulmonology_agent import run_pulmonology_recheck, run_pulmonology_review
from agents.radiology_agent import run_radiology_recheck, run_radiology_review
from agents.radiology_agent.agent import CTReaderSession
from agents.rheumatology_agent import run_rheumatology_recheck, run_rheumatology_review
from agents.specialist_runtime import (
    GuidelineRetriever,
    SpecialistRecheckRunResult,
    collect_valid_chunk_ids,
)
from configs.ct_quant_config import CTQuantConfig
from configs.ct_reader_config import CTReaderConfig
from configs.llm_config import LLMConfig, LLMParams, load_llm_config, load_llm_params
from intake.run import run_intake
from mdd_orchestrator.chair import (
    run_baseline_gating,
    run_chair_arbitration,
    run_evidence_merge,
)
from mdd_orchestrator.reporter import generate_narrative_report, save_mdd_outputs
from schemas.case_views import CaseInput, CaseViews
from schemas.mdd_decision import MDDDecision, MDDRunMetrics, MDDTrace
from schemas.mdd_state import (
    AblationMode,
    ArbitrationRoundRecord,
    QueryResponse,
    SharedMDDState,
    TargetedQuery,
)
from schemas.specialist_opinion import SpecialistOpinion, Specialty
from tools.ct_input import open_ct_session
from tools.ct_quant import CTQuantRecord, run_ct_quant
from tools.ct_reader.cache import CTObservationRecord
from tools.ct_reader.dicom import CTSeriesInfo
from tools.ct_reader.session import CTReadSession
from tools.ragflow.retrieve import RagFlowRetriever, RetrievalResult

_ALL_ROLES = (
    "intake",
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
    ct_series: CTSeriesInfo | None
    ct_quant: CTQuantRecord | None
    raw_ct_observations: list[CTObservationRecord]
    retrieval_traces_by_role: dict[str, list[RetrievalResult]]
    recheck_calls_by_specialty: dict[Specialty, int]
    ct_probes_pass2: int
    elapsed_seconds_by_node: dict[str, float]
    decision: MDDDecision
    trace: MDDTrace


def _notify(on_progress: Callable[[str], None] | None, message: str) -> None:
    if on_progress is not None:
        on_progress(message)


def _collect_llm_metadata(
    *,
    role_models: dict[str, Model],
    role_configs: dict[str, LLMConfig | LLMParams],
    skip_intake: bool = False,
) -> dict[str, dict[str, Any]]:
    metadata: dict[str, dict[str, Any]] = {}
    has_injected_models = bool(role_models)
    for role in _ALL_ROLES:
        if role == "intake" and skip_intake and role not in role_models and role not in role_configs:
            continue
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
    for conclusion in shared.gating_decision.conclusions:
        for cite in conclusion.cited_guidelines:
            _add(cite.chunk_id)
    for workup in shared.gating_decision.recommended_workups:
        for cite in workup.cited_guidelines:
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
    max_ct_probes: int,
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
        )
    raise ValueError(f"未知专科类型: {specialty!r}")


def run_mdd_workflow(
    case_input: CaseInput | None = None,
    *,
    case_views: CaseViews | None = None,
    ablation_mode: AblationMode = "A",
    max_rounds: int = 2,
    max_ct_probes: int = 3,
    intake_cache_dir: Path | None = None,
    output_dir: Path | None = None,
    save_outputs: bool = True,
    use_ct_cache: bool = True,
    force_refresh_intake: bool = False,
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
    if ablation_mode != "A":
        raise NotImplementedError(
            f"消融模式 {ablation_mode!r} 尚未实现（机制 B/C 将按插拔契约后续接入），当前仅支持 'A'。"
        )
    if (case_input is None) == (case_views is None):
        raise ValueError("必须且只能提供 case_input 或 case_views 之一")
    if max_rounds < 0:
        raise ValueError("max_rounds 不能为负数")
    if max_ct_probes < 0:
        raise ValueError("max_ct_probes 不能为负数")

    models_map = dict(role_models or {})
    configs_map = dict(role_configs or {})
    llm_metadata = _collect_llm_metadata(
        role_models=models_map,
        role_configs=configs_map,
        skip_intake=case_views is not None,
    )

    run_start = time.perf_counter()
    rag_cm = nullcontext(retriever) if retriever is not None else RagFlowRetriever()
    owned_ct_session: CTReadSession | None = None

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
                    use_cache=use_ct_cache,
                )
            return owned_ct_session

        def _node_intake(state: _GraphState) -> dict[str, Any]:
            t0 = time.perf_counter()
            _notify(on_progress, "[intake] 正在准备视角隔离视图……")
            views = state.get("case_views")
            if views is None:
                raw_input = state.get("case_input")
                assert raw_input is not None
                _, views = run_intake(
                    raw_input,
                    model=models_map.get("intake"),
                    config=configs_map.get("intake"),
                    cache_dir=intake_cache_dir,
                    force_refresh=force_refresh_intake,
                )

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
                active_specialties=active_specs,
                has_hrct=has_hrct,
            )
            elapsed = dict(state.get("elapsed_seconds_by_node", {}))
            elapsed["intake"] = round(time.perf_counter() - t0, 3)
            return {
                "case_views": views,
                "shared_state": shared,
                "raw_ct_observations": [],
                "retrieval_traces_by_role": {},
                "recheck_calls_by_specialty": {},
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

            # 并发启动前在主线程预热 RAGFlow 目录，避免多线程重复请求 catalog
            if isinstance(active_retriever, RagFlowRetriever):
                active_retriever.load_catalog()

            def _run_radiology_initial() -> Any:
                active_quant = ct_quant_record
                dicom_path = views.radiology_view.hrct_dicom_path
                if (
                    active_quant is None
                    and ct_session is None
                    and dicom_path is not None
                    and dicom_path.strip()
                ):
                    _notify(on_progress, "正在进行 3D CT 定量分割与几何测量（Q1）……")
                    active_quant = run_ct_quant(
                        dicom_path,
                        config=ct_quant_config,
                        use_cache=use_ct_cache,
                    )
                active_ct = _ensure_ct_session(views)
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
                    "radiology": pool.submit(_run_radiology_initial),
                    "pulmonology": pool.submit(
                        run_pulmonology_review,
                        views.case_id,
                        views.pulmonology_view,
                        model=models_map.get("pulmonology"),
                        config=configs_map.get("pulmonology"),
                        retriever=active_retriever,
                    ),
                    "rheumatology": pool.submit(
                        run_rheumatology_review,
                        views.case_id,
                        views.rheumatology_view,
                        model=models_map.get("rheumatology"),
                        config=configs_map.get("rheumatology"),
                        retriever=active_retriever,
                    ),
                }
                if views.pathology_view is not None:
                    futures["pathology"] = pool.submit(
                        run_pathology_review,
                        views.case_id,
                        views.pathology_view,
                        model=models_map.get("pathology"),
                        config=configs_map.get("pathology"),
                        retriever=active_retriever,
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

            updated_shared = shared.model_copy(
                update={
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
                "retrieval_traces_by_role": retrieval_traces,
                "elapsed_seconds_by_node": elapsed,
            }

        def _node_chair_arbitration(state: _GraphState) -> dict[str, Any]:
            t0 = time.perf_counter()
            views = state["case_views"]
            assert views is not None
            shared = state["shared_state"]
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
            )
            retrieval_traces = {
                k: list(v)
                for k, v in state.get("retrieval_traces_by_role", {}).items()
            }
            retrieval_traces.setdefault("chair", []).extend(arb_res.retrieval_trace)

            can_dispatch = round_idx <= shared.max_rounds
            active_set = set(shared.active_specialties)
            dispatched: list[TargetedQuery] = (
                [
                    q
                    for q in arb_res.plan.dispatched_queries
                    if q.target_specialty in active_set
                    and not (q.target_specialty == "radiology" and not shared.has_hrct)
                ]
                if can_dispatch
                else []
            )

            latest_opinions = dict(shared.latest_opinions)
            raw_ct_obs = list(state.get("raw_ct_observations", []))
            recheck_calls = dict(state.get("recheck_calls_by_specialty", {}))
            pass2_probes = state.get("ct_probes_pass2", 0)
            ct_series = state.get("ct_series")
            ct_quant = state.get("ct_quant")
            all_responses: list[QueryResponse] = []

            if dispatched:
                grouped: dict[Specialty, list[TargetedQuery]] = defaultdict(list)
                for query in dispatched:
                    grouped[query.target_specialty].append(query)

                _notify(
                    on_progress,
                    f"[chair_arbitration] 唤醒专科进行定向复核（{', '.join(grouped.keys())}）……",
                )
                active_ct = _ensure_ct_session(views) if "radiology" in grouped else None
                prior_ct_snapshot = list(raw_ct_obs)

                with ThreadPoolExecutor(max_workers=len(grouped)) as pool:
                    recheck_futures = {
                        spec: pool.submit(
                            _run_recheck_for_specialty,
                            spec,
                            case_views=views,
                            prior_opinion=latest_opinions[spec],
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
                        for spec, spec_queries in grouped.items()
                    }
                    for spec, fut in recheck_futures.items():
                        rec_res = fut.result()
                        latest_opinions[spec] = rec_res.result.updated_opinion
                        all_responses.extend(rec_res.result.responses)
                        retrieval_traces.setdefault(spec, []).extend(rec_res.retrieval_trace)
                        recheck_calls[spec] = recheck_calls.get(spec, 0) + 1
                        if spec == "radiology":
                            new_ct_records = getattr(rec_res, "ct_trace", [])
                            raw_ct_obs.extend(new_ct_records)
                            pass2_probes += sum(
                                1 for rec in new_ct_records if rec.kind == "probe"
                            )

            round_record = ArbitrationRoundRecord(
                round_index=round_idx,
                consensus_points=list(arb_res.plan.consensus_points),
                identified_conflicts=list(arb_res.plan.identified_conflicts),
                auto_resolved_queries=list(arb_res.plan.auto_resolved_queries),
                dispatched_queries=dispatched,
                responses=all_responses,
                chair_notes=arb_res.plan.chair_notes,
            )
            updated_shared = shared.model_copy(
                update={
                    "current_round": round_idx,
                    "latest_opinions": latest_opinions,
                    "arbitration_rounds": [*shared.arbitration_rounds, round_record],
                    "conflicts": list(arb_res.plan.conflicts),
                }
            )
            elapsed = dict(state.get("elapsed_seconds_by_node", {}))
            elapsed["chair_arbitration"] = round(
                elapsed.get("chair_arbitration", 0.0) + (time.perf_counter() - t0),
                3,
            )
            return {
                "shared_state": updated_shared,
                "last_round_dispatched": bool(dispatched),
                "raw_ct_observations": raw_ct_obs,
                "retrieval_traces_by_role": retrieval_traces,
                "recheck_calls_by_specialty": recheck_calls,
                "ct_probes_pass2": pass2_probes,
                "elapsed_seconds_by_node": elapsed,
            }

        def _route_after_arbitration(
            state: _GraphState,
        ) -> Literal["chair_arbitration", "evidence_merge"]:
            shared = state["shared_state"]
            if state.get("last_round_dispatched") and shared.current_round < shared.max_rounds:
                return "chair_arbitration"
            return "evidence_merge"

        def _node_evidence_merge(state: _GraphState) -> dict[str, Any]:
            t0 = time.perf_counter()
            shared = state["shared_state"]
            _notify(on_progress, "[evidence_merge] 正在合并全局证据并核销假缺失……")
            merge_res = run_evidence_merge(
                shared,
                model=models_map.get("chair"),
                config=configs_map.get("chair"),
            )
            updated_shared = shared.model_copy(
                update={
                    "merged_evidence": merge_res.merged,
                    "conflicts": list(merge_res.merged.updated_conflicts),
                }
            )
            elapsed = dict(state.get("elapsed_seconds_by_node", {}))
            elapsed["evidence_merge"] = round(time.perf_counter() - t0, 3)
            return {
                "shared_state": updated_shared,
                "elapsed_seconds_by_node": elapsed,
            }

        def _node_evidence_gating(state: _GraphState) -> dict[str, Any]:
            t0 = time.perf_counter()
            views = state["case_views"]
            assert views is not None
            shared = state["shared_state"]
            _notify(on_progress, "[evidence_gating] 正在判定决策深度（Stage 1–3）与检查计划……")

            retrieval_traces = {
                k: list(v)
                for k, v in state.get("retrieval_traces_by_role", {}).items()
            }
            all_prior_traces = [
                res for traces in retrieval_traces.values() for res in traces
            ]
            # 机制 C 未来将在此节点按 ablation_mode 乐高式替换裁决实现
            gating_res = run_baseline_gating(
                shared,
                age=views.radiology_view.base_anchors.age,
                prior_retrieval_traces=all_prior_traces,
                model=models_map.get("chair"),
                config=configs_map.get("chair"),
                retriever=active_retriever,
            )
            retrieval_traces.setdefault("chair", []).extend(gating_res.retrieval_trace)
            updated_shared = shared.model_copy(
                update={"gating_decision": gating_res.decision}
            )
            elapsed = dict(state.get("elapsed_seconds_by_node", {}))
            elapsed["evidence_gating"] = round(time.perf_counter() - t0, 3)
            return {
                "shared_state": updated_shared,
                "retrieval_traces_by_role": retrieval_traces,
                "elapsed_seconds_by_node": elapsed,
            }

        def _node_emit_decision(state: _GraphState) -> dict[str, Any]:
            t0 = time.perf_counter()
            views = state["case_views"]
            assert views is not None
            shared = state["shared_state"]
            assert shared.merged_evidence is not None
            assert shared.gating_decision is not None
            _notify(on_progress, "[emit_decision] 正在撰写临床会诊纪要与生成产物报告……")

            resolved_conflicts = [c for c in shared.conflicts if c.resolved]
            unresolved_conflicts = [c for c in shared.conflicts if not c.resolved]
            cited_ids = _collect_cited_guideline_ids(shared)
            gating = shared.gating_decision

            decision_core = MDDDecision(
                case_id=shared.case_id,
                ablation_mode=shared.ablation_mode,
                final_stage=gating.final_stage,
                stage_rationale=gating.stage_rationale,
                stage_cited_guidelines=list(gating.stage_cited_guidelines),
                conclusions=list(gating.conclusions),
                recommended_workups=list(gating.recommended_workups),
                unresolved_conflicts=unresolved_conflicts,
                resolved_conflicts=resolved_conflicts,
                resolved_false_gaps=list(shared.merged_evidence.resolved_false_gaps),
                pending_gaps=list(shared.merged_evidence.pending_gaps),
                true_gaps=list(shared.merged_evidence.true_gaps),
                cited_guideline_ids=cited_ids,
                narrative_report_md="",
            )

            retrieval_traces = state.get("retrieval_traces_by_role", {})
            all_traces = [res for traces in retrieval_traces.values() for res in traces]
            valid_chunk_ids = collect_valid_chunk_ids(all_traces)
            narrative_md = generate_narrative_report(
                decision_core,
                initial_opinions=shared.initial_opinions,
                latest_opinions=shared.latest_opinions,
                arbitration_rounds=shared.arbitration_rounds,
                merged_evidence=shared.merged_evidence,
                valid_chunk_ids=valid_chunk_ids,
                model=models_map.get("reporter"),
                config=configs_map.get("reporter"),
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
                ct_probes_pass2=state.get("ct_probes_pass2", 0),
                rag_calls_by_role={
                    role: len(traces) for role, traces in retrieval_traces.items()
                },
                unique_guidelines_cited=len(cited_ids),
                conflicts_identified=len(shared.conflicts),
                conflicts_resolved=len(resolved_conflicts),
                conflicts_unresolved=len(unresolved_conflicts),
                false_gaps_resolved=len(shared.merged_evidence.resolved_false_gaps),
                pending_gaps_count=len(shared.merged_evidence.pending_gaps),
                true_gaps_count=len(shared.merged_evidence.true_gaps),
                elapsed_seconds_by_node=elapsed,
                total_elapsed_seconds=total_elapsed,
            )

            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            trace = MDDTrace(
                run_id=uuid4().hex[:12],
                timestamp=timestamp,
                case_id=shared.case_id,
                ablation_mode=shared.ablation_mode,
                llm_metadata=llm_metadata,
                ct_series=state.get("ct_series"),
                ct_quant=state.get("ct_quant"),
                case_views=views,
                initial_opinions=shared.initial_opinions,
                latest_opinions=shared.latest_opinions,
                arbitration_rounds=shared.arbitration_rounds,
                conflicts=shared.conflicts,
                merged_evidence=shared.merged_evidence,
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
        graph.add_node("evidence_merge", _node_evidence_merge)
        graph.add_node("evidence_gating", _node_evidence_gating)
        graph.add_node("emit_decision", _node_emit_decision)

        graph.add_edge(START, "intake")
        graph.add_edge("intake", "specialist_review")
        graph.add_edge("specialist_review", "chair_arbitration")
        graph.add_conditional_edges(
            "chair_arbitration",
            _route_after_arbitration,
            {
                "chair_arbitration": "chair_arbitration",
                "evidence_merge": "evidence_merge",
            },
        )
        graph.add_edge("evidence_merge", "evidence_gating")
        graph.add_edge("evidence_gating", "emit_decision")
        graph.add_edge("emit_decision", END)

        compiled = graph.compile()
        try:
            final_state = compiled.invoke(
                {
                    "case_input": case_input,
                    "case_views": case_views,
                }
            )
        finally:
            if owned_ct_session is not None:
                owned_ct_session.close()

    trace_result: MDDTrace = final_state["trace"]
    saved_dir: Path | None = None
    if save_outputs:
        saved_dir = save_mdd_outputs(trace_result, output_root=output_dir)
        _notify(on_progress, f"[emit_decision] 已落盘全部会诊产物至：{saved_dir}")
    return trace_result, saved_dir
