"""中立终判、回流和只读成文。"""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import nullcontext
import json
from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict, Field, model_validator
from pydantic_ai import Agent, ModelRetry, RunContext, UsageLimits
from pydantic_ai.models import Model

from agents.specialist_runtime import (
    GuidelineRetriever, SpecialistRagDeps, collect_valid_chunks_by_id, fact_choices,
    infer_population_group, managed_specialist_model, reference_choices, resolve_effective_max_steps,
    validate_patient_description,
)
from configs.llm_config import LLMConfig, LLMParams
from llm.client import ProgressCallback, run_agent_sync
from mdd_orchestrator.chair import (
    _clinical_gate, _load_chair_prompt, _register_chair_rag_tool, _serialize_gating_payload,
    collect_board_fact_ids, specialty_choices,
)
from mdd_orchestrator.reasoning import active_fact_ids, check_evidence
from schemas.admission import ADMISSION_PROMPT
from mdd_orchestrator.clinical_minutes import clinical_opinions, clinical_projection, clinical_sources, readable_sources
from mdd_orchestrator.reporter import assemble_minutes
from schemas.clinical_text import check_clinical_text
from schemas.mdd_decision import MDDDecision, MDDTrace
from schemas.mdd_state import (
    reported_clinical_ids,
    GatingDecision, GatingDraft, NonBlank, RecommendedWorkup, SharedMDDState, TreatmentGuidance, workup_name,
)
from schemas.protocol import GROUPS
from schemas.specialist_opinion import SpecialistOpinion, Specialty
from tools.ct_metadata import is_usable_observation
from tools.ragflow.retrieve import (
    DIAGNOSTIC_CLINICAL_STAGES, RagFlowRetriever, RetrievalFilter, RetrievalResult, RetrievedChunk, select_documents,
)

if TYPE_CHECKING:
    from schemas.metacognition import TeamState


class Ratification(BaseModel):
    """保留已核对的取舍，或提出必须返回团队的关键改变。"""

    model_config = ConfigDict(extra="forbid")
    reopen: NonBlank | None = Field(description="影响决定的新依据或变更及其理由。维持当前判断时填 null。")
    recommended_workups: list[RecommendedWorkup] = Field(default_factory=list)
    treatment_guidance: TreatmentGuidance | None = None


class WorkupRatification(Ratification):
    """前两阶段仅落实检查、复评或退回重新综合。"""

    treatment_guidance: None = None


class FinalResult(BaseModel):
    decision: GatingDecision | None = None
    reopen: NonBlank | None = None
    retrieval_trace: list[RetrievalResult] = Field(default_factory=list)

    @model_validator(mode="after")
    def _exclusive(self) -> FinalResult:
        if bool(self.decision) == bool(self.reopen):
            raise ValueError("终判与退回综合必须二选一")
        return self


def _applicable(
    traces: Sequence[RetrievalResult], age: str | None, shared: set[str] | None = None,
) -> list[RetrievalResult]:
    """复核适用人群。此前其他会话的检索只开放已共享的引用。"""
    population = infer_population_group(age)
    if not population:
        return []
    policy = RetrievalFilter(population_group=population, allow_treatment_stages=True)
    result = []
    for trace in traces:
        chunks = [
            chunk for chunk in trace.chunks
            if chunk.content.strip() and (shared is None or chunk.chunk_id in shared)
            and select_documents([chunk.meta], policy)
        ]
        if chunks:
            result.append(trace.model_copy(update={"chunks": chunks}))
    return result


def _shared_citations(state: SharedMDDState | MDDTrace, reviewed: TeamState | None) -> set[str]:
    assert state.merged_evidence is not None
    objects = [
        *state.latest_opinions.values(), state.merged_evidence.established_phenotype,
        state.merged_evidence.working_diagnosis, *(reviewed.ordered_diagnoses if reviewed else ()),
    ]
    refs = {c.chunk_id for obj in objects if obj for c in obj.cited_guidelines}
    refs.update(cid for op in state.latest_opinions.values() for finding in op.objective_findings
                for cid in finding.cited_chunk_ids)
    refs.update(cid for rnd in state.arbitration_rounds for reply in rnd.responses for cid in reply.cited_chunk_ids)
    if reviewed and reviewed.admission:
        refs.update(reviewed.admission.guideline_ids)
    return refs


def _check_items(names: Sequence[str], workups: Sequence[RecommendedWorkup]) -> None:
    if sorted(names) != sorted(w.item for w in workups):
        raise ModelRetry("请逐条沿用 action_items 原名。若确需增删，请以 reopen 说明受影响的决定和依据。")


def _check_plan(decision: GatingDecision, chunks: dict[str, RetrievedChunk]) -> None:
    """分开核对诊断、处置和给药依据。疾病及剂量与原文的语义适用性由主持人判断。"""
    for c in decision.conclusions:
        for citation in c.cited_guidelines:
            chunk = chunks.get(citation.chunk_id)
            if not chunk or not DIAGNOSTIC_CLINICAL_STAGES.intersection(chunk.meta.clinical_stages):
                raise ValueError("诊断引用缺少适用于当前人群及诊断阶段的原文")
    for w in decision.recommended_workups:
        check_clinical_text(" ".join([w.item, w.feasibility_note, w.purpose, w.expected_impact]))
    if tx := decision.treatment_guidance:
        check_clinical_text(" ".join([
            tx.core_strategy, tx.pre_treatment_safety, tx.withholding_reason or "",
            tx.supportive_and_comorbidity_care, tx.monitoring_and_followup,
        ]))
        for med in tx.medications:
            if med.chunk_id not in chunks or "治疗与干预" not in chunks[med.chunk_id].meta.clinical_stages:
                raise ValueError("用药缺少适用的治疗指南原文")


def run_meta_final(
    state: SharedMDDState,
    *,
    reviewed: TeamState | None,
    outstanding: Sequence[str] = (),
    prior_retrieval_traces: Sequence[RetrievalResult] = (),
    model: Model | None = None,
    config: LLMConfig | LLMParams | None = None,
    retriever: GuidelineRetriever | None = None,
    max_steps: int | None = None,
    on_progress: ProgressCallback | None = None,
) -> FinalResult:
    """终判只读临床投影。退回时不生成临床成稿，也不会隐式改派。"""
    if state.ablation_mode not in GROUPS or GROUPS[state.ablation_mode].usual != (reviewed is None):
        raise ValueError("终判缺少对应路径的团队判断")
    if state.merged_evidence is None:
        raise ValueError("终判缺少已核对的综合判断")
    payload = _serialize_gating_payload(state, ordered=reviewed.ordered_diagnoses if reviewed else ())
    payload.pop("case_id", None)
    age = state.base_anchors.age
    prior = _applicable(prior_retrieval_traces, age, _shared_citations(state, reviewed))
    chunks = collect_valid_chunks_by_id(prior)
    if chunks:
        payload["guideline_passages"] = {
            cid: {"document": c.document_name, "population": c.meta.population,
                  "stages": c.meta.clinical_stages, "content": c.content}
            for cid, c in chunks.items()
        }

    board = collect_board_fact_ids(state)
    if reviewed is not None:
        board.intersection_update(reviewed.facts)
        if any(not set(refs) <= board for refs in reviewed.opposing_fact_ids.values()):
            raise ValueError("反证引用了未共享或待回报的依据")
    capabilities = [
        fact_choices(board), specialty_choices(state),
        reference_choices("chunk_id", choices=lambda deps: set(chunks) | deps.seen_chunk_ids),
    ]
    files = ["meta_final.md", "rag_tool.md"]
    output = GatingDraft
    if reviewed is not None:
        payload["clinical_limits"] = list(outstanding)
        payload["unresolved"] = [dict(question=i.question, affects=i.affects, reason=i.reason, revisit=i.revisit)
                                 for i in reviewed.issues if i.status in ("open", "external")]
        payload["reviewed"] = reviewed.model_dump(include={
            "version", "reviewed_stage", "ordered_diagnoses", "opposing_fact_ids", "comparisons", "admission",
            "plan_if_stop", "action_items", "limits",
        })
        capabilities.append(reference_choices("item", choices=reviewed.action_items))
        files.append("meta_ratify.md")
        output = Ratification if reviewed.reviewed_stage == 3 else WorkupRatification
    else:
        files.append("comparison.md")
    prompt = _load_chair_prompt(*files)
    if reviewed is None:
        prompt += "\n" + ADMISSION_PROMPT

    with managed_specialist_model("chair", model, config) as (resolved, params):
        agent = Agent(
            model=resolved, deps_type=SpecialistRagDeps,
            output_type=output, system_prompt=prompt,
            capabilities=capabilities, retries=params.max_retries,
        )
        _register_chair_rag_tool(agent, allow_treatment=True)

        @agent.output_validator
        def validate(ctx: RunContext[SpecialistRagDeps], result: Ratification | GatingDraft) -> FinalResult:
            if isinstance(result, Ratification):
                assert reviewed is not None
                if result.reopen:
                    return FinalResult(reopen=result.reopen)
                _check_items(reviewed.action_items, result.recommended_workups)
                draft = GatingDraft(
                    final_stage=reviewed.reviewed_stage, stage_rationale=reviewed.plan_if_stop,
                    conclusions=reviewed.ordered_diagnoses, recommended_workups=result.recommended_workups,
                    admission=reviewed.admission, comparisons=reviewed.comparisons,
                    opposing_fact_ids=reviewed.opposing_fact_ids,
                    treatment_guidance=result.treatment_guidance,
                )
            else:
                draft = result
            for workup in draft.recommended_workups:
                validate_patient_description(state.base_anchors.sex, workup.feasibility_note, workup.item)
            traces = [*prior, *_applicable(ctx.deps.retrieval_trace, age)]
            decision = _clinical_gate(state, draft, board, traces)
            try:
                _check_plan(decision, collect_valid_chunks_by_id(traces))
                if reviewed is None:
                    for c in decision.conclusions:
                        check_clinical_text(c.diagnosis)
                    check_clinical_text(next((c.rationale for c in decision.conclusions if c.priority == "primary"), ""))
            except ValueError as exc:
                raise ModelRetry(str(exc)) from exc
            return FinalResult(decision=decision)

        cm = nullcontext(retriever) if retriever is not None else RagFlowRetriever()
        with cm as active:
            deps = SpecialistRagDeps(retriever=active, population_group=infer_population_group(age))
            run = run_agent_sync(
                agent, json.dumps(payload, ensure_ascii=False, separators=(",", ":")), deps=deps,
                model_settings=params.model_settings(),
                usage_limits=UsageLimits(request_limit=resolve_effective_max_steps("chair", params, max_steps)),
                on_progress=on_progress, label="chair:meta_final", validated_type=FinalResult,
            )
    return run.output.model_copy(update={"retrieval_trace": list(deps.retrieval_trace)})


def render_clinical(
    decision: MDDDecision, latest_opinions: dict[Specialty, SpecialistOpinion],
) -> str:
    """从定稿和末次署名拼出纪要，避免第二次诊断或将待排方向写成确诊。"""
    latest_opinions = clinical_opinions(decision, latest_opinions)
    summary = []
    for diagnosis in decision.conclusions:
        if diagnosis.priority == "phenotype":
            summary.append(diagnosis.diagnosis)
    if pattern := decision.working_pattern:
        if pattern == "混合型" and decision.pattern_components:
            pattern += "（" + "、".join(decision.pattern_components) + "）"
        summary.append(f"影像呈{pattern}")
    primary = [c for c in decision.conclusions if c.priority == "primary"]
    other = [c.diagnosis for c in decision.conclusions if c.priority == "secondary"]
    if primary:
        label = "工作诊断为" if decision.final_stage == 3 else "初步考虑"
        summary.append(label + "、".join(c.diagnosis for c in primary))
        evidence = primary[0].rationale
        if evidence not in {op.clinical_summary for op in latest_opinions.values()}:
            summary.append(evidence)
        if other:
            summary.append("其他考虑" + "、".join(other))
    elif decision.final_stage == 2:
        summary.append("初步鉴别方向为" + "、".join(other) + "，尚无首选病因")
    else:
        summary.append("病因尚未明确")
        if other:
            summary.append("待鉴别" + "、".join(other))
    impacts: dict[str, list[str]] = {}
    for conflict in decision.unresolved_conflicts:
        if not (conflict.is_core or conflict.current_impact):
            continue
        topic, impact = conflict.topic.rstrip("？。"), conflict.current_impact
        impacts.setdefault(impact, []).append(topic)
    for impact, topics in impacts.items():
        summary.append("、".join(topics) + "仍有分歧")
        if impact:
            summary.append(impact)
    assessment = "。".join(s.rstrip("。") for s in summary) + "。"
    cited = clinical_sources(decision, latest_opinions)
    assessment = readable_sources(assessment, cited)
    decision = clinical_projection(decision, cited)
    latest_opinions = {
        role: op.model_copy(update={"clinical_summary": readable_sources(op.clinical_summary, cited)})
        for role, op in latest_opinions.items()
    }
    text = assemble_minutes(decision, latest_opinions, assessment)
    before, _, treatment = text.partition("## 治疗与随访")
    check_clinical_text(before)
    check_clinical_text(treatment, medication=True)
    return text


def verify_delivery(trace: MDDTrace) -> None:
    """生成及重新读取时都核对决策、实际依据与可独立交付的正文。"""
    decision, merged = trace.decision, trace.merged_evidence
    selected = merged.selected_pattern(trace.initial_opinions.get("radiology"))
    if decision.narrative_report_md != render_clinical(decision, trace.latest_opinions):
        raise ValueError("临床正文与结构化定稿或专科署名不一致")
    if (
        decision.resolved_conflicts != [c for c in trace.conflicts if c.resolved]
        or decision.unresolved_conflicts != [c for c in trace.conflicts if not c.resolved]
        or trace.conflicts != merged.updated_conflicts
        or decision.resolved_false_gaps != merged.resolved_false_gaps
        or decision.true_gaps != merged.true_gaps or decision.pending_gaps != merged.pending_gaps
        or decision.pattern_fact_ids != merged.pattern_fact_ids
        or decision.pattern_choice != merged.pattern_choice or decision.pattern_reason != merged.pattern_reason
        or decision.working_pattern != (selected.pattern if selected else None)
        or decision.pattern_components != (selected.components if selected else [])
        or [c for c in decision.conclusions if c.priority == "phenotype"] != (
            [merged.established_phenotype] if merged.established_phenotype else []
        )
    ):
        raise ValueError("定稿与合并记录中的病变、影像、分歧或资料缺口不一致")

    last = None
    if not GROUPS[trace.ablation_mode].usual:
        if not trace.metacognition.states:
            raise ValueError("缺少受审团队判断")
        last = trace.metacognition.states[-1]
        if (
            last.admission != decision.admission or last.comparisons != decision.comparisons
            or last.opposing_fact_ids != decision.opposing_fact_ids
            or last.reviewed_stage != decision.final_stage or last.plan_if_stop != decision.stage_rationale
            or [c for c in decision.conclusions if c.priority != "phenotype"] != last.ordered_diagnoses
        ):
            raise ValueError("终判改变了受审判断")
        pending = {g.item for g in merged.pending_gaps}
        expected = [workup_name(name, is_pending=name in pending) for name in last.action_items]
        if sorted(expected) != sorted(w.item for w in decision.recommended_workups):
            raise ValueError("终判改变了受审安排")

    views = trace.case_views
    if any(op.case_id != trace.case_id or op.specialty != role for opinions in (
        trace.initial_opinions, trace.latest_opinions
    ) for role, op in opinions.items()):
        raise ValueError("署名与病例或参会专科不符")
    clinical = reported_clinical_ids(views)
    valid = clinical | {obs.obs_id for obs in trace.raw_ct_observations if is_usable_observation(obs)}
    shared = active_fact_ids(trace.latest_opinions, trace.arbitration_rounds, trace.ct_quant)
    if views.pathology_view:
        valid.update(f.fact_id for f in views.pathology_view.pathology_facts)
    if trace.ct_quant:
        valid.add(trace.ct_quant.obs_id)
    valid.intersection_update(shared)
    if last is not None:
        valid.intersection_update(last.facts)
    active = set(trace.latest_opinions)
    cites = list(decision.stage_cited_guidelines)
    for c in decision.conclusions:
        if not set(c.supporting_fact_ids) <= valid or not set(c.supporting_specialties) <= active:
            raise ValueError("定稿诊断缺少真实患者依据或参会专科")
        cites.extend(c.cited_guidelines)
    cites.extend(g for w in decision.recommended_workups for g in w.cited_guidelines)
    records = trace.retrieval_traces_by_role
    age = views.radiology_view.base_anchors.age
    start = trace.metacognition.final_retrieval_start
    if start is None:
        raise ValueError("终判缺少检索起点")
    prior = [r for role, rows in records.items() for r in (rows[:start] if role == "chair" else rows)]
    permitted = _applicable(prior, age, _shared_citations(trace, last))
    permitted.extend(_applicable(records.get("chair", ())[start:], age))
    chunks = collect_valid_chunks_by_id(permitted)
    merged.selected_pattern(trace.initial_opinions.get("radiology"), valid)
    polarities = {f.fact_id: f.polarity for f in (
        *views.pulmonology_view.clinical_facts, *views.rheumatology_view.clinical_facts,
        *(views.pathology_view.pathology_facts if views.pathology_view else []),
    )}
    check_evidence(decision, facts=valid, pending={k for k, v in polarities.items() if v == "pending"},
                   opinions=trace.latest_opinions, polarities=polarities, guidelines=chunks,
                   conflicts=trace.conflicts, gaps=merged.true_gaps)
    _check_plan(decision, chunks)
    if tx := decision.treatment_guidance:
        cites.extend(tx.cited_guidelines)
        for med in tx.medications:
            if not set(med.supporting_fact_ids) <= valid or (
                med.scope == "individualized" and (
                    merged.safety_holds or (decision.admission and decision.admission.treatment_holds)
                    or not clinical.intersection(med.supporting_fact_ids)
                )
            ):
                raise ValueError("用药依据或个体化启动条件不成立")
    if any(c.chunk_id not in chunks or c.document_name != chunks[c.chunk_id].document_name for c in cites):
        raise ValueError("终判引用与实际适用的指南原文不符")
    cited_ids = {c.chunk_id for c in cites} | {c.chunk_id for op in trace.latest_opinions.values()
                                              for c in op.cited_guidelines}
    if decision.admission:
        cited_ids.update(decision.admission.guideline_ids)
    if set(decision.cited_guideline_ids) != cited_ids or not cited_ids <= set(chunks):
        raise ValueError("已采信指南清单与实际引用或检索不一致")
