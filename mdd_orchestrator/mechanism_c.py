"""按主诊断的证据充分性选择必要补查与决策深度。"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
import json
from pathlib import Path

from pydantic import BaseModel, Field
from pydantic_ai import Agent, ModelRetry, UsageLimits
from pydantic_ai.models import Model

from agents.specialist_runtime import (
    GuidelineRetriever,
    managed_specialist_model,
    validate_fact_ids,
)
from configs.llm_config import LLMConfig, LLMParams
from llm.client import ProgressCallback, run_agent_sync
from mdd_orchestrator.boundary_probe import (
    PRIMARY_AXES,
    build_anchor_free_evidence_snapshot,
    observation_index,
    run_boundary_probe,
    run_boundary_probes_batch,
    states_differ,
)
from mdd_orchestrator.chair import GatingConstraints, synthesize_gating_decision
from schemas.mdd_state import (
    DecisionStage,
    DiagnosticAxisState,
    DiagnosticConclusion,
    HypothesisReview,
    GapFlipProbeRecord,
    GatingAuditResult,
    GatingDecision,
    PartitionedGapItem,
    RecommendedWorkup,
    SharedMDDState,
)
from tools.ragflow.retrieve import RetrievalResult

_PROMPT_PATH = Path(__file__).parent / "prompts/mechanism_c_partition.md"
_MAX_DIAGNOSTIC_GAPS = 6


class GapPartitionDraft(BaseModel):
    review: HypothesisReview | None = Field(
        description="审查后有正向实证的主要方向，沿用候选原名。无可靠方向时留空。"
    )
    items: list[PartitionedGapItem]


class MechanismCGatingRunResult(BaseModel):
    """机制 C 门控裁决产出、检索留痕与完整审计记录。"""

    decision: GatingDecision
    retrieval_trace: list[RetrievalResult] = Field(default_factory=list)
    audit: GatingAuditResult


def determine_locked_stage(
    *,
    anchor_stable: bool,
    has_moderate_or_strong_candidate: bool,
    has_unresolved_core_conflict: bool,
    minimal_flipping_set: Sequence[str],
) -> tuple[DecisionStage, str]:
    if not has_moderate_or_strong_candidate:
        return 1, "缺乏有充分支持的初步病因方向。"
    if has_unresolved_core_conflict:
        return 2, "影响主诊断的分歧尚未解决。"
    if not anchor_stable:
        return 2, "已有初步方向，现有依据尚不能充分区分主要病因。"
    if minimal_flipping_set:
        return 2, "仍有检查结果可能改变主诊断或削弱其依据。"
    return 3, "主诊断有充分支持，现有关键缺口未动摇该判断。"


def _review_evidence(
    state: SharedMDDState,
    baseline: DiagnosticAxisState,
    index,
    *,
    model,
    config,
    on_progress,
) -> GapPartitionDraft:
    merged = state.merged_evidence
    assert merged is not None
    raw = [*merged.true_gaps, *merged.pending_gaps]
    hypotheses = []
    if baseline.support_ids:
        hypotheses.append(baseline.primary_etiology)
    if baseline.alternative_ids:
        hypotheses.append(baseline.leading_alternative)
    if merged.working_diagnosis:
        hypotheses.append(merged.working_diagnosis.diagnosis)
    payload = {
        "observations": [item.model_dump() for item in index.values()],
        "independent_assessment": baseline.model_dump(exclude_defaults=True),
        "eligible_hypotheses": list(dict.fromkeys(h for h in hypotheses if h)),
        "current_evidence": merged.working_diagnosis.model_dump()
        if merged.working_diagnosis
        else merged.etiology_limitation,
        "unresolved": [c.summary for c in state.conflicts if not c.resolved],
        "working_diagnosis": merged.working_diagnosis.diagnosis
        if merged.working_diagnosis
        else None,
        "established_phenotype": merged.established_phenotype.diagnosis
        if merged.established_phenotype
        else None,
        "working_pattern": merged.working_pattern,
        "confirmed_key_findings": merged.confirmed_key_findings,
        "raw_gaps": [g.model_dump() for g in raw],
        "max_diagnostic_gaps": _MAX_DIAGNOSTIC_GAPS,
    }
    with managed_specialist_model("chair", model, config) as (resolved, params):
        agent = Agent(
            model=resolved,
            output_type=GapPartitionDraft,
            system_prompt=_PROMPT_PATH.read_text(),
            retries=params.max_retries,
        )

        @agent.output_validator
        def _bind(draft: GapPartitionDraft) -> GapPartitionDraft:
            r = draft.review
            if r:
                if r.diagnosis not in hypotheses:
                    raise ModelRetry("请沿用有依据的候选病因原名，均不能成立时留空。")
                validate_fact_ids(
                    [*r.supporting_ids, *r.opposing_ids, *r.competing_ids],
                    set(index),
                    context_label="实际观察",
                )
                validate_fact_ids(
                    r.discriminating_ids,
                    set(r.supporting_ids),
                    context_label="已核实的正向依据",
                )
            actual = Counter(src for i in draft.items for src in i.source_items)
            if actual != Counter(g.item for g in raw) or any(
                not g.source_items for g in draft.items
            ):
                raise ModelRetry("各组须完整且互斥引用原始项目名称，保留原文。")
            if (
                sum(i.bucket == "diagnostic" for i in draft.items)
                > _MAX_DIAGNOSTIC_GAPS
            ):
                raise ModelRetry("请按诊断目的归并缺口并遵守输入规定的候选上限。")
            pending = {g.item for g in merged.pending_gaps}
            for n, item in enumerate(draft.items, 1):
                item.gap_id = f"G{n}"
                statuses = {name in pending for name in item.source_items}
                if len(statuses) != 1:
                    raise ModelRetry("待回报项目与尚需安排的检查分开列出。")
                item.is_pending = statuses.pop()
                if item.bucket == "diagnostic":
                    if not item.worst_case_hypothesis:
                        raise ModelRetry("诊断缺口需要单一客观观察名称及其可能结果。")
                else:
                    item.finding = item.result = None
            return draft

        return run_agent_sync(
            agent,
            json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
            model_settings=params.model_settings(),
            usage_limits=UsageLimits(request_limit=max(2, params.max_retries + 2)),
            on_progress=on_progress,
            label="chair:mechanism_c:review",
        ).output


def _workup(gap: PartitionedGapItem) -> RecommendedWorkup:
    safety = gap.bucket == "treatment_safety"
    return RecommendedWorkup(
        item=("追踪已送检结果：" if gap.is_pending else "") + gap.item,
        category="safety_baseline" if safety else "diagnostic",
        priority="essential",
        purpose=gap.rationale,
        expected_impact="决定处置时机" if safety else "复评主要诊断",
        feasibility_note=gap.feasibility,
    )


def run_mechanism_c_gating(
    state: SharedMDDState,
    *,
    age: str | None = None,
    prior_retrieval_traces: Sequence[RetrievalResult] = (),
    model: Model | None = None,
    config: LLMConfig | LLMParams | None = None,
    independent_assessment: DiagnosticAxisState | None = None,
    reused_baseline: bool = False,
    independent_model: Model | None = None,
    independent_config: LLMConfig | LLMParams | None = None,
    retriever: GuidelineRetriever | None = None,
    max_steps: int | None = None,
    on_progress: ProgressCallback | None = None,
) -> MechanismCGatingRunResult:
    merged = state.merged_evidence
    if merged is None:
        raise ValueError("执行机制 C 门控前必须先完成全局证据合并")
    kwargs = dict(model=model, config=config, on_progress=on_progress)
    probe_args = dict(
        model=independent_model, config=independent_config, on_progress=on_progress
    )
    index = observation_index(state)
    snapshot = build_anchor_free_evidence_snapshot(state, index)
    baseline = independent_assessment or run_boundary_probe(snapshot, **probe_args)
    draft = _review_evidence(state, baseline, index, **kwargs)
    review = draft.review
    anchor = None
    if review:
        observations = [index[k] for k in review.supporting_ids]
        original = merged.working_diagnosis
        anchor = DiagnosticConclusion(
            diagnosis=review.diagnosis,
            priority="primary",
            support_strength=review.support_strength,
            rationale=review.rationale,
            limiting_points=review.limiting_points,
            supporting_fact_ids=list(
                dict.fromkeys(
                    fid for e in observations for fid in e.supporting_fact_ids
                )
            ),
            supporting_specialties=list(
                dict.fromkeys(spec for e in observations for spec in e.sources)
            ),
            cited_guidelines=original.cited_guidelines
            if original and original.diagnosis == review.diagnosis
            else [],
        )
    partition = draft.items
    diagnostic = [g for g in partition if g.bucket == "diagnostic"]
    safety = [g for g in partition if g.bucket == "treatment_safety"]
    conflicts = {
        c.conflict_id: c for c in [*state.conflicts, *merged.updated_conflicts]
    }
    unresolved = [c for c in conflicts.values() if c.is_core and not c.resolved]
    viable = anchor is not None
    sufficient = bool(
        review
        and review.discriminating_ids
        and not review.competing_ids
        and not review.opposing_ids
    )

    # 压力测试针对已审查的实际判断。盲评的原结论单独保留在科研记录中。
    tested = baseline.model_copy(
        update={
            "primary_etiology": anchor.diagnosis if anchor else "",
            "anchor_stable": sufficient,
        }
    )

    def inject(group):
        # 仅代入检查能直接返回的观察，隔离主持人假设、诊断倾向和缺口解释。
        return {
            **snapshot,
            "additional_observations": [
                {"finding": g.finding, "result": g.result} for g in group
            ],
        }

    def compare(
        group: list[PartitionedGapItem], result: DiagnosticAxisState
    ) -> GapFlipProbeRecord:
        axes = states_differ(
            tested,
            result,
            check_pattern=state.has_hrct,
            semantic_check=True,
            **probe_args,
        )
        return GapFlipProbeRecord(
            gap_id="+".join(g.gap_id for g in group),
            item="、".join(g.item for g in group),
            worst_case_hypothesis="；".join(g.worst_case_hypothesis for g in group),
            flipped=bool(PRIMARY_AXES.intersection(axes)),
            baseline_etiology=tested.primary_etiology,
            perturbed_etiology=result.primary_etiology,
            baseline_pattern=baseline.imaging_pattern or "",
            perturbed_pattern=result.imaging_pattern or "",
            anchor_stable=result.anchor_stable,
            flipped_axes=axes,
            rationale=result.rationale,
        )

    singles = []
    joint = []
    decisive = []
    if viable and diagnostic:
        results = run_boundary_probes_batch(
            [
                (inject([g]), f"independent:mechanism_c:probe_{g.gap_id}")
                for g in diagnostic
            ],
            **probe_args,
        )
        singles = [compare([g], r) for g, r in zip(diagnostic, results, strict=True)]
        decisive = [g for g, p in zip(diagnostic, singles, strict=True) if p.flipped]

        def changes(group):
            result = run_boundary_probe(
                inject(group), label="independent:mechanism_c:probe_joint", **probe_args
            )
            joint.append(compare(group, result))
            return joint[-1].flipped

        if not decisive and len(diagnostic) > 1 and changes(diagnostic):
            decisive = diagnostic.copy()
            for gap in diagnostic:
                if len(decisive) <= 2:
                    break  # 单项已测过。
                trial = [g for g in decisive if g != gap]
                if changes(trial):
                    decisive = trial

    essential = [g.item for g in decisive]
    conflict = bool(unresolved)
    stage, reason = determine_locked_stage(
        anchor_stable=sufficient,
        has_moderate_or_strong_candidate=viable,
        has_unresolved_core_conflict=conflict,
        minimal_flipping_set=essential,
    )
    workups = [_workup(g) for g in safety if g.urgent]
    workups.extend(_workup(g) for g in decisive)
    basic_options = {g.gap_id: _workup(g) for g in diagnostic} if stage == 1 else {}
    needs_review = (stage == 1 and not basic_options and not workups) or (
        stage == 2 and not decisive
    )
    if needs_review:
        topic = "、".join(c.topic for c in unresolved)
        if not topic:
            topic = (
                "、".join(anchor.limiting_points) or anchor.diagnosis
                if anchor
                else "肺部病变的依据与可行的检查条件"
            )
        workups.append(
            RecommendedWorkup(
                item="多学科复核",
                priority="essential" if stage == 1 else "targeted",
                category="auxiliary_followup",
                purpose=f"请相关专科结合现有资料复核{topic}。",
                expected_impact="明确下一步病因判断所需的依据。",
                feasibility_note="结合现有记录与患者耐受性确定下一步安排。",
            )
        )
    handoff = [("追踪已送检结果：" if g.is_pending else "") + g.item for g in safety]
    audit = GatingAuditResult(
        observations=list(index.values()),
        baseline_state=baseline,
        review=review,
        reused_baseline=reused_baseline,
        partitioned_gaps=partition,
        diagnostic_probes=singles,
        joint_probes=joint,
        joint_worst_case_checked=bool(joint),
        joint_worst_case_flipped=bool(joint and joint[0].flipped),
        minimal_flipping_set=essential,
        safety_handoff_gaps=handoff,
        has_unresolved_core_conflict=conflict,
        locked_stage=stage,
        locking_rationale=reason,
        probes_used=int(not reused_baseline) + len(singles) + len(joint),
    )
    constraints = GatingConstraints(
        locked_stage=stage,
        minimal_flipping_set=essential,
        workups=workups,
        basic_options=basic_options,
        safety_handoff_gaps=handoff,
        locking_rationale=reason,
    )
    reviewed = merged.model_copy(
        update={
            "working_diagnosis": anchor,
            "etiology_limitation": "" if anchor else merged.etiology_limitation,
        }
    )
    result = synthesize_gating_decision(
        state.model_copy(update={"merged_evidence": reviewed}),
        age=age,
        prior_retrieval_traces=prior_retrieval_traces,
        gating_constraints=constraints,
        retriever=retriever,
        max_steps=max_steps,
        **kwargs,
    )
    return MechanismCGatingRunResult(
        decision=result.decision, retrieval_trace=result.retrieval_trace, audit=audit
    )
