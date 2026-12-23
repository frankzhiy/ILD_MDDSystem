"""团队证伪：按来源移除观察，优先复核有影响、有疑点且可核实的事实。"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
import json
from pathlib import Path

from pydantic import BaseModel, Field
from pydantic_ai import Agent, ModelRetry, UsageLimits
from pydantic_ai.models import Model

from agents.specialist_runtime import managed_specialist_model, reference_choices, validate_fact_ids
from configs.llm_config import LLMConfig, LLMParams
from llm.client import ProgressCallback, run_agent_sync
from mdd_orchestrator.boundary_probe import (
    BASELINE_LABEL,
    PRIMARY_AXES,
    build_anchor_free_evidence_snapshot,
    observation_index,
    run_boundary_probes_batch,
    normalize_etiology_label,
    compare_states,
    without_observations,
)
from mdd_orchestrator.chair import (
    DEBIAS_QUERY_RE,
    _raise_collected_retries,
    collect_board_fact_ids,
    normalize_non_radiology_query,
    radiology_query_error,
    recheck_choices,
    recheck_materials,
    specialty_choices,
    validate_active_specialties,
)
from schemas.mdd_state import (
    ConflictRecord,
    ContrastivePivotRecord,
    DiagnosticAxisState,
    EvidenceReview,
    FalsificationResult,
    ObservedEvidenceItem,
    QueryResponse,
    SharedMDDState,
    SupportedAlternative,
    TargetedQuery,
)
from schemas.radiology_reading import HRCTReadingRecord
from schemas.specialist_opinion import SpecialistOpinion, Specialty

_PROMPT_PATH = Path(__file__).parent / "prompts/mechanism_b_plan.md"


class CandidatePivotDraft(BaseModel):
    evidence_id: str = Field(description="只选一条既有观察编号。")
    same_observation_ids: list[str] = Field(
        default_factory=list, description="同一观察的其它转述编号，独立证据不得列入。"
    )
    claim: str = Field(description="提取被临床结论采用的具体说法，保留影响判断的性质、部位、时间和确定程度。")


class ReliabilityReview(BaseModel):
    assessments: list[EvidenceReview] = Field(
        description="对各项关键观察及其推断分别给出核实结论。"
    )


class MechanismBPlanDraft(BaseModel):
    candidates: list[CandidatePivotDraft] = Field(
        description="按临床重要性排序，不必用满名额。"
    )


class MechanismBPlan(BaseModel):
    baseline_state: DiagnosticAxisState | None
    skip_reason: str | None = None
    baseline_corrections: dict[str, str] = Field(default_factory=dict)
    observations: list[ObservedEvidenceItem] = Field(default_factory=list)
    alternatives: dict[str, SupportedAlternative] = Field(default_factory=dict)
    pivots: list[ContrastivePivotRecord] = Field(default_factory=list)
    dispatched_queries: list[TargetedQuery] = Field(default_factory=list)
    probes_used: int = 0


def _validate_candidate_query(
    query: TargetedQuery,
    *,
    state: SharedMDDState,
    active_set: set[str],
    clinical_ids: set[str],
) -> TargetedQuery:
    errors: list[str] = []
    if query.additional_questions or query.reassess_by:
        errors.append("一项观察只核查一个具体目标，专科意见由核实后的修订环节处理。")
    if query.target_specialty not in active_set:
        errors.append(
            f"机制 B 核查目标专科 {query.target_specialty!r} 未参会（参会：{sorted(active_set)}）。"
        )
    if error := radiology_query_error(state, query):
        errors.append(error)
    try:
        validate_active_specialties(
            query.source_specialties,
            active_set,
            field_label=f"机制 B 核查 {query.query_id} 的 source_specialties ",
        )
    except ModelRetry as exc:
        errors.append(exc.message)
    if query.target_specialty == "radiology":
        try:
            validate_fact_ids(
                query.context_fact_ids,
                clinical_ids,
                context_label="已引用的临床及病理事实",
            )
        except ModelRetry as exc:
            errors.append(exc.message)
        for text in (query.question, query.clinical_hypothesis or ""):
            if DEBIAS_QUERY_RE.search(text):
                errors.append(
                    "机制 B 影像核查问题须保持中立，去除他科判断、置信度或要求改判的措辞。"
                )
                break
        if query.clinical_hypothesis and not query.context_fact_ids:
            errors.append("请为影像复核的鉴别假设提供直接相关的临床事实编号。")
        _raise_collected_retries(errors)
        return query.model_copy(
            update={"intent": "verify_conflict", "objective_context": ""}
        )
    _raise_collected_retries(errors)
    return normalize_non_radiology_query(query).model_copy(
        update={"intent": "verify_conflict"}
    )


def _independent_basis(
    pivot: ContrastivePivotRecord,
    evidence_ids: list[str],
    index: dict[str, ObservedEvidenceItem],
) -> bool:
    removed = {
        fid for eid in pivot.removed_ids for fid in index[eid].supporting_fact_ids
    }
    return any(
        removed.isdisjoint(index[eid].supporting_fact_ids) for eid in evidence_ids
    )


def _review_claims(
    payload: dict,
    *,
    state: SharedMDDState,
    pivots: list[ContrastivePivotRecord],
    index: dict[str, ObservedEvidenceItem],
    clinical_ids: set[str],
    model,
    config,
    on_progress,
) -> dict[str, EvidenceReview]:
    """集中核实原始观察与临床解释，不向复核者透露扰动后的诊断。"""
    with managed_specialist_model("independent", model, config) as (resolved, params):
        agent = Agent(
            model=resolved,
            output_type=ReliabilityReview,
            capabilities=[
                reference_choices("evidence_id", choices=[p.evidence.evidence_id for p in pivots]),
                reference_choices("basis_ids", "evidence_ids", choices=index),
                reference_choices("context_fact_ids", choices=clinical_ids),
                reference_choices("affected_summaries", choices=state.active_specialties),
                recheck_choices(state),
                specialty_choices(state),
            ],
            system_prompt=_PROMPT_PATH.with_name("mechanism_b_review.md").read_text(),
            retries=params.max_retries,
        )

        @agent.output_validator
        def _bind_reviews(review: ReliabilityReview) -> ReliabilityReview:
            selected = {p.evidence.evidence_id for p in pivots}
            if {a.evidence_id for a in review.assessments} != selected or len(
                review.assessments
            ) != len(selected):
                raise ModelRetry("请逐项覆盖所给关键观察，每项只核实一次。")
            for a in review.assessments:
                refs = a.basis_ids + (
                    a.alternative.evidence_ids if a.alternative else []
                )
                validate_fact_ids(refs, set(index), context_label="客观观察")
                if set(a.affected_answer_ids) - {r["query_id"] for r in payload["previous_answers"]}:
                    raise ModelRetry("仅可纠正当前已提供的答复。")
                if {(d.specialty, d.diagnosis) for d in a.affected_diagnoses} - {
                    (spec, d.diagnosis) for spec, op in state.latest_opinions.items() for d in op.differential_diagnoses
                }:
                    raise ModelRetry("受影响的候选必须使用专科给出的原诊断名称。")
                if a.query:
                    a.query = _validate_candidate_query(
                        a.query,
                        state=state,
                        active_set=set(state.active_specialties),
                        clinical_ids=clinical_ids,
                    )
            return review

        review = run_agent_sync(
            agent,
            json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
            model_settings=params.model_settings(),
            usage_limits=UsageLimits(request_limit=max(2, params.max_retries + 2)),
            on_progress=on_progress,
            label="independent:mechanism_b:review",
        ).output
    return {a.evidence_id: a for a in review.assessments}


def plan_mechanism_b_falsification(
    state: SharedMDDState,
    *,
    reading: HRCTReadingRecord | None,
    model: Model | None = None,
    config: LLMConfig | LLMParams | None = None,
    independent_model: Model | None = None,
    independent_config: LLMConfig | LLMParams | None = None,
    max_pivots: int = 5,
    max_queries: int = 2,
    on_progress: ProgressCallback | None = None,
) -> MechanismBPlan:
    if max_pivots < 0 or max_queries < 0:
        raise ValueError("机制 B 的观察和核查上限不能为负数")
    index = observation_index(state)
    if not index:
        return MechanismBPlan(baseline_state=None, skip_reason="无可供审查的已引用观察")
    if not max_pivots:
        return MechanismBPlan(baseline_state=None, observations=list(index.values()), skip_reason="观察上限为零")
    clinical_ids = collect_board_fact_ids(state) & state.source_facts.keys()
    payload = {
        "base_anchors": state.base_anchors.model_dump(exclude_none=True),
        "observations": [item.model_dump(exclude={"supporting_fact_ids"}) for item in index.values()],
        "opinions": {
            spec: {
                "clinical_summary": op.clinical_summary,
                "differential_diagnoses": [
                    d.model_dump(include={"diagnosis", "support_strength", "rationale", "against_or_limiting_points"})
                    for d in op.differential_diagnoses
                ],
            }
            for spec, op in state.latest_opinions.items()
        },
        "active_specialties": state.active_specialties,
        "max_pivots": max_pivots,
        "has_hrct": state.has_hrct,
        "recheck_materials": recheck_materials(state),
        "board_clinical_fact_ids": sorted(clinical_ids),
        "previous_answers": [
            {"question": q.question, **r.model_dump(exclude={"supporting_fact_ids"}, exclude_defaults=True)}
            for rnd in state.arbitration_rounds for q in rnd.dispatched_queries
            for r in rnd.responses if r.query_id == q.query_id
        ],
    }
    clarifications = {}
    if reading is not None:
        if reading.clarifications:
            by_number = {
                str(i): (f.statement, tuple(sorted(set(f.supporting_fact_ids))))
                for i, f in enumerate(state.latest_opinions["radiology"].objective_findings, 1)
            }
            by_source = {by_number[n.finding_number]: n for n in reading.clarifications}
            clarifications = {
                key: by_source[origin]
                for key, obs in index.items()
                if "radiology" in obs.sources and (origin := (obs.statement, tuple(obs.supporting_fact_ids))) in by_source
            }
        if clarifications:
            payload["影像科逐项核对所见"] = {
                key: {"实见": note.observed, "未获证实的细节": note.unspecified}
                for key, note in clarifications.items()
            }
        payload["阅片中尚未明确的征象属性"] = reading.unreported_attributes
        payload["hrct_reading_record"] = reading.pattern_synthesis.model_dump(exclude={"supporting_fact_ids"}, exclude_defaults=True)
    with managed_specialist_model("chair", model, config) as (resolved, params):
        agent = Agent(
            model=resolved,
            output_type=MechanismBPlanDraft,
            capabilities=[reference_choices("evidence_id", "same_observation_ids", choices=index)],
            system_prompt=_PROMPT_PATH.read_text(),
            retries=params.max_retries,
        )

        @agent.output_validator
        def _bind(draft: MechanismBPlanDraft) -> MechanismBPlanDraft:
            seen: set[str] = set()
            chosen = []
            for item in draft.candidates:
                ids = {item.evidence_id, *item.same_observation_ids}
                validate_fact_ids(ids, set(index), context_label="客观发现")
                if seen.intersection(ids):
                    continue
                seen.update(ids)
                item.same_observation_ids = sorted(ids - {item.evidence_id})
                chosen.append(item)
                if len(chosen) >= max_pivots:
                    break
            return MechanismBPlanDraft(candidates=chosen)

        draft = run_agent_sync(
            agent,
            json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
            model_settings=params.model_settings(),
            usage_limits=UsageLimits(request_limit=max(2, params.max_retries + 2)),
            on_progress=on_progress,
            label="chair:mechanism_b:plan",
        ).output
    if not draft.candidates:
        return MechanismBPlan(
            baseline_state=None, observations=list(index.values()), skip_reason="主持人未选出需核查的关键观察",
        )

    blind_index = {
        k: v.model_copy(update={"statement": clarifications[k].observed}) if k in clarifications else v
        for k, v in index.items()
    }
    snapshot = build_anchor_free_evidence_snapshot(state, blind_index)
    probes = [(snapshot, BASELINE_LABEL)]
    for item in draft.candidates:
        masked = without_observations(
            snapshot, {item.evidence_id, *item.same_observation_ids}
        )
        probes.append((masked, f"independent:mechanism_b:probe_{item.evidence_id}"))
    baseline, *others = run_boundary_probes_batch(
        probes,
        model=independent_model,
        config=independent_config,
        on_progress=on_progress,
    )
    pivots = []
    eligible = []
    comparisons = compare_states(
        baseline, others, check_pattern=state.has_hrct,
        model=independent_model, config=independent_config, on_progress=on_progress,
    )
    for item, after, axes in zip(draft.candidates, others, comparisons, strict=True):
        pivot = ContrastivePivotRecord(
            evidence=index[item.evidence_id],
            removed_ids=[item.evidence_id, *item.same_observation_ids],
            flipped_axes=axes,
            perturbed_state=after,
            claim=item.claim,
            concerns=[],
            alternative_changed=normalize_etiology_label(baseline.leading_alternative)
            != normalize_etiology_label(after.leading_alternative),
        )
        pivots.append(pivot)
    # 只给出依赖关系，避免用移除后的临时病因引导实证审查。
    payload.pop("hrct_reading_record", None)
    payload["claims"] = [
        {
            **c.model_dump(),
            "sensitive_axes": p.flipped_axes,
            "alternative_changed": p.alternative_changed,
        }
        for c, p in zip(draft.candidates, pivots, strict=True)
    ]
    by_id = _review_claims(
        payload,
        state=state,
        pivots=pivots,
        index=index,
        clinical_ids=clinical_ids,
        model=independent_model,
        config=independent_config,
        on_progress=on_progress,
    )
    for pivot in pivots:
        a = by_id[pivot.evidence.evidence_id]
        if a.action in ("withdraw", "conflict") and not _independent_basis(
            pivot, a.basis_ids, index
        ):
            # 同源记录足以纠正误引，不能自证这项观察已被推翻。
            a = a.model_copy(update={"action": "uncertain"})
        pivot.assessment = a
        # 临床判断可以保留，但实际观察的范围始终以影像科核对结果为准。
        if note := clarifications.get(pivot.evidence.evidence_id):
            pivot.verified_observation = note.observed
        if a.action != "retain":
            pivot.concerns.append(a.finding)
        if not a.query:
            pivot.dispatch_reason = "未提出新增核查"
        elif not (pivot.flipped or a.affects_primary):
            pivot.dispatch_reason = "不影响主要判断"
        elif reply := next((
            r for rnd in reversed(state.arbitration_rounds) for q in rnd.dispatched_queries
            for r in rnd.responses if r.query_id == q.query_id and r.target_specialty == q.target_specialty
            and a.query.can_reuse(q, r)
        ), None):
            pivot.dispatch_reason = f"相同材料已有答复 {reply.query_id}"
            pivot.review = reply.status
            if reply.status == "excluded":
                pivot.exclusion_ids = reply.supporting_fact_ids
        else:
            eligible.append((pivot, a.query))

    # 优先覆盖不同的诊断问题。同等影响时沿用主持人的排序。
    covered: set[str] = set()
    queries = []
    while eligible and len(queries) < max_queries:
        best = max(
            range(len(eligible)),
            key=lambda i: (
                bool(PRIMARY_AXES.intersection(eligible[i][0].flipped_axes) - covered),
                len(set(eligible[i][0].flipped_axes) - covered),
                len(eligible[i][0].flipped_axes),
                eligible[i][0].alternative_changed,
            ),
        )
        pivot, query = eligible.pop(best)
        pivot.dispatch_reason = "可核查且影响主要判断"
        covered.update(pivot.flipped_axes)
        pivot.query_id = f"B-{pivot.evidence.evidence_id}"
        queries.append(query.model_copy(update={"query_id": pivot.query_id}))
        # 同批重复的核查共享一次真实答复，即使刚好用完名额也不能丢失关联。
        others = []
        for related, candidate in eligible:
            if candidate.identity() == query.identity():
                related.query_id = pivot.query_id
                related.dispatch_reason = "同批相同问题已派发"
                covered.update(related.flipped_axes)
            else:
                others.append((related, candidate))
        eligible = others
    for pivot, _ in eligible:
        pivot.dispatch_reason = "本次核查预算已用尽"
    # 仅允许引用扰动前确有专科支持的替代判断。按原始事实排除同源转述。
    alternatives = {}
    for pivot in pivots:
        a = pivot.assessment
        alt = a.alternative
        if not alt or not a.affects_primary:
            continue
        removed = {
            fid for eid in pivot.removed_ids for fid in index[eid].supporting_fact_ids
        }
        support = {
            fid for eid in alt.evidence_ids for fid in index[eid].supporting_fact_ids
        }
        if removed.isdisjoint(support) and any(
            c.diagnosis == alt.diagnosis
            and c.support_strength != "weak"
            and support <= set(c.supporting_fact_ids)
            and removed.isdisjoint(c.supporting_fact_ids)
            for op in state.latest_opinions.values()
            for c in op.differential_diagnoses
        ):
            alternatives[pivot.evidence.evidence_id] = alt
    return MechanismBPlan(
        baseline_state=baseline,
        baseline_corrections={k: note.observed for k, note in clarifications.items()},
        observations=list(index.values()),
        alternatives=alternatives,
        pivots=pivots,
        dispatched_queries=queries,
        probes_used=len(probes),
    )


def finalize_mechanism_b_falsification(
    plan: MechanismBPlan,
    *,
    responses: Sequence[QueryResponse],
    dispatched: list[TargetedQuery],
) -> FalsificationResult:
    """只接受对应核查的实际结论。反事实备选不进入主持人输入。"""
    replies = {r.query_id: r for r in responses}
    pivots = []
    for pivot in plan.pivots:
        if pivot.query_id:
            answer = replies[pivot.query_id]
            pivot = pivot.model_copy(
                update={
                    "review": answer.status,
                    "exclusion_ids": answer.supporting_fact_ids
                    if answer.status == "excluded"
                    else [],
                }
            )
        pivots.append(pivot)
    withdrawn = {k for p in pivots if p.withdrawn for k in p.removed_ids}
    for p in pivots:
        alt = plan.alternatives.get(p.evidence.evidence_id)
        if (
            alt
            and withdrawn.isdisjoint(alt.evidence_ids)
            and (p.withdrawn or p.assessment.action in ("correct", "limit"))
        ):
            p.suggested_alternative = alt
    return FalsificationResult(
        skip_reason=plan.skip_reason,
        baseline_corrections=plan.baseline_corrections,
        triggered=bool(dispatched or withdrawn)
        or any(
            p.assessment.action in ("correct", "limit", "withdraw", "conflict")
            for p in pivots
        ),
        baseline_state=plan.baseline_state,
        observations=plan.observations,
        pivots=pivots,
        dispatched_queries=dispatched,
        responses=list(responses),
        probes_used=plan.probes_used,
    )


class SignedOpinion(BaseModel):
    clinical_summary: str = Field(
        min_length=1, description="一句约四十字的本科意见。保留仍成立的病因倾向和要点，篇幅以原句为限。"
    )


def revise_affected_summaries(
    opinions: dict[Specialty, SpecialistOpinion],
    result: FalsificationResult,
    *,
    models: Mapping[str, Model],
    configs: Mapping[str, LLMConfig | LLMParams],
    on_progress: ProgressCallback | None = None,
) -> dict[Specialty, SpecialistOpinion]:
    """只由原专科修订实际受影响的署名意见。原始证据与讨论记录保持不变。"""
    changes: dict[Specialty, list[str]] = {}
    for pivot in result.pivots:
        review = pivot.assessment
        if not review or not (pivot.withdrawn or review.action in ("limit", "correct", "withdraw")):
            continue
        reply = next((r for r in result.responses if r.query_id == pivot.query_id), None)
        basis = reply.answer if reply and pivot.withdrawn else review.finding
        for role in opinions:
            if role in review.affected_summaries:
                changes.setdefault(role, []).append(basis)
    if not changes:
        return opinions

    def sign(role: Specialty) -> SpecialistOpinion:
        original = opinions[role]
        with managed_specialist_model(role, models.get(role), configs.get(role)) as (model, params):
            agent = Agent(
                model=model, output_type=SignedOpinion, retries=params.max_retries,
                system_prompt=(
                    "你是原署名医师。在原句上做最小删改，供接诊医生直接阅读。"
                    "对照核实记录，删去超出证据的修饰语，必要时换成一句中能容纳的客观所见。"
                    "其余发现、诊断倾向和当前要处理的问题照原意保留。只有直接受到反证的判断才改。"
                    "校对经过、额外数据和局限说明留在复核记录中。原句已准确时照录。"
                ),
            )
            signed = run_agent_sync(
                agent,
                json.dumps({"专科": role, "原意见": original.clinical_summary, "已核实的事实": changes[role]}, ensure_ascii=False),
                model_settings=params.model_settings(),
                usage_limits=UsageLimits(request_limit=params.max_retries + 1),
                label=f"{role}:clinical_summary", on_progress=on_progress,
            ).output
        return original.model_copy(update={"clinical_summary": signed.clinical_summary})

    with ThreadPoolExecutor(max_workers=len(changes)) as pool:
        jobs = {role: pool.submit(copy_context().run, sign, role) for role in changes}
        revised = {role: job.result() for role, job in jobs.items()}
    result.previous_summaries = {role: opinions[role].clinical_summary for role in revised}
    return {**opinions, **revised}


def review_conflicts(result: FalsificationResult) -> list[ConflictRecord]:
    """未核实、缺少佐证、移除后改变判断都不产生分歧。"""
    index = {e.evidence_id: e for e in result.observations}
    removed = result.withdrawn_ids
    records = []
    for p in result.pivots:
        a = p.assessment
        if a and a.action == "conflict" and removed.isdisjoint(a.basis_ids):
            records.append(
                ConflictRecord(
                    conflict_id=f"review-{a.evidence_id}",
                    is_core=a.affects_primary,
                    topic=p.evidence.statement,
                    summary=f"{a.finding} {a.affected_claim}",
                    involved_specialties=list(
                        dict.fromkeys(
                            spec
                            for eid in [a.evidence_id, *a.basis_ids]
                            for spec in index[eid].sources
                        )
                    ),
                    resolved=False,
                )
            )
    return records
