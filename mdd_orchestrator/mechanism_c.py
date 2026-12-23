"""按主诊断的证据充分性选择必要补查与决策深度。"""

from __future__ import annotations

from collections import Counter
from contextlib import nullcontext
from collections.abc import Sequence
import json
from pathlib import Path

from pydantic import BaseModel, Field, StrictBool
from pydantic_ai import Agent, ModelRetry, UsageLimits
from pydantic_ai.models import Model

from agents.specialist_runtime import (
    validate_patient_description,
    GuidelineRetriever,
    SpecialistRagDeps,
    collect_valid_chunks_by_id,
    infer_population_group,
    resolve_effective_max_steps,
    validate_guideline_citation_items,
    managed_specialist_model,
    reference_choices,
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
    compare_states,
)
from mdd_orchestrator.chair import GatingConstraints, _register_chair_rag_tool, synthesize_gating_decision
from schemas.mdd_state import (
    ConflictRecord,
    ConflictResolution,
    DecisionStage,
    DiagnosticAxisState,
    DiagnosticConclusion,
    DiagnosticIndication,
    HypothesisReview,
    NonBlank,
    GapFlipProbeRecord,
    GatingAuditResult,
    GatingDecision,
    PartitionedGapItem,
    workup_name,
    PatternReview,
    RecommendedWorkup,
    SharedMDDState,
)
from tools.ragflow.retrieve import RagFlowRetriever, RetrievalFilter, RetrievalResult, select_documents

_PROMPT_PATH = Path(__file__).parent / "prompts/mechanism_c_partition.md"
_MAX_DIAGNOSTIC_GAPS = 6


class ReviewedGap(PartitionedGapItem):
    """强制逐项核对时效，保留旧版审计记录的读取能力。"""

    delay_consequence: NonBlank = Field(
        description="若等到下次病因复评才处理，依据本例现有资料会漏掉什么需要当下处置的风险？"
        "可等待时说明理由。区分急症时效、仅在未来启动治疗前需要和常规随访。"
    )
    urgent: StrictBool = Field(
        description="延迟会影响本次急症处置或当下安全时填 true，即使不改变主要病因也须保留。"
        "仅因检查现在可做或属于未来用药前提不能判为紧急。与延迟后果和建议时机一致。"
    )


class GapPartitionDraft(BaseModel):
    review: HypothesisReview | None = Field(
        description="审查后有正向实证的主要方向，沿用候选原名。无可靠方向时留空。"
    )
    pattern_review: PatternReview | None = Field(default=None, description="影像判断需修订且有直接影像依据时填写。")
    resolutions: list[ConflictResolution] = Field(
        default_factory=list,
        description="只记录凭既有实证已能解释的核心分歧。保留仍需新资料核实的争议。假设结果不能用于消解分歧。",
    )
    items: list[ReviewedGap] = Field(
        description="按原始缺项的输入顺序逐项归组，同一问题的同状态来源可合并。诊断优先级由实际检查指征决定。"
    )


class MechanismCGatingRunResult(BaseModel):
    """机制 C 门控裁决产出、检索留痕与完整审计记录。"""

    decision: GatingDecision
    retrieval_trace: list[RetrievalResult] = Field(default_factory=list)
    audit: GatingAuditResult
    conflicts: list[ConflictRecord]


def determine_locked_stage(
    *,
    anchor_stable: bool,
    has_moderate_or_strong_candidate: bool,
    has_unresolved_core_conflict: bool,
    minimal_flipping_set: Sequence[str],
    has_weak_candidate: bool = False,
) -> tuple[DecisionStage, str]:
    if not has_moderate_or_strong_candidate and not has_weak_candidate:
        return 1, "缺乏有充分支持的初步病因方向。"
    if has_unresolved_core_conflict:
        return 2, "影响主诊断的分歧尚未解决。"
    if not has_moderate_or_strong_candidate:
        return 2, "仅能提出弱支持的工作方向，须进一步核实病因。"
    if not anchor_stable:
        return 2, "已有初步方向，现有依据尚不能充分区分主要病因。"
    if minimal_flipping_set:
        return 2, "仍有检查结果可能改变主诊断或削弱其依据。"
    return 3, "主诊断有充分支持，现有关键缺口未动摇该判断。"


def _review_evidence(
    state: SharedMDDState,
    baseline: DiagnosticAxisState,
    index,
    unresolved,
    *,
    deps: SpecialistRagDeps,
    prior_retrieval_traces: Sequence[RetrievalResult],
    max_steps: int | None,
    model,
    config,
    on_progress,
) -> GapPartitionDraft:
    merged = state.merged_evidence
    assert merged is not None
    raw = {f"m{i}": gap for i, gap in enumerate((*merged.true_gaps, *merged.pending_gaps), 1)}
    hypotheses = []
    if baseline.primary_etiology and baseline.support_ids:
        hypotheses.append(baseline.primary_etiology)
    if baseline.leading_alternative and baseline.alternative_ids:
        hypotheses.append(baseline.leading_alternative)
    # 弱支持方向仍可由独立评估凭实际观察重新提出。
    team = merged.working_diagnosis
    if team and team.support_strength != "weak":
        hypotheses.append(team.diagnosis)
    chunks = collect_valid_chunks_by_id(prior_retrieval_traces)
    policy = RetrievalFilter(population_group=deps.population_group) if deps.population_group else None
    cited = {c.chunk_id for op in state.latest_opinions.values() for c in op.cited_guidelines}
    if team:
        cited.update(c.chunk_id for c in team.cited_guidelines)
    payload = {
        "base_anchors": state.base_anchors.model_dump(exclude_none=True),
        "has_hrct": state.has_hrct,
        "guidelines": {
            key: chunks[key].content for key in sorted(cited.intersection(chunks))
            if policy and select_documents([chunks[key].meta], policy)
        },
        "observations": [item.model_dump(exclude={"supporting_fact_ids"}) for item in index.values()],
        "independent_assessment": baseline.model_dump(exclude_defaults=True),
        "eligible_hypotheses": list(dict.fromkeys(h for h in hypotheses if h)),
        "current_evidence": merged.working_diagnosis.model_dump(include={"rationale", "limiting_points", "support_strength"})
        if merged.working_diagnosis
        else merged.etiology_limitation,
        "reviewed_claims": [
            {"claim": p.assessment.affected_claim, "finding": p.assessment.finding}
            for p in state.falsification_result.pivots
            if p.assessment and not p.withdrawn
            and p.assessment.action in ("limit", "correct", "conflict")
        ] if state.falsification_result else [],
        "unresolved": {
            key: c.model_dump(include={"topic", "summary", "resolution_note", "current_impact"})
            for key, c in unresolved.items()
        },
        "working_diagnosis": team.diagnosis if team and team.diagnosis in hypotheses else None,
        "established_phenotype": merged.established_phenotype.diagnosis
        if merged.established_phenotype
        else None,
        "working_pattern": merged.working_pattern,
        "pattern_components": merged.pattern_components,
        "confirmed_key_findings": merged.confirmed_key_findings,
        "raw_gaps": {key: gap.model_dump() for key, gap in raw.items()},
        "max_diagnostic_gaps": _MAX_DIAGNOSTIC_GAPS,
    }
    if state.ct_availability:
        payload["ct_availability"] = state.ct_availability
    imaging_ids = {k for k, e in index.items() if "radiology" in e.sources}

    def visible_guidelines(current: SpecialistRagDeps) -> set[str]:
        return set(payload["guidelines"]).union(collect_valid_chunks_by_id(current.retrieval_trace))

    with managed_specialist_model("chair", model, config) as (resolved, params):
        agent = Agent(
            model=resolved,
            deps_type=SpecialistRagDeps,
            output_type=GapPartitionDraft,
            capabilities=[
                reference_choices(
                    "supporting_ids", "discriminating_ids", "opposing_ids", "competing_ids",
                    "evidence_ids", choices=index,
                ),
                reference_choices("conflict_id", choices=unresolved),
                reference_choices("imaging_ids", choices=imaging_ids),
                reference_choices("diagnosis", choices=payload["eligible_hypotheses"]),
                reference_choices("source_items", choices=raw),
                reference_choices("chunk_id", choices=visible_guidelines),
            ],
            system_prompt=_PROMPT_PATH.read_text(),
            retries=params.max_retries,
        )

        _register_chair_rag_tool(agent)

        @agent.output_validator
        def _bind(draft: GapPartitionDraft) -> GapPartitionDraft:
            traces = [*prior_retrieval_traces, *deps.retrieval_trace]
            visible = visible_guidelines(deps)
            r = draft.review
            for claim in [*draft.items, *([r] if r else [])]:
                if any(c.chunk_id not in visible for c in claim.cited_guidelines):
                    raise ModelRetry("只能采用本轮可见的指南原文，缺少依据时先查证或留空。")
                claim.cited_guidelines = validate_guideline_citation_items(claim.cited_guidelines, traces)
            if r:
                validate_patient_description(state.base_anchors.sex, r.rationale, *r.limiting_points)
                if (payload["guidelines"] or deps.retrieval_trace) and not r.guideline_review.strip():
                    raise ModelRetry("请说明已提供或新检索的指南依据是否适用于当前主张。")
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
            if actual != Counter(raw.keys()):
                missing = [key for key in raw if key not in actual]
                extra = [key for key, count in actual.items() if key not in raw or count > 1]
                raise ModelRetry(f"请按原始缺项逐一归组。遗漏编号 {missing}，多余或重复编号 {extra}。")
            if (
                sum(i.bucket == "diagnostic" for i in draft.items)
                > _MAX_DIAGNOSTIC_GAPS
            ):
                raise ModelRetry("请按诊断目的归并缺口并遵守输入规定的候选上限。")
            for n, item in enumerate(draft.items, 1):
                item.gap_id = f"G{n}"
                sources = [raw[key] for key in item.source_items]
                item.source_items = [gap.item for gap in sources]
                statuses = {gap.is_pending for gap in sources}
                if len(statuses) != 1:
                    raise ModelRetry("待回报项目与尚需安排的检查分开列出。")
                item.is_pending = statuses.pop()
                if item.is_pending:
                    # 在途检查名称来自 T0。另选观察对象不改变实际送检项目。
                    item.item = "、".join(item.source_items)
                if item.bucket == "diagnostic":
                    if not item.worst_case_hypothesis:
                        raise ModelRetry("诊断缺口需要单一客观观察名称及其可能结果。")
                else:
                    item.finding = item.result = None
            return draft

        return run_agent_sync(
            agent,
            json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
            deps=deps,
            model_settings=params.model_settings(),
            usage_limits=UsageLimits(request_limit=resolve_effective_max_steps("chair", params, max_steps)),
            on_progress=on_progress,
            label="chair:mechanism_c:review",
        ).output


class IndicationReview(BaseModel):
    indications: list[DiagnosticIndication] = Field(description="按优先级选择现在确有病因鉴别指征的项目。同一问题优先选最直接的一项，可以为空。")


def _review_indications(
    snapshot: dict, candidates: Sequence[PartitionedGapItem], *, model, config, on_progress,
) -> list[DiagnosticIndication]:
    """只给客观资料和候选观察对象。先确定检查指征，再代入假设结果。"""
    items = {g.gap_id: {"item": g.item, "finding": g.finding} for g in candidates}
    pending = {g.gap_id: g.source_items for g in candidates if g.is_pending}
    prompt = (
        "你负责选择确有指征的病因检查。设想现在只看得到患者已有的资料，还没有候选项目的任何结果。"
        "先问哪一项实际发现让另一病因值得追查，或哪条必要的诊断条件尚未满足。"
        "只有在此时就会为区分主要病因而安排的项目才入选。"
        "常规筛查、为求全面进行的重复检测、仅影响严重程度或处置安全的项目另行管理。"
        "尚无初步病因方向时，只选建立方向必需的基础项目。用最少的检查回答现存的临床疑问。候选条目包含多项内容时，选择能回答疑问的一项，其余内容维持未知。单项名称须从原项目中原文选取，无法分拆时保留原名称和观察对象。在途项目改选指标时也须沿用原文。"
    )
    with managed_specialist_model("independent", model, config) as (resolved, params):
        agent = Agent(
            model=resolved, output_type=IndicationReview,
            capabilities=[reference_choices("gap_id", choices=items)],
            system_prompt=prompt, retries=params.max_retries,
        )
        @agent.output_validator
        def _validate_selection(review: IndicationReview) -> IndicationReview:
            seen = set()
            for choice in review.indications:
                if choice.gap_id in seen or choice.gap_id not in items:
                    raise ModelRetry("每个已给出的检查编号仅可选择一次。")
                seen.add(choice.gap_id)
                sources = pending.get(choice.gap_id)
                if (sources and choice.item != items[choice.gap_id]["item"]
                        and not any(choice.item in source for source in sources)):
                    raise ModelRetry("核查项目须保留原名或选取原文明确包含的子项，不能替换为其他检查。")
                if (sources and choice.finding != items[choice.gap_id]["finding"]
                        and not any(choice.finding in source for source in sources)):
                    raise ModelRetry("更换在途项目的观察对象时，只能选取原文明确包含的指标。")
                if items[choice.gap_id] != {"item": choice.item, "finding": choice.finding}:
                    if not choice.result or not choice.feasibility:
                        raise ModelRetry("改变项目或观察对象时，须同时给出该单项的假设结果与可行条件。")
            return review

        return run_agent_sync(
            agent, json.dumps({**snapshot, "candidates": items}, ensure_ascii=False, separators=(",", ":")),
            model_settings=params.model_settings(),
            usage_limits=UsageLimits(request_limit=max(2, params.max_retries + 2)),
            label="independent:mechanism_c:indications", on_progress=on_progress,
        ).output.indications


def _focused_gaps(
    candidates: Sequence[PartitionedGapItem], indications: Sequence[DiagnosticIndication] | None,
) -> list[PartitionedGapItem]:
    if indications is None:
        return list(candidates)
    selected = {i.gap_id: i for i in indications}
    focused = []
    for g in candidates:
        if not (i := selected.get(g.gap_id)):
            continue
        update = {"rationale": i.reason}
        if (i.item, i.finding) != (g.item, g.finding):
            update.update(item=i.item, finding=i.finding, result=i.result, feasibility=i.feasibility, cited_guidelines=[])
        focused.append(g.model_copy(update=update))
    return focused


def _workup(gap: PartitionedGapItem) -> RecommendedWorkup:
    name = workup_name(gap.item, is_pending=gap.is_pending)
    note = gap.feasibility
    if gap.bucket == "diagnostic":
        category, impact = "diagnostic", "复评主要诊断"
    elif gap.bucket == "treatment_safety":
        category, impact = "safety_baseline", "决定处置时机"
    else:
        category, impact = "auxiliary_followup", "复评当前严重度和处置需求"
        if gap.bucket == "infeasible" and not gap.is_pending:
            name = f"复评{gap.item}的安全条件及替代办法"
            note = f"暂缓原项目，优先复评。{note}"
            impact = "明确可行的核查途径"
    return RecommendedWorkup(
        item=name,
        category=category,
        priority="essential",
        urgent=gap.urgent,
        purpose=gap.rationale,
        expected_impact=impact,
        feasibility_note=note,
        cited_guidelines=gap.cited_guidelines,
    )


def conflict_review_options(audit: GatingAuditResult) -> dict[str, RecommendedWorkup]:
    """原有分歧可能在压力测试前后都存在。候选仅含可行且尚未安排的诊断核查。"""
    if audit.locked_stage != 2 or not audit.has_unresolved_core_conflict:
        return {}
    # 未进入病因压力测试的候选仍可能直接解决分歧。已有安排不再重复提供。
    focused = {g.gap_id: g for g in _focused_gaps(audit.partitioned_gaps, audit.indications)}
    used = set(audit.minimal_flipping_set) | {g.item for g in audit.partitioned_gaps if g.urgent}
    options = {}
    for original in audit.partitioned_gaps:
        g = focused.get(original.gap_id, original)
        if g.bucket == "diagnostic" and not g.urgent and g.item not in used:
            options[g.gap_id] = _workup(g).model_copy(update={"priority": "targeted"})
            used.add(g.item)
    return options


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
    if age is None:
        age = state.base_anchors.age
    conflicts = {
        c.conflict_id: c for c in [*state.conflicts, *merged.updated_conflicts]
    }
    disputed = {k: c for k, c in conflicts.items() if c.is_core and not c.resolved}
    cm = nullcontext(retriever) if retriever is not None else RagFlowRetriever()
    with cm as active_retriever:
        deps = SpecialistRagDeps(retriever=active_retriever, population_group=infer_population_group(age))
        draft = _review_evidence(
            state, baseline, index, disputed, deps=deps, prior_retrieval_traces=prior_retrieval_traces,
            max_steps=max_steps, **kwargs,
        )
    review = draft.review
    pattern = draft.pattern_review
    if pattern and not (state.has_hrct and all(
        k in index and "radiology" in index[k].sources for k in pattern.imaging_ids
    )):
        pattern = None
    if pattern:
        if pattern.pattern != "混合型":
            pattern.components = []
        elif len(set(pattern.components)) < 2:
            # 缺少独立的组成依据时沿用合并判断。
            pattern = None
    anchor = None
    if review and review.challenge != "refuted":
        observations = [index[k] for k in review.supporting_ids]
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
            cited_guidelines=review.cited_guidelines,
        )
    # 生成时采用严格契约，进入团队状态后统一为可兼容历史的审计类型。
    partition = [PartitionedGapItem.model_validate(g.model_dump()) for g in draft.items]
    diagnostic = [g for g in partition if g.bucket == "diagnostic"]
    safety = [g for g in partition if g.bucket == "treatment_safety"]
    # 只把本次判断实际采用、且仍能追溯的依据用于消解。保留合并时的原始记录。
    resolutions = []
    if anchor and review and review.challenge == "resolved":
        considered = set(review.supporting_ids + review.opposing_ids + review.competing_ids)
        for resolution in draft.resolutions:
            key = resolution.conflict_id
            if key in disputed and considered.issuperset(resolution.evidence_ids):
                conflicts[key] = disputed.pop(key).model_copy(update={
                    "resolved": True, "resolution_note": resolution.resolution_note,
                })
                resolutions.append(resolution)
    unresolved = list(disputed.values())
    viable = anchor is not None
    sufficient = bool(
        review
        and review.discriminating_ids
        and (
            review.challenge == "resolved"
            or (review.challenge is None and not review.competing_ids and not review.opposing_ids)
        )
    )

    def pressure_changes(results):
        # 对照必须是同一独立评估者在真实资料上的回答，不能把原有分歧算成检查的影响。
        reviewed = baseline.model_copy(update={"primary_etiology": anchor.diagnosis})
        *axes, disagreement = compare_states(
            baseline, [*results, reviewed], check_pattern=state.has_hrct, **probe_args,
        )
        if "primary_etiology" in disagreement:
            # 原本倾向其他病因时，转向主持人认可的方向或削弱竞争解释均不构成推翻。
            changed = [i for i, diff in enumerate(axes) if "primary_etiology" in diff]
            against = compare_states(
                reviewed, [results[i] for i in changed], check_pattern=False, **probe_args,
            )
            for diff in axes:
                if "anchor_stable" in diff:
                    diff.remove("anchor_stable")
            for i, diff in zip(changed, against, strict=True):
                if "primary_etiology" not in diff:
                    axes[i].remove("primary_etiology")
        return axes

    def inject(group):
        # 仅代入检查能直接返回的观察，隔离主持人假设、诊断倾向和缺口解释。
        return {
            **snapshot,
            "additional_observations": [
                {"finding": g.finding, "result": g.result} for g in group
            ],
        }

    def record(group, result, axes) -> GapFlipProbeRecord:
        return GapFlipProbeRecord(
            gap_id="+".join(g.gap_id for g in group),
            item="、".join(g.item for g in group),
            worst_case_hypothesis="；".join(g.worst_case_hypothesis for g in group),
            flipped=bool(PRIMARY_AXES.intersection(axes)),
            baseline_etiology=baseline.primary_etiology,
            perturbed_etiology=result.primary_etiology,
            baseline_pattern=baseline.imaging_pattern or "",
            perturbed_pattern=result.imaging_pattern or "",
            anchor_stable=result.anchor_stable,
            flipped_axes=axes,
            rationale=result.rationale,
        )

    indications = None
    if diagnostic and (viable or len(diagnostic) > 1):
        indications = _review_indications(snapshot, diagnostic, **probe_args)
    selected = _focused_gaps(diagnostic, indications)
    singles = []
    joint = []
    decisive = []
    if viable and selected:
        results = run_boundary_probes_batch(
            [
                (inject([g]), f"independent:mechanism_c:probe_{g.gap_id}")
                for g in selected
            ],
            **probe_args,
        )
        comparisons = pressure_changes(results)
        singles = [
            record([g], r, axes)
            for g, r, axes in zip(selected, results, comparisons, strict=True)
        ]
        decisive = [g for g, p in zip(selected, singles, strict=True) if p.flipped]

        def changes(group):
            result = run_boundary_probe(
                inject(group), label="independent:mechanism_c:probe_joint", **probe_args
            )
            axes = pressure_changes([result])[0]
            joint.append(record(group, result, axes))
            return joint[-1].flipped

        if not decisive and len(selected) > 1 and changes(selected):
            decisive = selected.copy()
            for gap in selected:
                if len(decisive) <= 2:
                    break  # 单项已测过。
                trial = [g for g in decisive if g != gap]
                if changes(trial):
                    decisive = trial

    essential = [g.item for g in decisive]
    conflict = bool(unresolved)
    stage, reason = determine_locked_stage(
        anchor_stable=sufficient,
        has_moderate_or_strong_candidate=anchor is not None and anchor.support_strength != "weak",
        has_weak_candidate=anchor is not None and anchor.support_strength == "weak",
        has_unresolved_core_conflict=conflict,
        minimal_flipping_set=essential,
    )
    # 紧急性独立于病因鉴别价值。不可行时只复评条件，不要求执行原检查。
    workups = [_workup(g) for g in partition if g.urgent]
    workups.extend(_workup(g) for g in decisive if not g.urgent)
    basic_options = {
        g.gap_id: _workup(g) for g in selected if stage == 1 and not g.urgent
    }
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
    handoff = [workup_name(g.item, is_pending=g.is_pending) for g in safety]
    audit = GatingAuditResult(
        observations=list(index.values()),
        baseline_state=baseline,
        review=review,
        pattern_review=pattern,
        resolutions=resolutions,
        reused_baseline=reused_baseline,
        partitioned_gaps=partition,
        indications=indications,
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
        conflict_options=conflict_review_options(audit),
        safety_handoff_gaps=handoff,
        locking_rationale=reason,
    )
    reviewed = merged.model_copy(
        update={
            "updated_conflicts": list(conflicts.values()),
            "working_diagnosis": anchor,
            "working_pattern": pattern.pattern if pattern else merged.working_pattern,
            "pattern_components": pattern.components if pattern else merged.pattern_components,
            "etiology_limitation": "" if anchor else merged.etiology_limitation,
        }
    )
    result = synthesize_gating_decision(
        state.model_copy(update={"merged_evidence": reviewed, "conflicts": reviewed.updated_conflicts}),
        age=age,
        prior_retrieval_traces=[*prior_retrieval_traces, *deps.retrieval_trace],
        gating_constraints=constraints,
        retriever=retriever,
        max_steps=max_steps,
        **kwargs,
    )
    return MechanismCGatingRunResult(
        decision=result.decision, retrieval_trace=[*deps.retrieval_trace, *result.retrieval_trace], audit=audit,
        conflicts=reviewed.updated_conflicts,
    )
