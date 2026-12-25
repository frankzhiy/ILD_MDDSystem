"""专科中立主持人（Chair）：团队仲裁组织、全局证据合并与基线决策深度裁决。"""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import nullcontext
from functools import cache
import json
from pathlib import Path
import re
from typing import Any, get_args

from pydantic import BaseModel, Field, ValidationError, create_model, model_validator
from pydantic_ai import Agent, ModelRetry, RunContext, UsageLimits
from pydantic_ai.models import Model

from agents.specialist_runtime import (
    validate_patient_description,
    fact_choices,
    reference_choices,
    GuidelineRetriever,
    SpecialistRagDeps,
    collect_opinion_fact_ids,
    collect_valid_chunks_by_id,
    execute_guideline_search,
    infer_population_group,
    managed_specialist_model,
    resolve_effective_max_steps,
    validate_fact_ids,
    validate_guideline_citation_items,
)
from configs.llm_config import LLMConfig, LLMParams
from llm.client import ProgressCallback, run_agent_sync
from mdd_orchestrator.decision_review import check_answers, for_chair
from schemas.decision_review import Answer, FinalDraft, ReviewInput
from schemas.process_review import ReviewResponse
from mdd_orchestrator.mechanism_b import (
    AlignedDiagnosis, SourcedDiagnosis, SourcedPhenotype, candidate_keys, evidence_index, resolve_scopes,
    resolve_selection, supporting_links, verify_positions,
)
from mdd_orchestrator.mechanism_c import record_shifts, verify_resolutions, verify_updates
from schemas.deliberation import (
    Comparison, RecordedDisposition, TrackedDisposition,
    Attribution, ConditionalImpact, Disposition, ImpactAudit, PremiseResolution, ScopedResolution, Text,
)
from schemas.mdd_state import (
    ConflictRecord,
    GatingDecision,
    GatingDraft,
    EstablishedPhenotype,
    EvidenceSynthesis,
    GlobalEvidenceGap,
    QueryResponse,
    RecommendedWorkup,
    workup_name,
    MergedEvidenceSummary,
    SharedMDDState,
    TargetedQuery,
)
from schemas.radiology_reading import HRCTPattern, HRCTPatternSynthesis
from schemas.specialist_opinion import GuidelineCitation
from tools.ct_quant.schema import format_quant_for_prompt
from tools.ragflow.retrieve import (
    ClinicalStage,
    DiagnosticClinicalStage,
    DiseaseDomain,
    RagFlowRetriever,
    RetrievalFilter,
    RetrievalResult,
    select_documents,
    SpecialScenario,
)

_PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"
_ALL_DISEASE_DOMAINS: tuple[DiseaseDomain, ...] = get_args(DiseaseDomain)

DEBIAS_QUERY_RE = re.compile(
    r"(?:呼吸|风湿(?:免疫)?|病理)科(?:医生|专家)?(?:已|高度)?"
    r"(?:考虑|认为|倾向|怀疑|判定|确诊)|置信度|诊断概率|请(?:改判|改诊|同意)"
)


class ChairArbitrationPlan(BaseModel):
    """主持人在单轮会诊讨论后输出的仲裁与核查派发计划。"""

    consensus_points: list[str] = Field(
        default_factory=list,
        description="目前已达成一致的多学科共识要点。",
    )
    identified_conflicts: list[str] = Field(
        default_factory=list,
        description="新发现或尚未解决的跨专科分歧摘要。",
    )
    auto_resolved_queries: list[str] = Field(
        default_factory=list,
        description="已在共享板上由他科既有意见直接回答的跨科问题及答复摘要。",
    )
    dispatched_queries: list[TargetedQuery] = Field(
        default_factory=list,
        description="本轮需要派发给目标专科核实的定向核查请求；无需进一步核查时留空。",
    )
    conflicts: list[ConflictRecord] = Field(
        default_factory=list,
        description="当前全局分歧清单的最新状态（含已消解与仍未消解的分歧）。",
    )
    chair_notes: str = Field(
        default="",
        description="主持人对本轮讨论进展与后续收敛方向的简要汇总说明。",
    )


class ChairArbitrationRunResult(BaseModel):
    """主持人单轮仲裁产出及检索留痕。"""

    plan: ChairArbitrationPlan
    retrieval_trace: list[RetrievalResult] = Field(default_factory=list)


class EvidenceMergeDraft(EvidenceSynthesis):
    """分别回答病变和模式。主要病因沿用共享证据模型的可选结论。"""

    established_phenotype: EstablishedPhenotype | None = Field(
        description="已确认的肺部病变及其直接证据，病因未定时仍需回答。依据不足时填空值。"
    )
    working_pattern: HRCTPattern | None = Field(description="影像科支持的主导模式，无依据时填空值。")


class EvidenceMergeRunResult(BaseModel):
    """全局证据合并产出。"""

    merged: MergedEvidenceSummary
    process_responses: list[ReviewResponse] = Field(default_factory=list)
    attributions: list[Attribution] = Field(default_factory=list)
    comparison: Comparison | None = None
    updates: list[RecordedDisposition | Disposition] = Field(default_factory=list)
    resolutions: list[PremiseResolution] = Field(default_factory=list)


class BaselineGatingRunResult(BaseModel):
    """基线决策深度裁决产出及检索留痕。"""

    decision: GatingDecision
    process_responses: list[ReviewResponse] = Field(default_factory=list)
    impact_audit: ImpactAudit | None = None
    attributions: list[Attribution] = Field(default_factory=list)
    comparison: Comparison | None = None
    updates: list[RecordedDisposition | Disposition] = Field(default_factory=list)
    resolutions: list[PremiseResolution] = Field(default_factory=list)
    retrieval_trace: list[RetrievalResult] = Field(default_factory=list)


class ReviewedGatingRunResult(BaselineGatingRunResult):
    answers: list[Answer]


class WithUpdates(BaseModel):
    updates: list[Disposition]

    @model_validator(mode="before")
    @classmethod
    def _require_actual_concern(cls, data):
        if "resolutions" not in cls.model_fields and isinstance(data, dict) and data.get("resolutions"):
            raise ValueError("本轮没有提出复议疑点，不填写 resolutions。")
        return data


class WithConcerns(BaseModel):
    resolutions: list[ScopedResolution] = Field(min_length=1)


class AttributedMerge(EvidenceMergeDraft):
    established_phenotype: SourcedPhenotype | None = Field(description="已确认的肺部病变，依据不足时填空值。")
    working_diagnosis: SourcedDiagnosis | None = Field(
        default=None, description="有依据的主要病因，无法确定时留空并说明局限。"
    )


class RevisedMerge(EvidenceMergeDraft, WithUpdates):
    pass


class JointMerge(AttributedMerge, WithUpdates):
    pass


class AttributedDecision(GatingDraft):
    conclusions: list[AlignedDiagnosis] = Field(
        default_factory=list, description="仅列主诊断与影响处理的鉴别诊断，已确认病变单列在合并记录中。"
    )


class ConditionalWorkup(RecommendedWorkup):
    expected_impact: ConditionalImpact | Text = Field(description="关键分流用条件对象，其他安排简述影响。")


class RevisedDecision(GatingDraft, WithUpdates):
    recommended_workups: list[ConditionalWorkup] = Field(default_factory=list)
    no_fork_reason: Text | None = Field(description="只有未采用条件对象时说明理由，其余填 null。")


class JointDecision(RevisedDecision):
    conclusions: list[AlignedDiagnosis] = Field(default_factory=list)


class ReviewedMerge(RevisedMerge, WithConcerns):
    pass


class ReviewedJointMerge(JointMerge, WithConcerns):
    pass


class ReviewedDecision(RevisedDecision, WithConcerns):
    pass


class ReviewedJointDecision(JointDecision, WithConcerns):
    pass


class _ProcessAnswers(BaseModel):
    process_responses: list[ReviewResponse]


@cache
def _with_process_answers(base):
    return create_model("Examined" + base.__name__, __base__=(base, _ProcessAnswers))


@cache
def _with_trajectory(base, comparison: bool, shifts: bool):
    fields = {}
    if comparison:
        fields["comparison"] = (Comparison, ...)
    if shifts:
        fields["updates"] = (list[TrackedDisposition], ...)
    return create_model("Staged" + base.__name__, __base__=base, **fields)


def _protocol(state: SharedMDDState, *, final: bool):
    drafts = (GatingDraft, AttributedDecision, RevisedDecision, JointDecision) if final else (
        EvidenceMergeDraft, AttributedMerge, RevisedMerge, JointMerge
    )
    extra = {}
    files = ["baseline_gating.md", "rag_tool.md"] if final else ["evidence_merge.md"]
    index = 0
    if state.evidence_map is not None:
        index += 1
        files.append("scope_decision.md" if final else "integration.md")
        extra["evidence_map"] = evidence_index(state.evidence_map)
        if final:
            extra["scopes"] = {key: row.model_dump() for key, row in state.scopes.items()}
    audit = state.revision
    if audit and audit.plan.dependencies:
        index += 2
        files.append("disposition.md")
        if final:
            files.append("reassessment.md")
            if audit.fresh_review:
                extra["independent_review"] = audit.fresh_review.model_dump()
        # 只给主持人受影响的主张和实际事件。建议和真实回执分开。
        extra["revision"] = {
            "dependencies": [d.model_dump() for d in audit.plan.dependencies],
            "events": {d.event: audit.events[d.event].model_dump(exclude_none=True) for d in audit.plan.dependencies},
            "claims": {d.claim: audit.claims[d.claim] for d in audit.plan.dependencies},
            "dispatched": audit.dispatched,
        }
        # 保留合并出的临床判断，但不把逐条更新草稿作为终判答案提供。
        # 保留比对原话，检查者的单向质疑只存审计记录，避免预设应当收紧。
        concerns = {
            c.query_id: c.concern.model_dump(include={"statement", "source"})
            for c in audit.checks if c.concern
        }
        if concerns:
            extra["revision"]["concerns"] = concerns
            files.append("resolve_premises.md")
            reviewed = (ReviewedDecision, ReviewedJointDecision) if final else (ReviewedMerge, ReviewedJointMerge)
            drafts = (*drafts[:2], *reviewed)
    draft = drafts[index]
    comparison = bool(state.consensus and state.consensus.preliminary)
    shifts = bool(state.belief and audit and audit.plan.dependencies)
    if comparison:
        extra["evidence_first"] = state.consensus.chair_input()
        files.append("compare_evidence.md")
    if shifts:
        extra["propagation"] = state.belief.chair_input()
        files.append("compare_changes.md")
    if comparison or shifts:
        draft = _with_trajectory(draft, comparison, shifts)
    process = state.process_review
    if process is not None:
        files.append("speaker.md")
        points = process.points()
        if points:
            files.append("process_points.md")
            if "B1" in points:
                files.append("process_b.md")
            if "C1" in points:
                files.append("process_c.md")
            if "B1" in points and "C1" in points:
                files.append("process_joint.md")
            # 两次裁决核实同一批原话。后一次不能拿上一次的解释作为新依据。
            extra["process_points"] = {k: row.model_dump() for k, row in points.items()}
            extra["passages"] = {k: row.model_dump() for k, row in process.passages.items()}
            draft = _with_process_answers(draft)
    return draft, _load_chair_prompt(*files), extra


def _protocol_choices(state, board_ids):
    choices = [fact_choices(board_ids), specialty_choices(state)]
    if state.process_review and state.process_review.points():
        choices.append(reference_choices("point", choices=state.process_review.points()))
    graph = state.evidence_map
    if graph is not None:
        choices.extend([
            reference_choices("scope_ids", choices=state.scopes),
            reference_choices("same_claim", choices=candidate_keys(graph)),
            reference_choices("candidate_id", choices=candidate_keys(graph)),
            reference_choices("links", choices=supporting_links(graph)),
            reference_choices("reservations", choices=graph.statements),
            reference_choices("source", choices=[k for k, item in graph.statements.items() if item.opposing]),
            reference_choices("fact", choices=graph.by_fact),
        ])
    if state.revision and state.revision.plan.dependencies:
        deps = state.revision.plan.dependencies
        choices.extend([
            reference_choices("event", choices={d.event for d in deps}),
            reference_choices("claim", choices={d.claim for d in deps}),
            reference_choices("review_id", choices=[c.query_id for c in state.revision.checks if c.concern]),
        ])
    return choices


def _render_impacts(draft: RevisedDecision) -> tuple[list[RecommendedWorkup], ImpactAudit]:
    branches = []
    workups = []
    for w in draft.recommended_workups:
        impact = w.expected_impact
        structured = isinstance(impact, ConditionalImpact)
        if structured and impact.first.condition == impact.alternative.condition:
            raise ModelRetry("同一安排的两个分流条件必须不同。")
        branches.append(impact if structured else None)
        workups.append(RecommendedWorkup(
            **w.model_dump(exclude={"expected_impact"}),
            expected_impact=impact.describe() if structured else impact,
        ))
    if any(branches) == bool(draft.no_fork_reason):
        raise ModelRetry("若无条件对象请填写 no_fork_reason，否则填 null。无需追加检查。")
    return workups, ImpactAudit(branches=branches, no_fork_reason=draft.no_fork_reason)


def _verify_protocol(state, draft):
    uses = []
    updates = getattr(draft, "updates", [])
    # 当前输出契约要求拆分三个判断，存档与断点统一使用可兼容旧记录的类型。
    resolutions = [PremiseResolution(**row.model_dump()) for row in getattr(draft, "resolutions", [])]
    if state.revision and state.revision.plan.dependencies:
        verify_updates(state.revision, updates)
        verify_resolutions(state.revision, resolutions)
    if state.belief and updates:
        updates = record_shifts(state.belief, updates)
    review = dict(attributions=uses, updates=updates, resolutions=resolutions, comparison=getattr(draft, "comparison", None))
    if state.process_review is not None:
        responses = getattr(draft, "process_responses", [])
        try:
            state.process_review.check_responses(responses)
        except ValueError as exc:
            raise ModelRetry(str(exc)) from exc
        review["process_responses"] = responses
    graph = state.evidence_map
    if graph is not None:
        def resolve(item):
            if isinstance(item, AlignedDiagnosis):
                conclusion, use = resolve_scopes(graph, item, state.scopes)
            else:
                conclusion, use = resolve_selection(graph, item)
            verify_positions(state, graph, use)
            uses.append(use)
            return conclusion

        if isinstance(draft, AttributedMerge):
            draft = EvidenceMergeDraft(
                **draft.model_dump(exclude={"established_phenotype", "working_diagnosis", "updates", "resolutions", "comparison"}),
                established_phenotype=resolve(draft.established_phenotype) if draft.established_phenotype else None,
                working_diagnosis=resolve(draft.working_diagnosis) if draft.working_diagnosis else None,
            )
    if isinstance(draft, GatingDraft) and (graph is not None or isinstance(draft, RevisedDecision)):
        workups = draft.recommended_workups
        if isinstance(draft, RevisedDecision):
            workups, review["impact_audit"] = _render_impacts(draft)
        draft = GatingDraft(
            **draft.model_dump(exclude={"conclusions", "updates", "resolutions", "comparison", "recommended_workups", "no_fork_reason"}),
            conclusions=[resolve(c) for c in draft.conclusions] if graph is not None else draft.conclusions,
            recommended_workups=workups,
        )
    return draft, review


def _load_chair_prompt(*filenames: str) -> str:
    sections = [
        (_PROMPTS_DIR / name).read_text(encoding="utf-8").strip()
        for name in filenames
    ]
    return "\n\n".join(sections)


def _register_chair_rag_tool(
    agent: Agent[SpecialistRagDeps, Any],
    *,
    allow_treatment: bool = False,
) -> None:
    if allow_treatment:

        @agent.tool
        def search_guidelines(
            ctx: RunContext[SpecialistRagDeps],
            query: str,
            disease_domains: list[DiseaseDomain],
            special_scenarios: list[SpecialScenario] | None = None,
            clinical_stages: list[ClinicalStage] | None = None,
        ) -> str:
            """检索全领域 ILD 诊断、治疗与干预、监测与随访及药学监护指南片段。

            Args:
                query: 检索问句，建议同时包含中英文核心医学术语。
                disease_domains: 必传非空列表；查通用标准或跨病种分类/药学监护传 ["通用ILD"]，查特定病种选对应领域。
                special_scenarios: 可选特殊情境过滤，非必要不叠加。
                clinical_stages: 可选阶段过滤；进入 Stage 3 用药指导时可按需传 ["治疗与干预"]、["监测与随访"] 或 ["支持照护与转诊"]。
            """
            return execute_guideline_search(
                ctx.deps, query=query, disease_domains=disease_domains, allowed_domains=_ALL_DISEASE_DOMAINS,
                special_scenarios=special_scenarios, clinical_stages=clinical_stages, allow_treatment=True,
                empty_domains_hint="disease_domains 不能为空，请至少指定 1 个领域，通用规范可选通用ILD。",
            )

    else:

        @agent.tool
        def search_guidelines(
            ctx: RunContext[SpecialistRagDeps],
            query: str,
            disease_domains: list[DiseaseDomain],
            special_scenarios: list[SpecialScenario] | None = None,
            clinical_stages: list[DiagnosticClinicalStage] | None = None,
        ) -> str:
            """检索全领域 ILD 多学科诊断标准、鉴别要点与检查规范指南片段。

            Args:
                query: 检索问句，建议同时包含中英文核心医学术语。
                disease_domains: 必传非空列表；查通用标准或跨病种分类传 ["通用ILD"]，查特定病种标准选对应领域。
                special_scenarios: 可选特殊情境过滤，非必要不叠加。
                clinical_stages: 可选诊断阶段过滤，非必要不叠加。
            """
            return execute_guideline_search(
                ctx.deps, query=query, disease_domains=disease_domains, allowed_domains=_ALL_DISEASE_DOMAINS,
                special_scenarios=special_scenarios, clinical_stages=clinical_stages, allow_treatment=False,
                empty_domains_hint="disease_domains 不能为空，请至少指定 1 个领域，通用规范可选通用ILD。",
            )


def validate_active_specialties(
    specialties: Sequence[str],
    active_set: set[str],
    *,
    field_label: str,
) -> None:
    inactive = sorted(set(specialties) - active_set)
    if inactive:
        raise ModelRetry(
            f"{field_label}包含本次未参会专科 {inactive}（当前参会专科：{sorted(active_set)}），"
            "请仅引用实际参会专科。"
        )


_validate_active_specialties = validate_active_specialties


def collect_board_fact_ids(state: SharedMDDState) -> set[str]:
    """汇总共享状态板上各参会专科已引用的全部合法事实、CT 观察及三维定量编号。"""
    fact_ids: set[str] = set()
    if state.ct_quant is not None:
        fact_ids.add(state.ct_quant.obs_id)
    for opinion in state.latest_opinions.values():
        fact_ids.update(collect_opinion_fact_ids(opinion))
    for rnd in state.arbitration_rounds:
        for resp in rnd.responses:
            fact_ids.update(resp.supporting_fact_ids)
    return fact_ids.difference(state.pending_facts)


_collect_board_fact_ids = collect_board_fact_ids


def _board_records(state: SharedMDDState, board_ids: set[str]) -> dict[str, str]:
    """按当前共享权限回填 T0 原文。待回报、未引用与已撤回的资料不在此列。"""
    return {fid: text for fid, text in state.source_facts.items() if fid in board_ids}


def specialty_choices(state: SharedMDDState):
    return reference_choices(
        "source_specialties", "supporting_specialties", "involved_specialties",
        "original_specialty", "resolved_by_specialty", choices=state.active_specialties,
    )


def recheck_materials(state: SharedMDDState) -> dict[str, str]:
    """可派发对象与各科实际能复核的材料保持一致。"""
    clinical = "只能核对本次提供的临床记录与化验。未记录不能推断未查。另调病历或新做检查属于后续安排。"
    materials = {
        "pulmonology": clinical,
        "rheumatology": clinical,
        "pathology": "仅能核对已回报的书面病理报告。原切片复阅和追加染色需另行安排。",
    }
    if state.has_hrct:
        scope = state.visual_review_scope or "本次载入的 CT 图像。"
        quant = "定量只可核对已有 Q1 清单中的值。" if state.ct_quant is not None else "本次无可核对的定量记录。"
        materials["radiology"] = (
            f"{scope}可追问形态和分布。{quant}无法新增径线、壁厚或比例测量。"
            "可描述相对范围，不提供自定百分比区间的目测分档。需要实测时列为后续安排。"
        )
    return {s: materials[s] for s in state.active_specialties if s in materials}


def radiology_query_error(state: SharedMDDState, query: TargetedQuery) -> str | None:
    """按本次材料检查影像与定量能力。"""
    if query.target_specialty != "radiology":
        return None
    if not state.has_hrct:
        return "当前病例缺失本次胸部 HRCT 影像，禁止向影像科派发影像复核请求。"
    if query.quantitative_only and state.ct_quant is None:
        return "没有可复核的定量记录。只询问能从图像核实的形态问题，另需测量时列为后续安排。"
    return None


def recheck_choices(state: SharedMDDState):
    return reference_choices("target_specialty", choices=recheck_materials(state))


def normalize_non_radiology_query(query: TargetedQuery) -> TargetedQuery:
    """非影像科核查请求确定性清空影像专属字段，避免冗余误填触发整轮重试。"""
    if query.target_specialty == "radiology":
        return query
    return query.model_copy(
        update={
            "clinical_hypothesis": None,
            "context_fact_ids": [],
            "quantitative_only": False,
            "required_ct_view": None,
        }
    )


def _raise_collected_retries(errors: Sequence[str]) -> None:
    unique = list(dict.fromkeys(e.strip() for e in errors if e and e.strip()))
    if unique:
        raise ModelRetry("；".join(unique))


def _allocate_unique_id(candidate: str, used: set[str], *, prefix: str, start_index: int) -> str:
    if candidate not in used:
        used.add(candidate)
        return candidate
    idx = max(1, start_index)
    while f"{prefix}{idx}" in used:
        idx += 1
    new_id = f"{prefix}{idx}"
    used.add(new_id)
    return new_id


def _align_and_validate_conflicts(
    previous: Sequence[ConflictRecord],
    current: Sequence[ConflictRecord],
    active_set: set[str],
) -> list[ConflictRecord]:
    errors: list[str] = []
    prev_by_id = {c.conflict_id: c for c in previous}
    by_id: dict[str, ConflictRecord] = {}
    aligned: list[ConflictRecord] = []
    for conflict in current:
        if conflict.conflict_id in by_id:
            errors.append(f"同一分歧只保留一条，编号不得重复：{conflict.conflict_id}")
            continue
        try:
            _validate_active_specialties(
                conflict.involved_specialties, active_set, field_label=f"分歧 {conflict.topic!r} "
            )
        except ModelRetry as exc:
            errors.append(exc.message)
        old = prev_by_id.get(conflict.conflict_id)
        if old is not None:
            # 程序直接锁定既有分歧的 topic 与 is_core，避免因措辞微调打回整轮仲裁。
            conflict = conflict.model_copy(update={
                "topic": old.topic, "is_core": old.is_core,
                "current_impact": conflict.current_impact or old.current_impact,
            })
        by_id[conflict.conflict_id] = conflict
        aligned.append(conflict)
    for old in previous:
        if old.conflict_id not in by_id:
            if old.resolved:
                # 历史已消解分歧若模型漏抄，由程序原样保底带回，避免无谓重试。
                by_id[old.conflict_id] = old
                aligned.append(old)
            else:
                errors.append(
                    f"禁止删减或更改未消解的既有分歧编号 {old.conflict_id}，请保留全部已有分歧并仅更新状态与依据"
                )
    if len({c.topic for c in aligned}) != len(aligned):
        errors.append("同一分歧只保留一条，编号与主题不得重复")
    _raise_collected_retries(errors)
    return aligned


def _serialize_opinions(state: SharedMDDState) -> dict[str, Any]:
    return {
        specialty: opinion.model_dump(exclude={"case_id", "specialty"}, exclude_defaults=True)
        for specialty, opinion in state.latest_opinions.items()
    }


def _serialize_gating_payload(state: SharedMDDState) -> dict[str, Any]:
    """精简裁决阶段输入，去掉重复快照与空字段，保留全部有效证据与溯源编号。"""
    assert state.merged_evidence is not None
    compact_opinions: dict[str, Any] = {}
    for specialty, opinion in state.latest_opinions.items():
        dumped = opinion.model_dump(
            exclude={
                "case_id",
                "specialty",
                "cross_specialty_queries",
                "evidence_gaps",
            },
            exclude_none=True,
        )
        compact_opinions[specialty] = {
            k: v for k, v in dumped.items() if v != [] and v != ""
        }

    recheck_responses: list[dict[str, Any]] = []
    for rnd in state.arbitration_rounds:
        query_map = {q.query_id: q for q in rnd.dispatched_queries}
        for resp in rnd.responses:
            entry: dict[str, Any] = {
                "round": rnd.round_index,
                "query_id": resp.query_id,
                "target_specialty": resp.target_specialty,
            }
            query = query_map.get(resp.query_id)
            if query is not None:
                entry["question"] = query.question
            entry["status"] = resp.status
            entry["answer"] = resp.answer
            if resp.supporting_fact_ids:
                entry["supporting_fact_ids"] = list(resp.supporting_fact_ids)
            if resp.cited_chunk_ids:
                entry["cited_chunk_ids"] = list(resp.cited_chunk_ids)
            recheck_responses.append(entry)

    payload: dict[str, Any] = {
        "case_id": state.case_id,
        "active_specialties": list(state.active_specialties),
        "has_hrct": state.has_hrct,
        "base_anchors": state.base_anchors.model_dump(exclude_none=True),
        "source_facts": _board_records(state, collect_board_fact_ids(state)),
        "latest_opinions": compact_opinions,
        "merged_evidence": state.merged_evidence.model_dump(exclude_none=True),
    }
    if state.revision and state.revision.plan.dependencies:
        # 只隐藏暂定病因及其排序，不移除病变、冲突、安全限制或原有意见。
        payload["merged_evidence"].pop("working_diagnosis", None)
    if state.ct_availability:
        payload["ct_availability"] = state.ct_availability
    if state.pending_facts:
        payload["pending_facts"] = state.pending_facts
    if recheck_responses:
        payload["recheck_responses"] = recheck_responses
    if not state.merged_evidence.updated_conflicts and state.conflicts:
        payload["conflicts"] = [c.model_dump(exclude_none=True) for c in state.conflicts]
    if state.ct_quant is not None:
        payload["ct_quant_summary"] = format_quant_for_prompt(state.ct_quant)
    return payload


def reassessment_queries(
    query: TargetedQuery, reply: QueryResponse, used: set[str],
) -> list[TargetedQuery]:
    """仅转交有实际依据的答复。已有核实结果可直接交给新增的依赖科室。"""
    if reply.status not in ("confirmed", "excluded") or not reply.supporting_fact_ids:
        return []
    result = []
    for spec in dict.fromkeys(query.reassess_by):
        key = f"{query.query_id}.{spec}"
        while key in used:
            key += ".review"
        used.add(key)
        result.append(TargetedQuery(
            query_id=key, target_specialty=spec, source_specialties=[query.target_specialty],
            question="这项核实结果是否改变本科原判断？复议受影响的候选、理由、待核问题及署名。保留异议时说明依据。",
            objective_context=json.dumps({
                "来源问题": query.query_id, "核查内容": query.question, "结论": reply.status,
                "答复": reply.answer, "依据": reply.supporting_fact_ids,
            }, ensure_ascii=False),
        ))
    return result


def run_chair_arbitration(
    state: SharedMDDState,
    *,
    age: str | None = None,
    model: Model | None = None,
    config: LLMConfig | LLMParams | None = None,
    retriever: GuidelineRetriever | None = None,
    max_steps: int | None = None,
    on_progress: ProgressCallback | None = None,
) -> ChairArbitrationRunResult:
    """执行单轮团队仲裁：核销可当场回答的跨科问题，或派发去偏置定向核查。"""
    with managed_specialist_model("chair", model, config) as (
        resolved_model,
        params,
    ):
        effective_max_steps = resolve_effective_max_steps("chair", params, max_steps)
        next_round = state.current_round + 1
        can_dispatch = next_round <= state.max_rounds
        active_set = set(state.active_specialties)

        board_ids = collect_board_fact_ids(state)
        clinical_ids = {fid for fid in board_ids if not fid.startswith("CT") and fid != "Q1"}
        agent: Agent[SpecialistRagDeps, ChairArbitrationPlan] = Agent(
            model=resolved_model,
            deps_type=SpecialistRagDeps,
            output_type=ChairArbitrationPlan,
            capabilities=[
                fact_choices(board_ids),
                recheck_choices(state),
                specialty_choices(state),
                reference_choices("context_fact_ids", choices=clinical_ids),
            ],
            system_prompt=_load_chair_prompt("arbitration.md", "rag_tool.md"),
            retries=params.max_retries,
        )
        _register_chair_rag_tool(agent)

        @agent.output_validator
        def _validate_plan(
            ctx: RunContext[SpecialistRagDeps],
            plan: ChairArbitrationPlan,
        ) -> ChairArbitrationPlan:
            del ctx
            errors: list[str] = []
            if not can_dispatch and plan.dispatched_queries:
                errors.append(
                    "当前已无剩余可派发复核轮次，请清空 dispatched_queries 并将未消解分歧保留在 conflicts 中。"
                )
            previous = [q for rnd in state.arbitration_rounds for q in rnd.dispatched_queries]
            seen_ids = set(board_ids).union(q.query_id for q in previous)
            answered = [
                (q, r) for rnd in reversed(state.arbitration_rounds)
                for q in rnd.dispatched_queries for r in rnd.responses
                if q.query_id == r.query_id and q.target_specialty == r.target_specialty
            ]
            cleaned_queries: list[TargetedQuery] = []
            targets = [q for request in plan.dispatched_queries for q in request.individual_queries()]
            for idx, query in enumerate(targets, start=1):
                if query.reassess_by and (
                    query.target_specialty not in ("radiology", "pathology")
                    or set(query.reassess_by) - active_set
                ):
                    errors.append("仅能把影像或病理的实际答复交给参会的相关临床专科复议。")
                qid = _allocate_unique_id(query.query_id, seen_ids, prefix="Q", start_index=idx)
                query = query.model_copy(update={"query_id": qid})
                if query.target_specialty not in active_set:
                    errors.append(
                        f"目标专科 {query.target_specialty!r} 本次未参会（当前参会专科：{sorted(active_set)}），禁止向其派发核查。"
                    )
                if error := radiology_query_error(state, query):
                    errors.append(error)
                try:
                    _validate_active_specialties(
                        query.source_specialties,
                        active_set,
                        field_label=f"核查请求 {query.query_id} 的 source_specialties ",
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
                            errors.append("请去除他科判断、置信度或要求改判的措辞，保留独立核查问题")
                            break
                    if query.clinical_hypothesis and not query.context_fact_ids:
                        errors.append("请为影像复核的鉴别假设提供相关临床事实编号")
                    # 影像复核背景后续由工作流按 context_fact_ids 确定性回填，直接清空模型草填内容。
                    query = query.model_copy(update={"objective_context": ""})
                else:
                    query = normalize_non_radiology_query(query)
                match = next(((old, r) for old, r in answered if query.can_reuse(old, r)), None)
                if match:
                    old, reply = match
                    extra = [s for s in query.reassess_by if s not in old.reassess_by]
                    for feedback in reassessment_queries(old.model_copy(update={"reassess_by": extra}), reply, seen_ids):
                        if not any(q.identity() == feedback.identity() for q in [*previous, *cleaned_queries]):
                            cleaned_queries.append(feedback)
                    continue
                same = next((q for q in cleaned_queries if q.identity() == query.identity()), None)
                if same:
                    same.reassess_by = list(dict.fromkeys([*same.reassess_by, *query.reassess_by]))
                    same.source_specialties = list(dict.fromkeys([*same.source_specialties, *query.source_specialties]))
                    if query.intent == "verify_conflict":
                        same.intent = query.intent
                else:
                    cleaned_queries.append(query)
            if (plan.identified_conflicts or any(q.intent == "verify_conflict" for q in cleaned_queries)) and not plan.conflicts:
                errors.append("已识别分歧或派发冲突复核，必须在分歧清单中登记，不能仅写摘要")
            aligned_conflicts: list[ConflictRecord] = []
            try:
                aligned_conflicts = _align_and_validate_conflicts(
                    state.conflicts, plan.conflicts, active_set
                )
            except ModelRetry as exc:
                errors.append(exc.message)
            _raise_collected_retries(errors)
            return plan.model_copy(
                update={
                    "conflicts": aligned_conflicts,
                    "dispatched_queries": cleaned_queries,
                }
            )

        board_payload: dict[str, Any] = {
            "case_id": state.case_id,
            "next_round": next_round,
            "max_rounds": state.max_rounds,
            "can_dispatch_queries": can_dispatch,
            "recheck_materials": recheck_materials(state),
            "active_specialties": list(state.active_specialties),
            "has_hrct": state.has_hrct,
            "base_anchors": state.base_anchors.model_dump(exclude_none=True),
            "source_facts": _board_records(state, board_ids),
            "pending_facts": state.pending_facts,
            "latest_opinions": _serialize_opinions(state),
            "prior_rounds": [
                r.model_dump(include={"dispatched_queries","responses"}, exclude_defaults=True) for r in state.arbitration_rounds
            ],
            "current_conflicts": [c.model_dump() for c in state.conflicts],
        }
        if state.ct_quant is not None:
            board_payload["ct_quant_summary"] = format_quant_for_prompt(state.ct_quant)
        user_prompt = json.dumps(board_payload, ensure_ascii=False, separators=(",", ":"))
        population_group = infer_population_group(age if age is not None else state.base_anchors.age)

        cm = nullcontext(retriever) if retriever is not None else RagFlowRetriever()
        with cm as active_retriever:
            deps = SpecialistRagDeps(
                retriever=active_retriever,
                population_group=population_group,
            )
            run_result = run_agent_sync(
                agent,
                user_prompt,
                deps=deps,
                model_settings=params.model_settings(),
                usage_limits=UsageLimits(request_limit=effective_max_steps),
                on_progress=on_progress,
                label=f"chair:arbitration:R{next_round}",
            )

    return ChairArbitrationRunResult(
        plan=run_result.output,
        retrieval_trace=list(deps.retrieval_trace),
    )


def run_evidence_merge(
    state: SharedMDDState,
    *,
    pattern: HRCTPatternSynthesis | None = None,
    model: Model | None = None,
    config: LLMConfig | LLMParams | None = None,
    max_steps: int | None = None,
    on_progress: ProgressCallback | None = None,
) -> EvidenceMergeRunResult:
    """在共享板层全局合并各科结构化证据，核销假缺失并锁定真缺失。"""
    with managed_specialist_model("chair", model, config) as (
        resolved_model,
        params,
    ):
        effective_max_steps = resolve_effective_max_steps("chair", params, max_steps)
        active_set = set(state.active_specialties)

        board_ids = collect_board_fact_ids(state)
        draft_type, instructions, extra = _protocol(state, final=False)
        agent = Agent(
            model=resolved_model,
            output_type=draft_type,
            capabilities=_protocol_choices(state, board_ids),
            system_prompt=instructions,
            retries=params.max_retries,
        )

        @agent.output_validator
        def _validate_merged(merged: EvidenceMergeDraft) -> EvidenceMergeRunResult:
            merged, review = _verify_protocol(state, merged)
            errors: list[str] = []
            citations = {c.chunk_id: c for op in state.latest_opinions.values() for c in op.cited_guidelines}
            for label, working in (("肺部病变", merged.established_phenotype), ("主要病因", merged.working_diagnosis)):
                if working is None:
                    continue
                validate_patient_description(state.base_anchors.sex, working.rationale, *working.limiting_points)
                working.cited_guidelines = [citations[c.chunk_id] for c in working.cited_guidelines if c.chunk_id in citations]
                validate_fact_ids(working.supporting_fact_ids, board_ids, context_label="共享状态板")
                _validate_active_specialties(working.supporting_specialties, active_set, field_label=label)
            for fg in merged.resolved_false_gaps:
                try:
                    _validate_active_specialties(
                        [fg.original_specialty, fg.resolved_by_specialty],
                        active_set,
                        field_label=f"假缺失核销 {fg.item!r} ",
                    )
                except ModelRetry as exc:
                    errors.append(exc.message)
            # 同一送检原文只能进入在途清单，不能同时成为待安排项目。
            tracked = {text.strip() for text in state.pending_facts.values()}
            aligned_true = [
                g.model_copy(update={"is_pending": False})
                for g in merged.true_gaps if g.item.strip() not in tracked
            ]
            for gap in aligned_true:
                try:
                    _validate_active_specialties(
                        gap.source_specialties,
                        active_set,
                        field_label=f"证据缺口 {gap.item!r} 的 source_specialties ",
                    )
                except ModelRetry as exc:
                    errors.append(exc.message)
            aligned_conflicts: list[ConflictRecord] = []
            try:
                aligned_conflicts = _align_and_validate_conflicts(
                    state.conflicts, merged.updated_conflicts, active_set
                )
            except ModelRetry as exc:
                errors.append(exc.message)
            _raise_collected_retries(errors)
            merged.updated_conflicts = aligned_conflicts
            merged.true_gaps = aligned_true
            if not state.has_hrct:
                merged.working_pattern = None
            merged.align_pattern(pattern)
            summary = MergedEvidenceSummary(
                **merged.model_dump(exclude={"updates", "attributions", "resolutions"}),
                pending_gaps=[
                    GlobalEvidenceGap(item=text, is_pending=True, reason_needed="追踪已送检结果。")
                    for text in state.pending_facts.values()
                ],
            )

            return EvidenceMergeRunResult(merged=summary, **review)

        merge_payload: dict[str, Any] = {
            **extra,
            "case_id": state.case_id,
            "active_specialties": list(state.active_specialties),
            "has_hrct": state.has_hrct,
            "base_anchors": state.base_anchors.model_dump(exclude_none=True),
            "source_facts": _board_records(state, board_ids),
            "pending_facts": state.pending_facts,
            "latest_opinions": _serialize_opinions(state),
            "arbitration_rounds": [
                r.model_dump(include={"dispatched_queries","responses"}, exclude_defaults=True) for r in state.arbitration_rounds
            ],
            "conflicts": [c.model_dump() for c in state.conflicts],
        }
        if state.process_review is not None:
            for record, row in zip(state.arbitration_rounds, merge_payload["arbitration_rounds"]):
                row["round"] = record.round_index
        if state.ct_availability:
            merge_payload["ct_availability"] = state.ct_availability
        if state.ct_quant is not None:
            merge_payload["ct_quant_summary"] = format_quant_for_prompt(state.ct_quant)
        if pattern and "clinical_summary" in merge_payload["latest_opinions"].get("radiology", {}):
            merge_payload["radiology_pattern"] = pattern.model_dump(exclude_defaults=True)
        user_prompt = json.dumps(merge_payload, ensure_ascii=False, separators=(",", ":"))
        run_result = run_agent_sync(
            agent,
            user_prompt,
            model_settings=params.model_settings(),
            usage_limits=UsageLimits(request_limit=effective_max_steps),
            on_progress=on_progress,
            label="chair:evidence_merge",
            validated_type=EvidenceMergeRunResult,
        )
    return run_result.output


def run_baseline_gating(
    state: SharedMDDState,
    *,
    call_label: str = "chair:evidence_gating",
    review_input: ReviewInput | None = None,
    age: str | None = None,
    prior_retrieval_traces: Sequence[RetrievalResult] = (),
    model: Model | None = None,
    config: LLMConfig | LLMParams | None = None,
    retriever: GuidelineRetriever | None = None,
    max_steps: int | None = None,
    on_progress: ProgressCallback | None = None,
) -> BaselineGatingRunResult:
    """主持人按当前证据独立终判，四组沿用同一临床边界。"""
    if state.merged_evidence is None:
        raise ValueError("执行决策深度裁决前必须先完成全局证据合并（merged_evidence 不能为空）")

    with managed_specialist_model("chair", model, config) as (
        resolved_model,
        params,
    ):
        effective_max_steps = resolve_effective_max_steps("chair", params, max_steps)
        active_set = set(state.active_specialties)
        board_fact_ids = collect_board_fact_ids(state)

        result_type, instructions, extra = _protocol(state, final=True)
        if review_input is not None:
            result_type = FinalDraft
            instructions += "\n\n" + _load_chair_prompt("ratify.md")
            extra = for_chair(state, review_input)
        agent = Agent(
            model=resolved_model,
            deps_type=SpecialistRagDeps,
            output_type=result_type,
            capabilities=_protocol_choices(state, board_fact_ids),
            system_prompt=instructions,
            retries=params.max_retries,
        )
        _register_chair_rag_tool(agent, allow_treatment=True)

        @agent.output_validator
        def _validate_decision(
            ctx: RunContext[SpecialistRagDeps],
            output: GatingDraft,
        ) -> BaselineGatingRunResult:
            output, review = _verify_protocol(state, output)
            if review_input is not None:
                assert isinstance(output, FinalDraft)
                check_answers(review_input, output.answers)
                review["answers"] = output.answers
            # Stage 1 的首选候选仍是待排方向。保留次序与全部证据，由阶段决定其临床定位。
            if output.final_stage == 1:
                output.conclusions = [
                    c.model_copy(update={"priority": "secondary"}) for c in output.conclusions
                ]
            try:
                decision = GatingDecision(**output.model_dump(exclude={"updates", "attributions", "resolutions", "answers"}))
            except ValidationError as exc:
                raise ModelRetry(str(exc)) from exc
            errors: list[str] = []
            all_traces = [*applicable_prior, *ctx.deps.retrieval_trace]
            chunks = collect_valid_chunks_by_id(all_traces)

            def _align_citations(citations: Sequence[GuidelineCitation]) -> list[GuidelineCitation]:
                try:
                    return validate_guideline_citation_items(citations, all_traces)
                except ModelRetry as exc:
                    errors.append(exc.message)
                    return list(citations)

            aligned_stage_citations = _align_citations(decision.stage_cited_guidelines)
            aligned_conclusions = []
            for item in decision.conclusions:
                validate_patient_description(state.base_anchors.sex, item.rationale, *item.limiting_points)
                item_citations = _align_citations(item.cited_guidelines)
                try:
                    validate_active_specialties(
                        item.supporting_specialties,
                        active_set,
                        field_label=f"诊断结论 {item.diagnosis!r} 的 supporting_specialties ",
                    )
                except ModelRetry as exc:
                    errors.append(exc.message)
                try:
                    validate_fact_ids(
                        item.supporting_fact_ids,
                        board_fact_ids,
                        context_label="共享状态板",
                    )
                except ModelRetry as exc:
                    errors.append(exc.message)
                aligned_conclusions.append(item.model_copy(update={"cited_guidelines": item_citations}))

            tracked = set(state.pending_facts.values())
            aligned_workups = [
                workup.model_copy(update={
                    "item": workup_name(workup.item, is_pending=workup.item in tracked),
                    "cited_guidelines": _align_citations(workup.cited_guidelines),
                })
                for workup in decision.recommended_workups
            ]

            aligned_treatment = decision.treatment_guidance
            if aligned_treatment is not None:
                tx_citations = _align_citations(aligned_treatment.cited_guidelines)
                aligned_treatment = aligned_treatment.model_copy(
                    update={"cited_guidelines": tx_citations}
                )

            if decision.final_stage == 3:
                latest_conflicts = {c.conflict_id: c for c in state.conflicts}
                assert state.merged_evidence is not None
                for c in state.merged_evidence.updated_conflicts:
                    latest_conflicts[c.conflict_id] = c
                if any(c.is_core and not c.resolved for c in latest_conflicts.values()):
                    errors.append("尚有核心诊断分歧未解决，请依据现有证据重新判断决策深度")
                if aligned_treatment is not None:
                    existing_tx_ids = {c.chunk_id for c in aligned_treatment.cited_guidelines}
                    appended_tx_citations = list(aligned_treatment.cited_guidelines)
                    for medication in aligned_treatment.medications:
                        try:
                            validate_fact_ids(
                                medication.supporting_fact_ids,
                                board_fact_ids,
                                context_label="共享状态板",
                            )
                        except ModelRetry as exc:
                            errors.append(exc.message)
                        if medication.scope == "individualized":
                            if state.merged_evidence.safety_holds:
                                errors.append("尚有启动治疗前须核实的安全条件，请给出参考方案或说明暂缓原因。")
                            if not any(
                                fid in state.source_facts and not fid.startswith("B")
                                for fid in medication.supporting_fact_ids
                            ):
                                errors.append("个体化用药还需要已核实的患者临床安全依据。")
                        chunk = chunks.get(medication.chunk_id)
                        if chunk is None:
                            errors.append(
                                f"用药方案 {medication.drug!r} 引用了未实际检索返回过的 chunk_id: {medication.chunk_id!r}"
                            )
                            continue
                        if "治疗与干预" not in chunk.meta.clinical_stages:
                            errors.append(
                                f"具体用药 {medication.drug!r} 必须引用包含治疗与干预阶段的指南（当前 {medication.chunk_id!r}）"
                            )
                            continue
                        if medication.chunk_id not in existing_tx_ids:
                            existing_tx_ids.add(medication.chunk_id)
                            appended_tx_citations.append(
                                GuidelineCitation(
                                    chunk_id=chunk.chunk_id,
                                    document_name=chunk.document_name,
                                    key_point=(
                                        medication.dose_excerpt
                                        or f"{medication.drug} {medication.dose} {medication.frequency}（{medication.route}）"
                                    ),
                                )
                            )
                    aligned_treatment = aligned_treatment.model_copy(
                        update={"cited_guidelines": appended_tx_citations}
                    )

            _raise_collected_retries(errors)
            if aligned_treatment and state.merged_evidence.safety_holds:
                conditions = "、".join(state.merged_evidence.safety_holds)
                aligned_treatment = aligned_treatment.model_copy(update={
                    "pre_treatment_safety": f"{aligned_treatment.pre_treatment_safety}\n启动治疗前需核实{conditions}。"
                })
            validated = decision.model_copy(
                update={
                    "stage_cited_guidelines": aligned_stage_citations,
                    "conclusions": aligned_conclusions,
                    "recommended_workups": aligned_workups,
                    "treatment_guidance": aligned_treatment,
                }
            )

            if review_input is not None:
                return ReviewedGatingRunResult(decision=validated, **review)
            return BaselineGatingRunResult(decision=validated, **review)

        gating_payload = {**_serialize_gating_payload(state), **extra}
        user_prompt = json.dumps(gating_payload, ensure_ascii=False, separators=(",", ":"))
        population_group = infer_population_group(age if age is not None else state.base_anchors.age)
        applicable_prior = []
        if population_group:
            policy = RetrievalFilter(population_group=population_group, allow_treatment_stages=True)
            for trace in prior_retrieval_traces:
                eligible = [c for c in trace.chunks if select_documents([c.meta], policy)]
                if eligible:
                    applicable_prior.append(trace.model_copy(update={"chunks": eligible}))

        cm = nullcontext(retriever) if retriever is not None else RagFlowRetriever()
        with cm as active_retriever:
            deps = SpecialistRagDeps(
                retriever=active_retriever,
                population_group=population_group,
            )
            run_result = run_agent_sync(
                agent,
                user_prompt,
                deps=deps,
                model_settings=params.model_settings(),
                usage_limits=UsageLimits(request_limit=effective_max_steps),
                on_progress=on_progress,
                label=call_label,
                validated_type=ReviewedGatingRunResult if review_input is not None else BaselineGatingRunResult,
            )

    return run_result.output.model_copy(
        update={"retrieval_trace": list(deps.retrieval_trace)}
    )
