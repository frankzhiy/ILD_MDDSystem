"""机制 C：团队级诊断与安全解耦分桶 + 最坏情况决策不变性门控。"""

from __future__ import annotations

from collections.abc import Sequence
import json
from pathlib import Path
import re

from pydantic import BaseModel, Field
from pydantic_ai import Agent, ModelRetry, UsageLimits
from pydantic_ai.models import Model

from agents.specialist_runtime import GuidelineRetriever, managed_specialist_model
from configs.llm_config import LLMConfig, LLMParams
from llm.client import ProgressCallback, run_agent_sync
from mdd_orchestrator.boundary_probe import (
    build_anchor_free_evidence_snapshot,
    run_boundary_probe,
    run_boundary_probes_batch,
    states_differ,
)
from mdd_orchestrator.chair import (
    GatingConstraints,
    _allocate_unique_id,
    _raise_collected_retries,
    synthesize_gating_decision,
)
from schemas.mdd_state import (
    DecisionStage,
    GapFlipProbeRecord,
    GatingAuditResult,
    GatingDecision,
    PartitionedGapItem,
    SharedMDDState,
)
from tools.ragflow.retrieve import RetrievalResult

_PROMPT_PATH = Path(__file__).resolve().parent / "prompts" / "mechanism_c_partition.md"
_MAX_DIAGNOSTIC_GAPS = 6
_REJECT_EXISTING_POSITIVE_RE = re.compile(
    r"假阳性|复核转阴|转阴|误记|误判|查体否定|否定.{0,8}(?:皮损|皮疹|体征|抗体|阳)"
)


class GapPartitionDraft(BaseModel):
    """缺口效用解耦分桶的结构化输出。"""

    items: list[PartitionedGapItem] = Field(default_factory=list)


class MechanismCGatingRunResult(BaseModel):
    """机制 C 门控裁决产出、检索留痕与完整审计记录。"""

    decision: GatingDecision
    retrieval_trace: list[RetrievalResult] = Field(default_factory=list)
    audit: GatingAuditResult


_UNCORROBORATED_POSITIVE_HINT_RE = re.compile(
    r"单一方法|第二方法|假阳性|缺乏肺外|无肺外|未复核|方法学确认|孤立阳性|低滴度|单次阳性|复采复查|免疫沉淀"
)


def _has_downgraded_clinical_pivot(state: SharedMDDState) -> bool:
    fr = state.falsification_result
    if fr is None:
        return False
    if fr.downgraded_pivots:
        return True
    return any(
        p.evidence.modality in ("clinical_lab", "clinical_history")
        and p.reliability_after is not None
        and p.reliability_after < 0.70
        for p in fr.pivots
    )


def determine_locked_stage(
    *,
    anchor_stable: bool,
    has_moderate_or_strong_candidate: bool,
    has_unresolved_core_conflict: bool,
    minimal_flipping_set: Sequence[str],
    has_mechanism_b_revision: bool = False,
) -> tuple[DecisionStage, str]:
    """根据客观门控状态确定性锁死 Stage 1 / 2 / 3（Pauker–Kassirer 三区映射）。"""
    if not anchor_stable or not has_moderate_or_strong_candidate:
        return (
            1,
            "现有客观证据尚不足以稳定锚定至少具备中等支持的主候选方向，锁定 Stage 1 并仅输出最小必要基线补查。",
        )
    if has_unresolved_core_conflict:
        reason = (
            "机制 B 对比证伪与折扣融合触发了核心诊断轴修订指令且尚待确认，依据安全边界锁定 Stage 2。"
            if has_mechanism_b_revision
            else "当前仍存在未消解的核心诊断分歧，依据安全边界锁定 Stage 2。"
        )
        return (2, reason)
    if minimal_flipping_set:
        items_str = "、".join(minimal_flipping_set)
        return (
            2,
            f"最坏情况边界探测检出可翻转主诊断或核心影像模式的最小翻转集（{items_str}），锁定 Stage 2 并仅围绕该集合精简核心检查。",
        )
    return (
        3,
        "主诊断方向锚定稳固且无未解核心分歧，诊断候选缺口的单项与联合最坏情况代入均未翻转主诊断或核心影像模式，"
        "锁定 Stage 3 并将治疗前置安全与合并症排查移交 Stage 3 治疗方案处理。",
    )


def _has_moderate_or_strong_candidate(state: SharedMDDState) -> bool:
    for opinion in state.latest_opinions.values():
        for diff in opinion.differential_diagnoses:
            if diff.support_strength in ("strong", "moderate"):
                return True
    return False


def _has_unresolved_core_conflict(state: SharedMDDState) -> bool:
    assert state.merged_evidence is not None
    latest_by_id = {c.conflict_id: c for c in state.conflicts}
    for c in state.merged_evidence.updated_conflicts:
        latest_by_id[c.conflict_id] = c
    if any(c.is_core and not c.resolved for c in latest_by_id.values()):
        return True
    if state.falsification_result is not None and any(
        f.revised for f in state.falsification_result.fusion_records
    ):
        return True
    return False


def _allows_uncorroborated_positive_verification(
    item: PartitionedGapItem,
    raw_gap_map: dict[str, dict[str, object]],
    *,
    has_downgraded_clinical: bool,
) -> bool:
    """仅当既有阳性缺乏多维佐证且专科或机制 B 明确提示须方法学确认时，允许进入诊断缺口评估。"""
    if has_downgraded_clinical:
        return True
    candidate_texts = [item.item, item.rationale]
    for src in item.source_items:
        raw = raw_gap_map.get(src)
        if raw is not None:
            candidate_texts.append(str(raw.get("item", "")))
            candidate_texts.append(str(raw.get("reason_needed", "")))
    return any(_UNCORROBORATED_POSITIVE_HINT_RE.search(t) for t in candidate_texts if t)


def _partition_gaps(
    state: SharedMDDState,
    *,
    resolved_model: Model,
    params: LLMParams,
    on_progress: ProgressCallback | None = None,
) -> list[PartitionedGapItem]:
    assert state.merged_evidence is not None
    raw_gaps = [
        *[
            {"item": g.item, "is_pending": False, "reason_needed": g.reason_needed}
            for g in state.merged_evidence.true_gaps
        ],
        *[
            {"item": g.item, "is_pending": True, "reason_needed": g.reason_needed}
            for g in state.merged_evidence.pending_gaps
        ],
    ]
    if not raw_gaps:
        return []

    raw_items = [g["item"] for g in raw_gaps]
    raw_gap_map = {str(g["item"]): g for g in raw_gaps}
    has_downgraded_clinical = _has_downgraded_clinical_pivot(state)
    payload = {
        "case_id": state.case_id,
        "max_diagnostic_gaps": _MAX_DIAGNOSTIC_GAPS,
        "has_downgraded_clinical_pivot": has_downgraded_clinical,
        "confirmed_key_findings": state.merged_evidence.confirmed_key_findings,
        "latest_opinions_summary": {
            spec: {
                "summary": op.clinical_summary,
                "top_differentials": [
                    {"diagnosis": d.diagnosis, "strength": d.support_strength}
                    for d in op.differential_diagnoses[:3]
                ],
            }
            for spec, op in state.latest_opinions.items()
        },
        "raw_gaps": raw_gaps,
    }
    part_params = params.model_copy(update={"reasoning_effort": "low"})
    agent: Agent[None, GapPartitionDraft] = Agent(
        model=resolved_model,
        output_type=GapPartitionDraft,
        system_prompt=_PROMPT_PATH.read_text(encoding="utf-8").strip(),
        retries=part_params.max_retries,
    )

    @agent.output_validator
    def _validate_partition(draft: GapPartitionDraft) -> GapPartitionDraft:
        errors: list[str] = []
        seen_ids: set[str] = set()
        aligned_items: list[PartitionedGapItem] = []
        diag_count = 0
        for idx, item in enumerate(draft.items, start=1):
            gid = _allocate_unique_id(item.gap_id, seen_ids, prefix="G", start_index=idx)
            if item.bucket == "diagnostic":
                diag_count += 1
                if not item.worst_case_hypothesis or not item.worst_case_hypothesis.strip():
                    errors.append(
                        f"诊断候选缺口 {item.item!r} 必须填写 worst_case_hypothesis 最不利临床合理结果。"
                    )
                elif _REJECT_EXISTING_POSITIVE_RE.search(item.worst_case_hypothesis) and not _allows_uncorroborated_positive_verification(
                    item,
                    raw_gap_map,
                    has_downgraded_clinical=has_downgraded_clinical,
                ):
                    errors.append(
                        f"诊断候选缺口 {item.item!r} 的 worst_case_hypothesis 试图否定病历已客观回报的阳性结果；"
                        "对于具备多维佐证或未显式标记方法学复核疑问的既有阳性结果，禁止构造假阳性/转阴假设，请将该类质控复核项归入 auxiliary 分桶。"
                    )
                aligned_items.append(item.model_copy(update={"gap_id": gid}))
            else:
                aligned_items.append(
                    item.model_copy(update={"gap_id": gid, "worst_case_hypothesis": None})
                )
        if diag_count > _MAX_DIAGNOSTIC_GAPS:
            errors.append(
                f"diagnostic 分桶最多保留 {_MAX_DIAGNOSTIC_GAPS} 项，请归并同类诊断目标或将非核心项移入对应分桶。"
            )
        if not aligned_items and raw_items:
            errors.append("输入存在全局缺口，分桶结果不得为空。")
        _raise_collected_retries(errors)
        return draft.model_copy(update={"items": aligned_items})

    run_result = run_agent_sync(
        agent,
        json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
        model_settings=part_params.model_settings(),
        usage_limits=UsageLimits(request_limit=max(2, part_params.max_retries + 2)),
        on_progress=on_progress,
        label="chair:mechanism_c:partition",
    )
    return list(run_result.output.items)


def run_mechanism_c_gating(
    state: SharedMDDState,
    *,
    age: str | None = None,
    prior_retrieval_traces: Sequence[RetrievalResult] = (),
    model: Model | None = None,
    config: LLMConfig | LLMParams | None = None,
    retriever: GuidelineRetriever | None = None,
    max_steps: int | None = None,
    on_progress: ProgressCallback | None = None,
) -> MechanismCGatingRunResult:
    """执行机制 C：解耦分桶 -> 一阶/联合最坏情况边界探测 -> 确定性锁死 Stage -> 受约束成文。"""
    if state.merged_evidence is None:
        raise ValueError("执行机制 C 门控前必须先完成全局证据合并（merged_evidence 不能为空）")

    with managed_specialist_model("chair", model, config) as (
        resolved_model,
        params,
    ):
        partitioned = _partition_gaps(
            state,
            resolved_model=resolved_model,
            params=params,
            on_progress=on_progress,
        )
        diagnostic_gaps = [g for g in partitioned if g.bucket == "diagnostic"]
        safety_handoff_gaps = [g.item for g in partitioned if g.bucket == "treatment_safety"]

        snapshot = build_anchor_free_evidence_snapshot(state)
        baseline_state = run_boundary_probe(
            snapshot,
            perturbation_kind="baseline",
            perturbation_description="无扰动基线：仅依据当前客观证据快照判定慢性/主要 ILD 病因归属及锚定稳定性。",
            model=resolved_model,
            config=params,
            label="chair:mechanism_c:probe_baseline",
            on_progress=on_progress,
        )
        probes_used = 1

        probe_records: list[GapFlipProbeRecord] = []
        minimal_flipping_set: list[str] = []
        if diagnostic_gaps:
            perturbations = [
                (
                    "inject_worst_case",
                    f"假设以下缺失项已回报且结果为最不利情况：「{gap.item}」= {gap.worst_case_hypothesis}。"
                    + (
                        "判断该单一客观结果是否足以取代或改写慢性/主要 ILD 病因归属，或翻转核心 HRCT 影像模式以改变临床归类路径（而非作为并存合并症或加重诱因叠加）。"
                        if state.has_hrct
                        else "判断该单一客观结果是否足以取代或改写慢性/主要 ILD 病因归属（而非作为并存合并症或加重诱因叠加）。"
                    ),
                    f"chair:mechanism_c:probe_{gap.gap_id}",
                )
                for gap in diagnostic_gaps
            ]
            perturbed_states = run_boundary_probes_batch(
                snapshot,
                perturbations,
                model=model,
                config=config,
                on_progress=on_progress,
            )
            probes_used += len(perturbed_states)

            for gap, p_state in zip(diagnostic_gaps, perturbed_states):
                flipped_axes = states_differ(
                    baseline_state,
                    p_state,
                    check_pattern=state.has_hrct,
                    check_etiology=True,
                    semantic_check=True,
                    model=resolved_model,
                    config=params,
                    on_progress=on_progress,
                )
                is_flipped = bool(flipped_axes)
                probe_records.append(
                    GapFlipProbeRecord(
                        gap_id=gap.gap_id,
                        item=gap.item,
                        worst_case_hypothesis=gap.worst_case_hypothesis or "",
                        flipped=is_flipped,
                        baseline_etiology=baseline_state.primary_etiology,
                        perturbed_etiology=p_state.primary_etiology,
                        baseline_pattern=baseline_state.imaging_pattern or "",
                        perturbed_pattern=p_state.imaging_pattern or "",
                        flipped_axes=list(flipped_axes),
                        rationale=p_state.rationale,
                    )
                )
                if is_flipped:
                    minimal_flipping_set.append(gap.item)

        joint_checked = False
        joint_flipped = False
        if diagnostic_gaps and not minimal_flipping_set:
            joint_checked = True
            joint_desc = "联合最坏情况假设，以下全部缺失项同时回报最不利结果：" + "；".join(
                f"「{g.item}」={g.worst_case_hypothesis}" for g in diagnostic_gaps
            )
            joint_state = run_boundary_probe(
                snapshot,
                perturbation_kind="inject_worst_case",
                perturbation_description=joint_desc,
                model=resolved_model,
                config=params,
                label="chair:mechanism_c:probe_joint",
                on_progress=on_progress,
            )
            probes_used += 1
            if states_differ(
                baseline_state,
                joint_state,
                check_pattern=state.has_hrct,
                check_etiology=True,
                semantic_check=True,
                model=resolved_model,
                config=params,
                on_progress=on_progress,
            ):
                joint_flipped = True
                minimal_flipping_set = [g.item for g in diagnostic_gaps]

        has_b_revision = state.falsification_result is not None and any(
            f.revised for f in state.falsification_result.fusion_records
        )
        has_core_conflict = _has_unresolved_core_conflict(state)
        has_candidate = _has_moderate_or_strong_candidate(state)
        locked_stage, locking_rationale = determine_locked_stage(
            anchor_stable=baseline_state.anchor_stable,
            has_moderate_or_strong_candidate=has_candidate,
            has_unresolved_core_conflict=has_core_conflict,
            minimal_flipping_set=minimal_flipping_set,
            has_mechanism_b_revision=has_b_revision,
        )

        audit = GatingAuditResult(
            baseline_state=baseline_state,
            partitioned_gaps=partitioned,
            diagnostic_probes=probe_records,
            joint_worst_case_checked=joint_checked,
            joint_worst_case_flipped=joint_flipped,
            minimal_flipping_set=minimal_flipping_set,
            safety_handoff_gaps=safety_handoff_gaps,
            has_unresolved_core_conflict=has_core_conflict,
            locked_stage=locked_stage,
            locking_rationale=locking_rationale,
            probes_used=probes_used,
        )
        max_core_workups = (
            max(len(minimal_flipping_set) + 1, 2)
            if locked_stage == 2 and minimal_flipping_set
            else None
        )
        constraints = GatingConstraints(
            locked_stage=locked_stage,
            minimal_flipping_set=minimal_flipping_set,
            max_core_workups=max_core_workups,
            safety_handoff_gaps=safety_handoff_gaps,
            locking_rationale=locking_rationale,
        )
        synth_res = synthesize_gating_decision(
            state,
            age=age,
            prior_retrieval_traces=prior_retrieval_traces,
            gating_constraints=constraints,
            model=resolved_model,
            config=params,
            retriever=retriever,
            max_steps=max_steps,
            on_progress=on_progress,
        )

    return MechanismCGatingRunResult(
        decision=synth_res.decision,
        retrieval_trace=synth_res.retrieval_trace,
        audit=audit,
    )
