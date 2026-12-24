"""同稿复审。B 与 C 看不到对方的分析，只有主持人可以改变定稿。"""

import json
from pathlib import Path
from typing import Literal

from pydantic_ai import Agent, ModelRetry, UsageLimits

from agents.specialist_runtime import managed_specialist_model
from llm.client import run_agent_sync
from schemas.decision_review import (
    Answer, AttributionCheck, DecisionReview, ReviewInput, UpdateCheck,
)
from schemas.mdd_state import GatingDecision, SharedMDDState


def draft_items(draft: GatingDecision) -> dict[str, str]:
    items = {"J": draft.stage_rationale}
    for i, d in enumerate(draft.conclusions, 1):
        items[f"D{i}"] = " / ".join([d.diagnosis, d.priority, d.support_strength, d.rationale, *d.limiting_points])
    for i, w in enumerate(draft.recommended_workups, 1):
        items[f"W{i}"] = " / ".join([w.item, w.category, w.priority, "紧急" if w.urgent else "常规",
                                    w.purpose, w.expected_impact, w.feasibility_note])
    return items


def source_items(state: SharedMDDState, role: Literal["B", "C"]) -> dict[str, str]:
    """保留发言人、实际回答和时点。提问不能作为回答，待回报不作已取得的观察。"""
    records = {}
    for phase, opinions in (("initial", state.initial_opinions), ("latest", state.latest_opinions)):
        for specialty, opinion in sorted(opinions.items()):
            prefix = f"{phase}.{specialty}"
            records[prefix] = opinion.clinical_summary
            for i, d in enumerate(opinion.differential_diagnoses, 1):
                records[f"{prefix}.d{i}"] = " / ".join([
                    d.diagnosis, d.support_strength, d.rationale, *d.against_or_limiting_points,
                ])
            if phase == "latest":
                for i, obs in enumerate(opinion.objective_findings, 1):
                    if set(obs.supporting_fact_ids).isdisjoint(state.pending_facts):
                        records[f"{prefix}.f{i}"] = obs.finding
    for index, rnd in enumerate(state.arbitration_rounds, 1):
        for i, r in enumerate(rnd.responses, 1):
            records[f"answer{index}.{r.target_specialty}.{i}"] = f"{r.status} / {r.answer}"
    for i, c in enumerate(state.conflicts, 1):
        records[f"conflict{i}"] = " / ".join(filter(None, (
            c.topic, c.summary, "已处理" if c.resolved else "未解", c.resolution_note, c.current_impact,
        )))
    if role == "C" and state.merged_evidence:
        for i, hold in enumerate(state.merged_evidence.safety_holds, 1):
            records[f"hold{i}"] = str(hold)
        for i, gap in enumerate(state.merged_evidence.pending_gaps, 1):
            records[f"pending{i}"] = f"待回报，不能假定结果 / {gap.item} / {gap.reason_needed}"
    return records


def verify_check(check, draft: dict[str, str], sources: dict[str, str]) -> None:
    is_b = isinstance(check, AttributionCheck)
    for row in check.points:
        if row.target not in draft or (is_b and row.target.startswith("W")):
            raise ModelRetry(f"核查对象 {row.target} 须是本稿实际可选编号。")
        if len(row.sources) != len(set(row.sources)) or row.target in row.sources:
            raise ModelRetry("同一核查不得重复引证或用被核查条目作为自身依据。")
        allowed = sources.keys() if is_b else sources.keys() | draft.keys()
        if bad := set(row.sources) - allowed:
            raise ModelRetry(f"这些依据不在本次可引用材料内 {sorted(bad)}。")
        if is_b and not any(k.startswith(("latest.", "answer")) for k in row.sources):
            raise ModelRetry("归属核对至少引用一处末次署名或实际回答。")


def run_check(state: SharedMDDState, draft: GatingDecision, role: Literal["B", "C"], *,
              model=None, config=None, on_progress=None) -> AttributionCheck | UpdateCheck:
    if role not in ("B", "C"):
        raise ValueError("未知核查任务")
    items = draft_items(draft)
    if role == "B":
        items = {k: v for k, v in items.items() if not k.startswith("W")}
    sources = source_items(state, role)
    output = AttributionCheck if role == "B" else UpdateCheck
    name = "check_attribution" if role == "B" else "check_conditions"
    prompt = Path(__file__).with_name("prompts").joinpath(name + ".md").read_text(encoding="utf-8")
    with managed_specialist_model("independent", model, config) as (resolved, params):
        agent = Agent(resolved, system_prompt=prompt, output_type=output, retries=params.max_retries)

        @agent.output_validator
        def validate(result):
            verify_check(result, items, sources)
            return result

        result = run_agent_sync(
            agent, json.dumps({"draft": items, "sources": sources}, ensure_ascii=False, separators=(",", ":")),
            usage_limits=UsageLimits(request_limit=params.max_retries + 1),
            model_settings=params.model_settings(), label=f"independent:{name}", on_progress=on_progress,
        ).output
    verify_check(result, items, sources)
    return result


def cited_material(state: SharedMDDState, review: ReviewInput) -> dict[str, str]:
    selected = {}
    for role, check in (("B", review.attribution), ("C", review.update)):
        if check is None:
            continue
        items = draft_items(review.draft)
        sources = source_items(state, role)
        verify_check(check, items, sources)
        for row in check.points:
            for key in row.sources:
                selected[key] = sources[key] if key in sources else items[key]
    return selected


def for_chair(state: SharedMDDState, review: ReviewInput) -> dict:
    if ("B" in state.ablation_mode) != bool(review.attribution) or (
        ("C" in state.ablation_mode) != bool(review.update)
    ):
        raise ValueError("核查与本次消融组不匹配")
    if state.evidence_map is not None or state.revision is not None:
        raise ValueError("同稿复审不能混入另一协议的干预")
    return {
        "preliminary": review.draft.model_dump(mode="json", exclude_none=True),
        "review_points": {k: v.model_dump() for k, v in review.points().items()},
        "review_sources": cited_material(state, review),
        "review_limits": [q.limits for q in (review.attribution, review.update) if q],
    }


def check_answers(review: ReviewInput, answers: list[Answer]) -> None:
    if sorted(r.point for r in answers) != sorted(review.points()):
        raise ModelRetry(f"只回复本次 review_points 每项一次 {sorted(review.points())}。")


def audit_review(state: SharedMDDState, review: ReviewInput, answers: list[Answer]) -> DecisionReview:
    check_answers(review, answers)
    return DecisionReview(**review.model_dump(), answers=answers, sources=cited_material(state, review))
