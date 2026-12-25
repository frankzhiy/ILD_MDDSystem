"""C 在派发前固定条件预期，按真实回执和当时的专科版本传播局部影响。"""

from __future__ import annotations

from collections import defaultdict
import hashlib
import json
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic_ai import Agent, ModelRetry, UsageLimits

from agents.specialist_runtime import managed_specialist_model, reference_choices
from llm.client import run_agent_sync
from mdd_orchestrator.discussion import replies
from schemas.belief import (
    BeliefAudit, BeliefUpdate, Expected, ForecastEdge, ForecastPlan, ForecastRound, Prediction,
)
from schemas.mdd_state import ArbitrationRoundRecord, QueryResponse, SharedMDDState, TargetedQuery

if TYPE_CHECKING:
    from schemas.mdd_decision import MDDTrace


def _digest(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def _snapshot(index, opinions, queries, pending):
    # 不读取图像会话、回执或提问附带的转发原文。只向预测者提供已署名材料。
    candidates = {}
    for role, op in sorted(opinions.items()):
        if op.specialty != role:
            raise ValueError("预测前的专科署名不符")
        for n, d in enumerate(op.differential_diagnoses, 1):
            candidates[f"{role}.{n}"] = d.model_copy(update={
                "supporting_fact_ids": [x for x in d.supporting_fact_ids if x not in pending],
                "opposing_fact_ids": [x for x in d.opposing_fact_ids if x not in pending],
            }, deep=True)
    payload = {
        "round": index,
        "queries": {
            q.query_id: q.model_dump(mode="json", exclude={"objective_context", "query_id"})
            for q in queries
        },
        "summaries": {role: op.clinical_summary for role, op in sorted(opinions.items())},
        "candidates": {key: d.model_dump(mode="json") for key, d in candidates.items()},
    }
    if len(queries) != len(payload["queries"]):
        raise ValueError("同轮核查编号重复")
    return payload, candidates


def _bind(plan, payload, candidates, queries) -> ForecastRound:
    if sorted(p.query_id for p in plan.predictions) != sorted(payload["queries"]):
        raise ValueError("预测必须逐题覆盖实际核查，每题一次")
    for item in plan.predictions:
        for edge in item.edges:
            d = candidates.get(edge.claim)
            if d is None or set(edge.linked_facts).difference(d.supporting_fact_ids, d.opposing_fact_ids):
                raise ValueError(f"{item.query_id} 仅可引用本轮核查前候选和该候选自己的正反事实")
    # 输入与预期独立留摘要，防止回读时把实际结果倒写成事前判断。
    input_digest = _digest([payload, [q.model_dump(mode="json") for q in queries]])
    return ForecastRound(
        round_index=payload["round"], predictions=plan.predictions, candidates=candidates,
        input_digest=input_digest, plan_digest=_digest([input_digest, plan.model_dump(mode="json")]),
    )


def anticipate(
    state: SharedMDDState, queries: list[TargetedQuery], *, model=None, config=None, on_progress=None,
) -> ForecastRound:
    index = state.current_round + 1
    payload, candidates = _snapshot(index, state.latest_opinions, queries, state.pending_facts)
    if not queries or not candidates:
        plan = ForecastPlan(predictions=[
            Prediction(query_id=q.query_id, binary=False, edges=[], skip_reason="无核查前署名候选。")
            for q in queries
        ])
        return _bind(plan, payload, candidates, queries)

    with managed_specialist_model("independent", model, config) as (resolved, params):
        agent = Agent(
            resolved, output_type=ForecastPlan, retries=params.max_retries,
            system_prompt=Path(__file__).with_name("prompts").joinpath("anticipate.md").read_text(),
            capabilities=[
                reference_choices("query_id", choices=payload["queries"]),
                reference_choices("claim", choices=candidates),
            ],
        )

        @agent.output_validator
        def check(result: ForecastPlan) -> ForecastPlan:
            try:
                _bind(result, payload, candidates, queries)
            except ValueError as error:
                raise ModelRetry(str(error)) from error
            return result

        plan = run_agent_sync(
            agent, json.dumps(payload, ensure_ascii=False),
            usage_limits=UsageLimits(request_limit=params.max_retries + 1),
            model_settings=params.model_settings(), label=f"independent:anticipate:R{index}",
            on_progress=on_progress,
        ).output
    return _bind(plan, payload, candidates, queries)


def _branch(
    row: Prediction, edge: ForecastEdge, answer: QueryResponse, facts: list[str], duplicate: bool,
) -> tuple[str, Expected]:
    if duplicate:
        return "duplicate", Expected(
            strength="stable", relation="stable", action="unchanged", path="unchanged",
            reason="前轮已有同一核查、答复与来源。本次不新增依据。",
        )
    if answer.status in ("limited_by_exam", "not_recorded"):
        return "uncertain", edge.uncertain
    if not row.binary or not facts or not answer.answer.strip():
        # confirmed 也可能仅确认“已测量”，不得自动肯定复合问题中的每一项。
        return "review", Expected(
            strength="reassess", relation="reassess", action="reassess" if edge.action else "unchanged",
            path="review", reason="问题不具单一方向或答复缺乏明确来源，依实际原文判断，不自动套用肯定或否定。",
        )
    return answer.status, getattr(edge, answer.status)


def forecast_queries(rnd: ArbitrationRoundRecord) -> list[TargetedQuery]:
    """还原实际派发前的问题。仅同轮取得原答复后新增的转发不在事前清单中。"""
    from mdd_orchestrator.chair import reassessment_queries

    answers = {(r.query_id, r.target_specialty): r for r in rnd.responses}
    followups = []
    for q in rnd.dispatched_queries:
        if q.reassess_by:
            reply = answers.get((q.query_id, q.target_specialty))
            if reply is None:
                raise ValueError("常规核查缺少原答复")
            followups.append((q, reply))
    # 沿用派发函数的判据和冲突编号分配，不按编号前缀或问句猜测。
    count = sum(len(reassessment_queries(q, reply, set())) for q, reply in followups)
    if not count:
        return list(rnd.dispatched_queries)
    original = rnd.dispatched_queries[:-count]
    used = {q.query_id for q in original}
    actual = [item for q, reply in followups for item in reassessment_queries(q, reply, used)]
    if actual != rnd.dispatched_queries[-count:]:
        raise ValueError("同轮转交与原核查及答复不符")
    return original


def propagate(state: SharedMDDState, forecasts: list[ForecastRound]) -> BeliefAudit:
    """重放每一轮开始时的候选。已被后续署名替代的判断不能映射到同一位置的新候选。"""
    rounds = [r for r in state.arbitration_rounds if r.round_source == "chair"]
    by_round = {f.round_index: f for f in forecasts}
    if [r.round_index for r in rounds if r.dispatched_queries] != [f.round_index for f in forecasts]:
        raise ValueError("事前预测必须逐轮对应实际常规派发")
    if len(by_round) != len(forecasts):
        raise ValueError("预测轮次重复")
    # 保持与 discussion_inputs 的版本别名一致。最后一版在复议前统一为 latest。
    current = dict(state.initial_opinions)
    versions = dict.fromkeys(current, "initial")
    last = versions | {role: f"round{r.round_index}" for r in rounds for role in r.opinion_updates}
    events = {key: (reply, origin) for key, _, reply, origin in replies(state)}
    receipt_hash = _digest({key: answer.model_dump(mode="json") for key, (answer, _) in events.items()})
    seen = set()
    skipped = {}
    action_groups = defaultdict(list)
    updates = []
    for rnd in rounds:
        queries = forecast_queries(rnd)
        if queries:
            f = by_round[rnd.round_index]
            payload, candidates = _snapshot(rnd.round_index, current, queries, state.pending_facts)
            plan = ForecastPlan(predictions=f.predictions)
            if _bind(plan, payload, candidates, queries) != f:
                raise ValueError("事前预测、当时的专科候选或实际核查问题不一致")
            items = {p.query_id: p for p in f.predictions}
        for q in rnd.dispatched_queries:
            key = f"r{rnd.round_index}.{q.query_id}"
            answer, origin = events[key]
            if origin:
                skipped[key] = f"已转交 {origin} 的原答复，不作新的独立证据。"
                continue
            row = items[q.query_id]
            facts = sorted(set(answer.supporting_fact_ids) - state.pending_facts.keys())
            identity = (q.identity(), answer.status, answer.answer.strip(), tuple(facts))
            duplicate = identity in seen
            seen.add(identity)
            if row.skip_reason:
                skipped[key] = row.skip_reason
            for edge in row.edges:
                role, n = edge.claim.split(".")
                version = "latest" if versions[role] == last[role] else versions[role]
                claim = f"{role}.{version}.{n}"
                d = candidates[edge.claim]
                branch, expected = _branch(row, edge, answer, facts, duplicate)
                effect = "duplicate" if duplicate else expected.path
                route = not duplicate and (
                    effect != "unchanged" or expected.strength != "stable"
                    or expected.relation != "stable" or expected.action != "unchanged"
                )
                # 只在本边的条件预期内排除这一路径。原始事实、其他主张和专科署名保持不动。
                removed = set(edge.linked_facts) if effect == "withdraw" else set()
                if route and edge.action:
                    action_groups[edge.action].append(len(updates))
                updates.append(BeliefUpdate(
                    event=key, claim=claim, role=role, target=d.diagnosis,
                    premise=edge.premise, prior_strength=d.support_strength,
                    prior_relation=edge.prior_relation, alternative=edge.alternative, action=edge.action,
                    answer_status=answer.status,
                    response_facts=facts, branch=branch, expected=expected,
                    linked_facts=edge.linked_facts, effect=effect, route=route,
                    remaining_support=[x for x in d.supporting_fact_ids if x not in removed],
                    remaining_opposition=[x for x in d.opposing_fact_ids if x not in removed],
                    signature_changed=role in rnd.opinion_updates,
                ))
        current.update(rnd.opinion_updates)
        versions.update(dict.fromkeys(rnd.opinion_updates, f"round{rnd.round_index}"))
    if current != state.latest_opinions:
        raise ValueError("核查各轮署名无法复原常规讨论结束时的判断")
    if not forecasts:
        reason = "无实际派发的常规核查，没有对应的预测和传播。"
    elif not any(u.route for u in updates):
        reason = "未识别需重评的依赖，其他缺项和分歧仍按原流程处理。"
    else:
        reason = "仅核对受影响的原判断及行动；预期须经原文复核，不预定终判。"
    return BeliefAudit(
        forecasts=forecasts, replies_digest=receipt_hash, updates=updates, skipped=skipped,
        action_groups=dict(action_groups), stop_reason=reason,
    )


def verify_belief(trace: MDDTrace, audit: BeliefAudit) -> None:
    """回读重建，不调用模型或加载任何历史答案。"""
    from mdd_orchestrator.mechanism_c import discussion_inputs, revision_queries

    if "C" not in trace.ablation_mode or trace.discussion_opinions is None:
        raise ValueError("判断更新依赖启用 C 的常规讨论快照")
    views = trace.case_views
    facts = [*views.pulmonology_view.clinical_facts, *views.rheumatology_view.clinical_facts]
    pending = {f.fact_id: f.content for f in facts if f.polarity == "pending"}
    if views.pathology_view:
        facts.extend(views.pathology_view.pathology_facts)
    rounds = [r for r in trace.arbitration_rounds if r.round_source == "chair"]
    extra = [r for r in trace.arbitration_rounds if r.round_source == "revision"]
    if len(extra) > 1 or trace.arbitration_rounds != rounds + extra:
        raise ValueError("复议只能在常规核查结束后追加一轮")
    state = SharedMDDState(
        case_id=trace.case_id, initial_opinions=trace.initial_opinions,
        latest_opinions=trace.discussion_opinions,
        arbitration_rounds=rounds, active_specialties=list(trace.initial_opinions),
        pending_facts=pending,
        source_facts={f.fact_id: f.content for f in facts if f.polarity != "pending"},
    )
    if propagate(state, audit.forecasts) != audit:
        raise ValueError("判断更新与原始派发、回执或依赖传播路径不一致")
    rev = trace.revision
    events, claims = discussion_inputs(state)
    if not rev or claims != rev.claims or (
        {k: e for k, e in rev.events.items() if e.kind == "reply"}
        != {k: e for k, e in events.items() if e.kind == "reply"}
    ):
        raise ValueError("复议所据原判断或原答复与常规核查不符")
    try:
        required = revision_queries(state, rev, views=views)
    except ModelRetry as error:
        raise ValueError(str(error)) from error
    actual = extra[0].dispatched_queries if extra else []
    expected = {q.query_id: list(json.loads(q.objective_context)["本科既有判断"]) for q in required}
    if bool(extra) != bool(required) or rev.dispatched != expected or (
        [q.model_dump(exclude={"question"}) for q in actual] != [q.model_dump(exclude={"question"}) for q in required]
    ):
        raise ValueError("复议收件科、转交原文或判断范围与实际派发不符")
    if extra:
        list(replies(state.model_copy(update={"arbitration_rounds": trace.arbitration_rounds})))
