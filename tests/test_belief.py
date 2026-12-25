"""C 只用隔离合成输入检验预测时点、条件分支、版本和局部影响。"""

import json
from types import SimpleNamespace

import pytest
from pydantic_ai.messages import ModelResponse, ToolCallPart
from pydantic_ai.models.function import FunctionModel

from configs.llm_config import LLMParams
from mdd_orchestrator.belief import anticipate, forecast_queries, propagate, verify_belief
from mdd_orchestrator.chair import reassessment_queries
from mdd_orchestrator.mechanism_c import discussion_inputs, plan_revision, revision_queries
from schemas.belief import BeliefAudit, ForecastEdge
from schemas.deliberation import RevisionAudit, RevisionPlan
from schemas.mdd_state import ArbitrationRoundRecord, QueryResponse, SharedMDDState, TargetedQuery
from schemas.specialist_opinion import DifferentialCandidate, SpecialistOpinion


def initial(*, single=False):
    d = DifferentialCandidate(
        diagnosis="甲", support_strength="moderate", rationale="假设两条不同来源",
        supporting_fact_ids=["F1", "在途"] if single else ["F1", "F2", "在途"],
        opposing_fact_ids=["F3"], cross_specialty_dependencies=["依赖局部观察"],
    )
    opinions = {role: SpecialistOpinion(
        case_id="人工编号", specialty=role, clinical_summary="倾向甲", differential_diagnoses=[d],
    ) for role in ("rheumatology", "pulmonology")}
    return SharedMDDState(
        case_id="人工编号", initial_opinions=opinions, latest_opinions=dict(opinions), active_specialties=list(opinions),
        pending_facts={"在途": "待回报"}, ablation_mode="A+C",
    )


def question(qid="q"):
    return TargetedQuery(
        query_id=qid, target_specialty="radiology", question="该前提是否成立？",
        objective_context="不能给预测者看的转交原答复",
    )


def edge(**changes):
    stable = dict(strength="stable", relation="stable", action="unchanged", path="unchanged", reason="旧依据已充分")
    return dict(
        claim="pulmonology.1", premise="前提", linked_facts=["F1"], alternative="乙",
        prior_relation="ahead", action="复阅切片",
        confirmed=stable,
        excluded=dict(strength="weaker", relation="lose", action="redirect", path="withdraw", reason="依据失效"),
        uncertain=stable | {"action": "wait", "reason": "仅行动待定"},
    ) | changes


def predict(state, q, *edges, binary=True):
    def read(messages, info):
        content = next(p.content for m in messages for p in m.parts if p.part_kind == "user-prompt")
        assert "人工编号" not in content and "转交原答复" not in content
        assert "在途" not in content and "新回执" not in content
        assert json.loads(content)["queries"].keys() == {q.query_id}
        return ModelResponse(parts=[ToolCallPart("final_result", dict(predictions=[
            dict(query_id=q.query_id, binary=binary, edges=list(edges), skip_reason=None if edges else "无相关主张"),
        ]))])
    return anticipate(state, [q], model=FunctionModel(read), config=LLMParams())


def append(state, q, *, status="excluded", facts=("CT1",), changed=None):
    r = QueryResponse(
        query_id=q.query_id, target_specialty=q.target_specialty,
        answer="新回执", status=status, supporting_fact_ids=list(facts),
    )
    state.current_round += 1
    state.arbitration_rounds.append(ArbitrationRoundRecord(
        round_index=state.current_round, dispatched_queries=[q], responses=[r], opinion_updates=changed or {},
    ))
    state.latest_opinions.update(changed or {})


@pytest.mark.parametrize("single", [False, True])
def test_only_withdraw_linked_path_and_keep_independent_and_opposing_records(single):
    state = initial(single=single)
    q = question()
    prediction = predict(state, q, edge(), edge(claim="rheumatology.1", linked_facts=["F3"]))
    append(state, q)
    result = propagate(state, [prediction])
    assert result.impacted() == {("r1.q", "pulmonology.latest.1"), ("r1.q", "rheumatology.latest.1")}
    first, second = result.updates
    assert first.remaining_support == ([] if single else ["F2"])
    assert first.remaining_opposition == ["F3"]
    assert second.remaining_support == (["F1"] if single else ["F1", "F2"])
    assert second.remaining_opposition == []
    assert first.effect == "withdraw" and "CT1" not in first.remaining_support
    assert result.chair_input()["by_action"] == {"复阅切片": ["u0", "u1"]}
    assert "旧依据已充分" not in str(result.chair_input())
    assert state.latest_opinions["pulmonology"].differential_diagnoses[0].supporting_fact_ids[0] == "F1"


@pytest.mark.parametrize("status", ["limited_by_exam", "not_recorded"])
def test_limited_only_delays_action(status):
    state, q = initial(), question()
    prediction = predict(state, q, edge())
    append(state, q, status=status, facts=[])
    result = propagate(state, [prediction])
    u, = result.updates
    assert u.route and u.branch == "uncertain" and u.expected.action == "wait"
    assert u.expected.strength == u.expected.relation == "stable"
    assert u.remaining_support == ["F1", "F2"]
    assert result.impacted() == {("r1.q", "pulmonology.latest.1")}


@pytest.mark.parametrize("binary,facts", [(False, ["CT1"]), (True, []), (True, ["在途"])])
def test_ambiguous_question_or_unsupported_reply_routed_without_automatic_removal(binary, facts):
    state, q = initial(), question()
    prediction = predict(state, q, edge(), binary=binary)
    append(state, q, facts=facts)
    result = propagate(state, [prediction])
    u, = result.updates
    assert u.effect == "review" and u.route and u.remaining_support == ["F1", "F2"]
    assert result.chair_input()["only_if_review"]["u0"]["excluded"] == "依据失效"


def test_version_is_pre_query_and_repeated_reply_is_not_new_information():
    state, q = initial(), question()
    prediction = predict(state, q, edge())
    updated = state.latest_opinions["pulmonology"].model_copy(deep=True)
    updated.differential_diagnoses[0].diagnosis = "新的乙"
    append(state, q, changed={"pulmonology": updated})
    again = question("q2")
    prediction2 = predict(state, again, edge())
    append(state, again)
    audit = propagate(state, [prediction, prediction2])
    first, later = audit.updates
    assert first.claim == "pulmonology.initial.1" and first.signature_changed
    assert later.effect == "duplicate" and later.target == "新的乙" and not later.route
    assert first.target == "甲" and later.claim == "pulmonology.latest.1"
    events, claims = discussion_inputs(state)
    assert all(u.event in events and json.loads(claims[u.claim])["diagnosis"] == u.target for u in audit.updates)


def test_no_affected_claims_no_candidate_or_no_delivery():
    state, q = initial(), question()
    assert not propagate(state, []).impacted()
    prediction = predict(state, q)
    append(state, q)
    assert propagate(state, [prediction]).skipped == {"r1.q": "无相关主张"}
    empty = SharedMDDState(case_id="人工编号")
    none = anticipate(empty, [q])
    append(empty, q)
    assert propagate(empty, [none]).skipped == {"r1.q": "无核查前署名候选。"}
    before = initial()
    stable = predict(before, q, edge())
    append(before, q, status="confirmed")
    assert not propagate(before, [stable]).impacted()


def test_unknown_relation_and_uncertain_unsupported_withdrawal_rejected():
    with pytest.raises(ValueError, match="无比较对象"):
        ForecastEdge(**edge(alternative=None))
    with pytest.raises(ValueError, match="无法核实"):
        ForecastEdge(**edge(uncertain=edge()["excluded"]))


@pytest.mark.parametrize("target", ["candidate", "forecast", "dispatch", "receipt", "routing", "group", "claims"])
def test_readback_recomputes_timepoint_and_dependencies(target):
    state, q = initial(), question()
    prediction = predict(state, q, edge())
    append(state, q)
    result = propagate(state, [prediction])
    audit = BeliefAudit.model_validate_json(result.model_dump_json())
    clinical = SimpleNamespace(clinical_facts=[SimpleNamespace(fact_id="在途", content="待回报", polarity="pending")])
    events, claims = discussion_inputs(state)
    trace = SimpleNamespace(
        case_views=SimpleNamespace(
            case_id=state.case_id, pulmonology_view=clinical, rheumatology_view=clinical, pathology_view=None,
        ),
        revision=RevisionAudit(
            events=events, claims=claims,
            plan=RevisionPlan(dependencies=[], unchanged=list(events), stop_reason="本次无需复议。"),
        ),
        case_id=state.case_id, initial_opinions=state.initial_opinions, discussion_opinions=state.latest_opinions,
        arbitration_rounds=state.arbitration_rounds, ablation_mode="A+C",
    )
    verify_belief(trace, audit)
    if target == "candidate":
        trace.initial_opinions["pulmonology"].clinical_summary = "另一判断"
    elif target == "forecast":
        audit.forecasts[0].predictions[0].edges[0].confirmed.strength = "stronger"
    elif target == "dispatch":
        trace.arbitration_rounds[0].dispatched_queries[0].question = "偷换问题"
    elif target == "receipt":
        trace.arbitration_rounds[0].responses[0].answer = "偷换回执"
    elif target == "routing":
        audit.updates[0].route = False
    elif target == "claims":
        trace.revision.claims[audit.updates[0].claim] = "换了一个原判断"
    else:
        trace.ablation_mode = "A+B"
    with pytest.raises(ValueError):
        verify_belief(trace, audit)


@pytest.mark.parametrize("status,route", [("excluded", "reassess"), ("limited_by_exam", "await")])
def test_fixed_route_only_for_affected_owner_and_never_forecasts_to_specialist(status, route):
    state, q = initial(), question()
    state.active_specialties = list(state.latest_opinions)
    state.pending_facts = {}
    for op in state.initial_opinions.values():
        op.differential_diagnoses[0].supporting_fact_ids = ["F1", "F2"]
    prediction = predict(state, q, edge())
    append(state, q, status=status)
    state.belief = propagate(state, [prediction])

    def fail(*args):
        pytest.fail("此时所有事件均已完成局部传播，不需要另行规划")

    audit = plan_revision(state, model=FunctionModel(fail), config=LLMParams())
    dep, = audit.plan.dependencies
    assert (dep.event, dep.claim, dep.action) == ("r1.q", "pulmonology.latest.1", route)
    clinical = SimpleNamespace(clinical_facts=[])
    views = SimpleNamespace(
        case_id=state.case_id, pulmonology_view=clinical, rheumatology_view=clinical, pathology_view=None,
    )
    queries = revision_queries(state, audit, views=views)
    if route == "reassess":
        forwarded, = queries
        assert forwarded.target_specialty == "pulmonology"
        assert "新回执" in forwarded.objective_context
        assert "依据失效" not in forwarded.model_dump_json()
        audit.dispatched = {forwarded.query_id: [dep.claim]}
        append(state, forwarded, status="confirmed")
        state.arbitration_rounds[-1].round_source = "revision"
    else:
        assert queries == []
    trace = SimpleNamespace(
        case_id=state.case_id, ablation_mode="A+C", case_views=views, revision=audit,
        initial_opinions=state.initial_opinions, discussion_opinions=state.latest_opinions,
        arbitration_rounds=state.arbitration_rounds,
    )
    verify_belief(trace, state.belief)
    if queries:
        queries[0].target_specialty = "rheumatology"
        with pytest.raises(ValueError, match="复议收件科"):
            verify_belief(trace, state.belief)


def test_existing_delivery_is_one_source_and_not_sent_back_again():
    state, q = initial(), question()
    state.active_specialties = list(state.latest_opinions)
    state.pending_facts = {}
    for op in state.initial_opinions.values():
        op.differential_diagnoses[0].supporting_fact_ids = ["F1", "F2"]
    original = predict(state, q, edge())
    append(state, q)
    forwarded = TargetedQuery(
        query_id="transferred", question="收到后有何影响？", target_specialty="pulmonology",
        source_specialties=["radiology"], objective_context=json.dumps({
            "来源问题": "q", "核查内容": q.question, "答复": "新回执", "结论": "excluded", "依据": ["CT1"],
        }),
    )
    second = predict(state, forwarded, edge())
    append(state, forwarded)
    state.belief = propagate(state, [original, second])
    assert state.belief.impacted() == {("r1.q", "pulmonology.latest.1")}
    assert "r2.transferred" in state.belief.skipped

    def fail(*args):
        pytest.fail("转发不能作为一次新的独立复核")

    audit = plan_revision(state, model=FunctionModel(fail), config=LLMParams())
    assert revision_queries(state, audit) == []
    assert audit.events["r1.q"].delivered == ["pulmonology"]


def test_same_round_forwarding_was_not_known_before_the_reply():
    state, q = initial(), question()
    q.reassess_by = ["pulmonology"]
    prediction = predict(state, q, edge())
    append(state, q)
    rnd = state.arbitration_rounds[0]
    forwarded, = reassessment_queries(q, rnd.responses[0], {q.query_id})
    rnd.dispatched_queries.append(forwarded)
    rnd.responses.append(QueryResponse(
        query_id=forwarded.query_id, target_specialty="pulmonology", status="confirmed", answer="已收到。",
    ))
    assert forecast_queries(rnd) == [q]
    result = propagate(state, [prediction])
    assert result.impacted() == {("r1.q", "pulmonology.latest.1")}
    assert f"r1.{forwarded.query_id}" in result.skipped
    forwarded.objective_context = "已换掉原答复"
    with pytest.raises(ValueError, match="同轮转交"):
        forecast_queries(rnd)
