"""核实部分答复原始记录、专科复核可见文献与来源核查。"""
from copy import deepcopy

import pytest
from pydantic_ai import ModelRetry
from pydantic_ai.messages import ModelResponse, ToolCallPart
from pydantic_ai.models.function import FunctionModel

from agents.specialist_runtime import recheck_history, validate_recheck_output
from llm.client import exploration_limits
from mdd_orchestrator.metacognition import passages
from mdd_orchestrator.strategies import validate_tasks, verify_batch
from mdd_orchestrator.strategy_materials import shared_facts
from schemas.mdd_decision import MDDTrace
from schemas.mdd_state import RecheckDraft, TargetedQuery
from schemas.metacognition import MetaBudget
from schemas.specialist_opinion import GuidelineCitation
from schemas.strategies import METHODS
from tests.factories import make_guideline_result
from tests.test_mdd_orchestrator_workflow import _specialist_model
from tests.test_meta_strategies import JUDGMENT, _prompt, _reply, make_state, run, task
from tests.test_metacognition import run as consult


@pytest.mark.parametrize("status", ["limited_by_exam", "not_recorded"])
def test_partial_answer_exposes_only_its_available_clinical_sources(status):
    state = make_state()
    shared = state["shared_state"]
    assert "S1" not in shared_facts(shared)

    def clinician(messages, info):
        return _reply(dict(responses=[dict(
            query_id="v1.1", target_specialty="pulmonology", status=status,
            answer="仅有首次记录，起点无法确认。", supporting_fact_ids=["S1", "S2"],
        )]))

    events = run([task(owner="pulmonology")], {"pulmonology": clinician}, state=state)
    assert events[0].responses[0].status == status and events[0].limits
    assert shared_facts(shared, events)["S1"] == shared.source_facts["S1"]
    assert "S2" not in shared_facts(shared, events)
    follow = task("clarify", sources=["S1"], independent=True)
    validate_tasks([follow], shared=shared, enabled=METHODS, issue_ids=["i1"], history=events)

    def chair(messages, info):
        text = _prompt(messages)
        assert shared.source_facts["S1"] in text and "S2" not in text and "起点无法确认" not in text
        return _reply(dict(scope="病史", interpretation="首次记录", disagreement="实际日期不详", sources=["S1"]))

    run([follow], {"chair": chair}, state=state, history=events, version=2)


def test_limited_image_reply_is_not_public_observation_or_forwarded_evidence():
    state = make_state()
    request = task(owner="radiology", reassess_by=["pulmonology"])

    def reader(messages, info):
        return _reply(dict(responses=[dict(
            query_id="v1.1", target_specialty="radiology", status="limited_by_exam",
            answer="时相不明，无法判断", supporting_fact_ids=["CT1"],
        )]))

    before = shared_facts(state["shared_state"])
    events = run([request], {"radiology": reader}, state=state)
    assert shared_facts(state["shared_state"], events) == before
    assert len(events[0].responses) == 1 and events[0].limits


def test_partial_evidence_in_next_synthesis_and_trace_projection():
    initial = _specialist_model("pulmonology", has_hrct=False)

    def pulmonary(messages, info):
        if "updated_opinion" not in info.output_tools[0].parameters_json_schema["properties"]:
            return initial.function(messages, info)
        return _reply(dict(responses=[dict(
            query_id="v1.1", target_specialty="pulmonology", status="limited_by_exam",
            answer="有症状记录，但时间关系不确定", supporting_fact_ids=["S2"],
        )]))

    def chair(result, data, messages, info):
        if "selected" in result and data["state"]["version"] == 1:
            result.update(selected=[task(owner="pulmonology", sources=["S1"], issue_ids=["I1"]).model_dump()],
                          stop_reason="")
        if "reviewed_stage" in result:
            if data["version"] == 1:
                assert "S2" not in data["facts"]
            else:
                assert data["facts"]["S2"]
                assert data["activities"][0]["responses"][0]["status"] == "limited_by_exam"
                result["uptake"] = [dict(activity_id="v1.1", issue_id="I1", effect="未能核实先后")]
        return result

    trace = consult("base", chair, overrides={"pulmonology": FunctionModel(pulmonary)},
                    budget=MetaBudget(max_batches=2, max_reselect=1), max_ct_probes=5, max_rounds=2)
    current = MDDTrace.model_validate_json(trace.model_dump_json())
    assert "S2" in current.metacognition.states[1].facts
    record = current.model_dump(mode="json")
    row = record["metacognition"]["states"][1]
    for key in ("facts", "source_groups"):
        del row[key]["S2"]
    row["source_ids"].remove("S2")
    with pytest.raises(ValueError, match="团队原文"):
        MDDTrace.model_validate(record)


def _prior(state, role):
    prior = state["shared_state"].latest_opinions[role]
    prior.objective_findings[0].cited_chunk_ids = ["known"]
    history = make_guideline_result("known")
    history.chunks.append(make_guideline_result("hidden").chunks[0])
    state["retrieval_traces_by_role"][role] = [history]
    assert [c.chunk_id for c in recheck_history(prior, [history])[0].chunks] == ["known"]
    assert len(history.chunks) == 2
    return prior


@pytest.mark.parametrize("role", ["pulmonology", "radiology"])
@pytest.mark.parametrize("field", ["reply", "opinion", "finding"])
def test_unadopted_history_not_visible_even_with_valid_chunk_id(role, field):
    state = make_state()
    _prior(state, role)
    before = deepcopy(state)
    request = task(owner=role)
    attempts = []

    def respond(messages, info):
        attempts.append(1)
        if len(attempts) == 1:
            assert "hidden" not in str(messages) and "hidden" not in str(info.output_tools)
            assert "known" in _prompt(messages)
            return ModelResponse(parts=[ToolCallPart("search_guidelines", {
                "query": "核实诊断标准", "disease_domains": ["通用ILD"]})])
        assert "chk-wf-01" in str(messages)
        blocked = len(attempts) == 2
        bad = "hidden" if blocked else "chk-wf-01"
        reply = dict(query_id="v1.1", target_specialty=role, status="not_recorded", answer="无相应记录",
                     cited_chunk_ids=["known", bad if field == "reply" else "chk-wf-01"])
        update = {} if role == "radiology" else dict(clinical_summary="尚待核实")
        if field == "opinion":
            update["cited_guidelines"] = [dict(chunk_id=bad, key_point="需结合病史")]
        elif field == "finding":
            update["objective_findings"] = [dict(dimension="所见", finding="需结合病史",
                                                 supporting_fact_ids=["CT1" if role == "radiology" else "H1"],
                                                 cited_chunk_ids=[bad])]
        return _reply(dict(responses=[reply], updated_opinion=update))

    with exploration_limits():
        event, = run([request], {role: respond}, state=state)
    assert len(attempts) == 3 and event.retrievals[role] == [1]
    traces = state["retrieval_traces_by_role"]
    assert set(passages(state["shared_state"], [event], None, [], traces)) == {"known", "chk-wf-01"}

    def replay(item):
        verify_batch([request], [item], version=1, shared=before["shared_state"], history=[],
                     judgment=JUDGMENT | {"retrieval_counts": {role: 1}}, raw_ct=before["raw_ct_observations"],
                     views=before["case_views"], retrievals=traces)

    replay(event)
    changed = deepcopy(event)
    if field == "reply":
        changed.responses[0].cited_chunk_ids = ["hidden"]
    elif field == "opinion":
        changed.opinion_updates[role].cited_guidelines[0].chunk_id = "hidden"
    else:
        changed.opinion_updates[role].objective_findings[-1].cited_chunk_ids = ["hidden"]
    with pytest.raises(ValueError, match="指南"):
        replay(changed)
    changed.retrievals[role] = [0]
    with pytest.raises(ValueError, match="索引"):
        replay(changed)


def test_specialist_validator_checks_direct_entry():
    state = make_state()
    prior = _prior(state, "pulmonology")
    query = TargetedQuery(query_id="Q", target_specialty="pulmonology", question="起点？")
    draft = RecheckDraft(responses=[dict(query_id="Q", target_specialty="pulmonology", status="not_recorded",
                                         answer="未记录", cited_chunk_ids=["hidden"])])
    draft.updated_opinion.cited_guidelines = [GuidelineCitation(chunk_id="hidden", key_point="需核实")]
    args = dict(prior_opinion=prior, expected_queries=[query],
                retrieval_traces=state["retrieval_traces_by_role"]["pulmonology"])
    with pytest.raises(ModelRetry, match="上次署名"):
        validate_recheck_output(draft, **args)
    assert validate_recheck_output(draft, **args, seen_chunk_ids={"hidden"}).responses
