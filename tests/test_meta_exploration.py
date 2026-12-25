"""探索由主持人决定。验证长对话、主动停止和重复检测。"""
import pytest
from pydantic_ai.models.function import FunctionModel
from pydantic_ai.messages import ToolCallPart, ModelResponse

from schemas.metacognition import MetaBudget
from tests.test_mdd_orchestrator_workflow import _specialist_model
from tests.test_metacognition import run, task, _continue


def test_host_stops_after_multiple_revisions_and_is_replayable(tmp_path):
    def revise(result, data, messages, info):
        if "reviewed_stage" in result:
            result["limits"] = [f"限制 {n} 尚未解除" for n in range(data["version"])]
        if "selected" in result:
            assert data["remaining_batches"] is None and data["ct_probes_per_recheck"] is None
            fields = info.output_tools[0].parameters_json_schema["properties"]
            assert "maxItems" not in fields["selected"] and "revision" in fields
            if data["state"]["version"] <= 14:
                result.update(selected=[], revision="补记尚未解除的限制", stop_reason="")
        return result
    trace = run("full", revise, output_dir=tmp_path)
    assert trace.metrics.action_batches == 14
    assert len(trace.metacognition.reviews) == len(trace.metacognition.choices) == 15
    assert trace.metacognition.stop_kind == "normal"
    assert trace.metacognition.budget.max_batches is None
    assert all(m["max_steps"] is None and m["max_tokens"] is None for m in trace.llm_metadata.values())
    assert trace.llm_metadata["chair"]["profile_max_tokens"]
    assert MetaBudget(max_batches=20, max_reselect=8).max_batches == 20


def test_multiple_distinct_invalid_choices_can_be_revised_but_exact_repetitions_are_not_work():
    attempts = []

    def revise(result, data, messages, info):
        if "selected" in result:
            attempts.append(1)
            if len(attempts) <= 5:
                return _continue(result, task(owner="pathology", question=f"核对第{len(attempts)}个取材部位"))
        return result

    trace = run("base", revise)
    assert len(trace.metacognition.choices[0].rejected_attempts) == 5
    assert trace.metacognition.stop_kind == "normal" and not trace.metacognition.activities

    def stuck(result, data, messages, info):
        return _continue(result, task(owner="pathology")) if "selected" in result else result
    with pytest.raises(ValueError, match="完全相同的无效方案"):
        run("base", stuck)


def test_no_three_task_ceiling_but_still_requires_independent_selection():
    def select(result, data, messages, info):
        if result is None:
            return dict(scope="依据", interpretation="需补充", disagreement="无", sources=["S1"])
        if "selected" in result and data["state"]["version"] == 1:
            result.update(selected=[task(id=f"Q{i}", method="clarify", owner="chair", question=f"核对{i}")
                                    for i in range(5)], independent_batch=True, stop_reason="")
        if "reviewed_stage" in result and data["version"] == 2:
            assert len(data["required_uptake"]) == 5
            result["uptake"] = [dict(**row, effect="说明限制") for row in data["required_uptake"]]
        return result
    trace = run("base", select)
    assert len(trace.metacognition.activities) == 5


def test_usual_discovery_does_not_stop_at_graph_recursion_default():
    original = _specialist_model("pulmonology", has_hrct=False)
    answered = []

    def specialist(messages, info):
        if "updated_opinion" not in info.output_tools[0].parameters_json_schema["properties"]:
            return original.function(messages, info)
        qid = f"U{len(answered)+1}"
        answered.append(qid)
        return ModelResponse(parts=[ToolCallPart("final_result", dict(responses=[
            dict(query_id=qid, target_specialty="pulmonology", status="not_recorded", answer="未记录")
        ]))])

    def chair(result, data, messages, info):
        if "dispatched_queries" in result:
            assert data["max_rounds"] is None
            i = data["next_round"]
            if i <= 28:
                result["dispatched_queries"] = [dict(query_id=f"U{i}", target_specialty="pulmonology",
                                                     question=f"有无第{i}项职业史记录？")]
        return result
    trace = run("usual", chair, overrides={"pulmonology": FunctionModel(specialist)})
    assert len(answered) == 28 and len(trace.arbitration_rounds) == 29
    assert trace.metacognition.stop_kind == "normal"


@pytest.mark.parametrize("mode", ["base", "feedback", "compare", "full"])
def test_selection_exposes_only_current_issues_and_permitted_recipient_materials(mode):
    from tests.test_mdd_orchestrator_workflow import _StubCTSession
    from schemas.protocol import GROUPS

    def inspect(result, data, messages, info):
        if "findings" in result:
            result["findings"][0]["needs_response"] = True
        if "selected" in result:
            definitions = info.output_tools[0].parameters_json_schema["$defs"]
            task = definitions["Task"]["properties"]
            assert task["issue_ids"]["items"]["enum"] == ["I1"]
            assert definitions["Deferral"]["properties"]["issue_id"]["enum"] == ["I1"]
            assert "pathology" not in task["owner"]["enum"]
            assert "CT1" in data["specialty_sources"]["radiology"]
            assert "CT1" not in data["specialty_sources"]["pulmonology"]
            assert "S1" in data["specialty_sources"]["rheumatology"]
            assert ("Response" in definitions) == GROUPS[mode].feedback
            if GROUPS[mode].feedback:
                assert definitions["Response"]["properties"]["finding_id"]["enum"] == ["F1"]
                result.update(responses=[dict(finding_id="F1", disposition="accept", sources=["S1"],
                                              rationale="已核实", requires_revision=False)])
        return result
    run(mode, inspect, ct=_StubCTSession())


@pytest.mark.parametrize("mode", ["base", "compare"])
def test_renaming_or_rewording_the_rationale_cannot_make_a_rejected_action_feasible(mode):
    attempts = []

    def stuck(result, data, messages, info):
        if "selected" in result:
            attempts.append(1)
            assert len(attempts) <= 2, "模型正在重复同一项无法执行的请求"
            result = _continue(result, task(owner="pathology", purpose=f"理由{len(attempts)}"))
            result["rationale"] += "。" * len(attempts)
            if "options" not in result:
                result["selected"][0]["id"] = str(len(attempts))
        return result

    with pytest.raises(ValueError, match="完全相同的无效方案"):
        run(mode, stuck)
    assert len(attempts) == 2


@pytest.mark.parametrize("changed", [False, True])
def test_identical_final_return_requires_new_material_or_clinical_work(changed, tmp_path):
    calls = []

    def reopen(result, data, messages, info):
        if "reviewed_stage" in result and changed:
            result["limits"] = ["一般限制", *[f"第{i}项仍待回报" for i in range(data["version"])]]
        if "reopen" in result:
            calls.append(1)
            assert len(calls) <= 4
            if len(calls) < 4:
                return dict(reopen="取舍依据仍有待核对")
        return result

    if changed:
        trace = run("full", reopen, output_dir=tmp_path)
        assert len(calls) == 4 and len(trace.metacognition.reopened) == 3
    else:
        with pytest.raises(ValueError, match="终判重复退回"):
            run("full", reopen, output_dir=tmp_path)
        assert len(calls) == 2 and not list(tmp_path.rglob("*_decision.json"))
