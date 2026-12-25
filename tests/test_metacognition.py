"""通过 Pydantic AI 的 FunctionModel 检查实际模型边界、真实执行与发布读回。"""
from itertools import product
from uuid import uuid4

import pytest
from pydantic_ai.messages import ModelResponse, ToolCallPart
from pydantic_ai.models.function import FunctionModel

from llm.checkpoint import checkpoint_calls
from mdd_orchestrator.workflow import PairedRun, run_mdd_workflow
from schemas.mdd_decision import MDDTrace
from schemas.metacognition import MetaBudget, progress
from schemas.protocol import PROTOCOL, GROUPS
from tests.meta_fixtures import models
from tests.test_mdd_orchestrator_workflow import _make_views, _StubCTSession, _StubRetriever, _specialist_model


def run(mode="full", hook=None, *, ct=None, budget=None, overrides=None, **kwargs):
    return run_mdd_workflow(
        case_views=_make_views(has_hrct=ct is not None), ablation_mode=mode, protocol=PROTOCOL,
        budget=budget, ct_session=ct, retriever=_StubRetriever(),
        role_models={**models(hook, has_hrct=ct is not None), **(overrides or {})},
        save_outputs="output_dir" in kwargs, **kwargs,
    )[0]


@pytest.mark.parametrize("tests", list(product(["成立", "不成立", "依据不足"], repeat=3)))
def test_all_progress_combinations(tests):
    result = progress(*tests)
    if tests.count("成立") == 3:
        assert result == "valuable"
    elif tests.count("不成立"):
        assert result == "no_value"
    else:
        assert result == "uncertain"


@pytest.mark.parametrize("order", [list(GROUPS), list(reversed(GROUPS))])
def test_paired_and_single_messages_identical_for_both_orders(tmp_path, order):
    def inspect(result, data, messages, info):
        fields = info.output_tools[0].parameters_json_schema
        prompt = messages[0].parts[0].content
        tools = [t.name for t in info.function_tools]
        props = fields["properties"]
        if "selected" in props:
            assert ("responses" in props) == ("review" in data) == ("respond_to" in data) == group.feedback
            assert ("options" in props) == ("if_stop" in props) == group.compare
            assert ("独立监控" in prompt) == group.feedback
            assert ("比较实际可行行动" in prompt) == group.compare
            assert not tools
            received.append((data, prompt, fields))
        elif "reviewed_stage" in props:
            assert "review" not in data and "outcomes" not in str(fields)
            assert "比较实际可行行动" not in prompt and "独立监控" not in prompt
            assert tools == ["search_guidelines"]
        elif "findings" in props:
            assert not tools and "options" not in data and "review" not in data
        else:
            assert not {"review", "options", "methods", "responses"}.intersection(data)
        return result
    ct = _StubCTSession()
    results = {}
    with PairedRun(uuid4().hex) as pair:
        for mode in order:
            group = GROUPS[mode]
            received = []
            paired = run(mode, inspect, ct=ct, paired=pair, output_dir=tmp_path)
            single = run(mode, inspect, ct=_StubCTSession())
            results[mode] = paired
            assert paired.metacognition == single.metacognition
            if group.usual:
                assert not received and paired.arbitration_rounds
            else:
                assert received[0] == received[1]
                assert len(paired.metacognition.states) == 1
                assert bool(paired.metacognition.reviews) == group.feedback
                if group.feedback:
                    assert paired.metacognition.reviews[0].results == {"F1": "not_applicable"}
    assert len(ct.observations) == 10
    assert len({t.run_id for t in results.values()}) == 5
    calls = [c for t in results.values() for c in t.metrics.llm_calls if not c.shared_from]
    for label in ("pulmonology", "radiology", "rheumatology", "chair:synthesis:1", "independent:review:1"):
        assert sum(c.label == label for c in calls) == 1


def task(**kwargs):
    return dict(dict(id="t1", issue_ids=["I1"], method="verify", owner="pulmonology", sources=["S1"],
                     question="暴露起点与症状先后有无记录？", purpose="主持人私有用途"), **kwargs)


def _continue(result, t):
    result.update(selected=[t], stop_reason="")
    if "options" in result:
        result.update(selected=["t1"], options=[
            dict(task=t, outcomes=["未发给专科的假定结果"], inconclusive="仍须补问", advantage_over_stop="可纠正时序"),
            dict(task=task(id="t2", owner="chair"), outcomes=["重新分析"], inconclusive="未知",
                 advantage_over_stop="核对疑点", rejection="现有转述无法回答")
        ])
    return result


def _confirmed_test_model(events, fail):
    normal = _specialist_model("pulmonology")

    def respond(messages, info):
        fields = info.output_tools[0].parameters_json_schema["properties"]
        if "updated_opinion" not in fields:
            return normal.function(messages, info)
        sent = str(messages)
        assert "暴露起点与症状" in sent and "主持人私有用途" not in sent
        assert "未发给专科的假定结果" not in sent and "独立异议标志" not in sent
        events.append("dispatched")
        if fail == "dispatch" and events.count("dispatched") == 1:
            raise RuntimeError("dispatch")
        return ModelResponse(parts=[ToolCallPart("final_result", {
            "responses": [dict(query_id="v1.1", target_specialty="pulmonology", status="not_recorded",
                               answer="首次记载并非暴露起点，先后未知。")],
            "updated_opinion": {"clinical_summary": "暴露起点未知，需复核。"},
        })])
    return FunctionModel(respond)


@pytest.mark.parametrize("fail", ["dispatch", "receipt", "final", None])
def test_feedback_selection_last_receipt_recovery_and_conflicts(tmp_path, fail):
    events = []

    def hook(result, data, messages, info):
        if "reviewed_stage" in result:
            events.append("synthesis")
            result["issues"].append(dict(id="I2", question="是否有暴露", affects=["病因排序"],
                                         reason="有记录", status="open"))
            if data["version"] == 1:
                result.update(plan_if_stop="依据首次记录，暂考虑暴露早于症状。")
            else:
                assert data["required_uptake"] == [
                    dict(activity_id="v1.1", issue_id=key) for key in ["I1", "I2"]
                ]
                assert data["activities"][0]["responses"][0]["status"] == "not_recorded"
                assert "起点未知" in data["opinions"]["pulmonology"]["clinical_summary"]
                if fail == "receipt" and events.count("synthesis") == 2:
                    raise RuntimeError("receipt")
                result.update(update_reason="撤回无依据的先后推断，保留暴露事实",
                              uptake=[dict(activity_id="v1.1", issue_id=k, effect=v)
                                      for k, v in [("I1", "起点仍未知"), ("I2", "仍有暴露记录")]])
                result["issues"][0].update(status="external", revisit="核实暴露起点后重评")
                result["issues"][1].update(status="resolved")
                result.update(focus=None)
        if "findings" in result:
            assert "未发给专科的假定结果" not in str(data)
            f = result["findings"][0]
            result["findings"].append(dict(f, id="F2", issue_id="I2"))
            if data["before"] is None:
                f.update(needs_response=True, risks=["独立异议标志"])
            else:
                yes = dict(verdict="成立", reason="纠正时序", sources=["v1.1"])
                f.update(status="changed", change="撤回时间主张", relevance=yes, validity=yes, materiality=yes,
                         risks=["暴露程度仍未核实"])
        if "selected" in result:
            if data["state"]["version"] == 1:
                assert data["review"]["findings"][0]["risks"] == ["独立异议标志"]
                result.update(responses=[dict(finding_id="F1", disposition="partial", sources=["S1"],
                                             rationale="核实先后，保留暴露", residual_risk="时序未知",
                                             requires_revision=True)], revision="核对时序并修正无依据部分")
                _continue(result, task(issue_ids=["I1", "I2"]))
            else:
                assert data["remaining_batches"] == 0
                result["resource_limited"] = True
        if "reopen" in result:
            events.append("final")
            if fail == "final" and events.count("final") == 1:
                raise RuntimeError("final")
        return result

    def attempt():
        with checkpoint_calls(tmp_path / "journal", mode="full", shared_labels=frozenset()):
            return run(hook=hook, budget=MetaBudget(max_batches=1), output_dir=tmp_path,
                       overrides={"pulmonology": _confirmed_test_model(events, fail)})
    if fail:
        with pytest.raises(RuntimeError, match=fail):
            attempt()
        assert not (tmp_path / "full").exists()
    trace = attempt()
    assert events.count("dispatched") == (2 if fail == "dispatch" else 1)
    assert events.count("synthesis") == (3 if fail == "receipt" else 2)
    audit = trace.metacognition
    assert len(audit.states) == 2 and len(audit.activities) == 1
    assert audit.stop_kind == "resource_limited" and audit.reviews[1].results == {"F1": "valuable", "F2": "unchanged"}
    assert audit.reviews[1].findings[0].risks
    assert trace.initial_opinions != trace.latest_opinions
    assert "未知" in trace.decision.narrative_report_md
    assert "独立异议" not in trace.decision.narrative_report_md
    assert trace.metrics.new_llm_requests < trace.metrics.total_llm_requests if fail else not any(
        c.restored for c in trace.metrics.llm_calls)
    for edit in (
        lambda a: a["states"][1].update(uptake=[]), lambda a: a["states"][0]["facts"].update(X="非法"),
        lambda a: a["choices"][0].update(state_version=2), lambda a: a.update(activities=[]),
        lambda a: a["reviews"][1]["results"].update(F2="valuable"),
        lambda a: a["choices"][0]["proposal"].update(responses=[]),
    ):
        raw = trace.model_dump(mode="json")
        edit(raw["metacognition"])
        with pytest.raises(ValueError):
            MDDTrace.model_validate(raw)


def test_disabled_method_removed_in_actual_schema_and_failed_selection_retried():
    def hook(result, data, messages, info):
        if "selected" in result:
            assert "premise" not in data["methods"]
            assert "premise" not in str(info.output_tools) and "withdraw" not in str(info.output_tools)
            if "execution_limit" not in data:
                return _continue(result, task(owner="pathology"))
            assert "参会" in data["execution_limit"]
        return result
    trace = run("base", hook, budget=MetaBudget(strategies=("verify",)))
    assert len(trace.metacognition.choices[0].rejected_attempts) == 1
    assert not trace.metacognition.activities and not trace.metrics.recheck_calls_by_specialty

    def empty(result, data, messages, info):
        if "selected" in result:
            assert data["methods"] == {}
            assert "Task" not in str(info.output_tools)
        return result
    run("full", empty, budget=MetaBudget(strategies=()))


def test_budget_zero_unsafe_return_and_reselection_exhaustion(tmp_path):
    def hook(result, data, messages, info):
        if "selected" in result:
            assert data["remaining_batches"] == 0
        if "reopen" in result:
            return dict(reopen="新证据足以推翻原判断")
        return result
    with pytest.raises(ValueError, match="剩余额度"):
        run(hook=hook, budget=MetaBudget(max_batches=0), output_dir=tmp_path)
    attempts = []

    def bad_choice(result, data, messages, info):
        if "selected" in result:
            attempts.append(data)
            return _continue(result, task(owner="radiology"))
        return result
    with pytest.raises(ValueError, match="重选上限"):
        run("base", bad_choice, budget=MetaBudget(max_reselect=1), output_dir=tmp_path)
    assert len(attempts) == 2 and "execution_limit" in attempts[-1]
    assert not list(tmp_path.rglob("*decision.json"))


def test_empty_change_not_valuable_and_safety_retries_exhausted(tmp_path):
    def hook(result, data, messages, info):
        if "findings" in result:
            result["findings"][0]["sources"] = ["private"]
        return result
    from pydantic_ai.exceptions import UnexpectedModelBehavior
    with pytest.raises(UnexpectedModelBehavior):
        run(hook=hook, output_dir=tmp_path)
    assert not list(tmp_path.rglob("*decision.json"))


@pytest.mark.parametrize("actual", [False, True])
def test_revision_requires_real_change_and_preserves_disagreement(actual):
    def hook(result, data, messages, info):
        if "findings" in result:
            result["findings"][0]["needs_response"] = True
        if "selected" in result:
            first = data["state"]["version"] == 1
            result.update(responses=[dict(finding_id="F1", disposition="accept" if first else "disagree",
                                          rationale="依据原始记录", sources=["S1"], residual_risk="未确认时序",
                                          requires_revision=first)])
            if first:
                result.update(revision="保留暴露史，撤回先后关系", stop_reason="")
        if "reviewed_stage" in result and data["version"] == 2:
            assert "撤回先后关系" in data["revision"]
            if actual:
                result["limits"].append("暴露记载时点不能用于判断起点")
        return result
    if actual:
        trace = run("feedback", hook)
        assert len(trace.metacognition.states) == 2
        assert not trace.metacognition.activities
        assert trace.metacognition.choices[-1].proposal.responses[0].disposition == "disagree"
    else:
        from pydantic_ai.exceptions import UnexpectedModelBehavior
        with pytest.raises(UnexpectedModelBehavior):
            run("feedback", hook)


def test_strategy_switch_and_accepted_correction_only_in_feedback_arms(tmp_path):
    facts = []

    def hook(result, data, messages, info):
        if result is None:
            if "scope" in info.output_tools[0].parameters_json_schema["properties"]:
                return dict(scope="客观观察", interpretation="专科意见仅限观察层面",
                            disagreement="病因仍有分歧", sources=["S1"])
            assert "S1" not in str(data)
            assert "pulmonology" not in str(data)
            assert "actions" not in data and not info.function_tools
            return dict(ordering="仍并列", dependencies="撤去后缺少核实依据", action_conditions="需外部资料", sources=["R2"])
        if "findings" in result:
            if data["before"] is None:
                result["findings"][0].update(needs_response=True, risks=["错把观察当病因"])
        if "selected" in result and data.get("review"):
            version = data["state"]["version"]
            if version == 1:
                result.update(responses=[dict(finding_id="F1", disposition="accept", rationale="先澄清",
                                              sources=["S1"], requires_revision=False)])
                return _continue(result, task(method="clarify", owner="chair"))
            if version == 2:
                return _continue(result, task(method="premise", owner="chair", withdraw=["S1"], independent=True))
        if "reviewed_stage" in result and data["version"] > 1:
            action = data["activities"][-1]
            assert data["required_uptake"] == [dict(activity_id=action["id"], issue_id="I1")]
            facts.append(data["facts"])
            result["uptake"] = [dict(activity_id=action["id"], issue_id="I1", effect="仅属解释，不增加患者事实")]
            if data["version"] == 2:
                assert "仅限观察" in action["analysis"]["interpretation"]
                result["limits"].append("意见仅限于观察层面")
            else:
                assert action["analysis"]["ordering"] == "仍并列"
                result.update(plan_if_stop="病因依据仍弱，尚需核实暴露史。")
        return result
    with PairedRun(uuid4().hex) as p:
        full = run("full", hook, paired=p, output_dir=tmp_path)
        base = run("base", hook, paired=p, output_dir=tmp_path)
    assert [a.task.method for a in full.metacognition.activities] == ["clarify", "premise"]
    assert len(base.metacognition.states) == 1
    assert facts == [base.metacognition.states[0].facts] * 2
    assert base.decision.stage_rationale != full.decision.stage_rationale


def test_ct_session_followup_is_private_replayed_and_used_at_the_next_version(tmp_path):
    ct = _StubCTSession()
    rad = _specialist_model("radiology")
    calls = []

    def radiology(messages, info):
        reply = rad.function(messages, info)
        if "updated_opinion" in info.output_tools[0].parameters_json_schema["properties"]:
            if reply.parts[0].tool_name == "final_result":
                reply.parts[0].args["responses"][0]["query_id"] = "v1.1"
                calls.append("actual")
        return reply

    def hook(result, data, messages, info):
        if "selected" in result and data.get("review") and data["state"]["version"] == 1:
            return _continue(result, task(owner="radiology", question="有无小叶中心结节？", intent="verify_conflict"))
        if "reviewed_stage" in result and data["version"] == 2:
            assert "CT11" in data["facts"]
            assert data["activities"][0]["responses"][0]["status"] == "excluded"
            assert "No centrilobular nodules" not in str(data)
            result.update(uptake=[dict(activity_id="v1.1", issue_id="I1", effect="已核实")])
        return result

    with PairedRun(uuid4().hex) as p:
        for mode in ("feedback", "base", "full"):
            trace = run(mode, hook, paired=p, ct=ct, output_dir=tmp_path,
                        overrides={"radiology": FunctionModel(radiology)})
            assert len(trace.raw_ct_observations) == (10 if mode == "base" else 11)
            assert trace.metacognition.states[0].source_groups["CT1"] == "本次胸部CT"
            if mode != "base":
                assert trace.metacognition.activities[0].observations == ["CT11"]
                assert trace.metacognition.states[-1].source_groups["CT11"] == "本次胸部CT"
    assert len(ct.observations) == 10 and len(calls) == 2


def test_actual_schema_accepts_nonempty_named_counterevidence():
    def hook(result, data, messages, info):
        if "reviewed_stage" in result:
            field = info.output_tools[0].parameters_json_schema["properties"]["opposing_fact_ids"]
            assert field["type"] == "object" and "enum" not in field
            assert "R2" in field["additionalProperties"]["items"]["enum"]
            result.update(opposing_fact_ids={"病因方向": ["R2"]}, ordered_diagnoses=[dict(
                diagnosis="病因方向", priority="secondary", rationale="症状支持，仍需核实",
                supporting_fact_ids=["S1"], supporting_specialties=["pulmonology"])])
        return result

    trace = run("base", hook)
    assert trace.metacognition.states[0].opposing_fact_ids == {"病因方向": ["R2"]}


def test_no_new_ct_when_probe_budget_is_zero():
    def hook(result, data, messages, info):
        if "selected" in result:
            assert data["ct_probes_per_recheck"] == 0
            if "execution_limit" not in data:
                return _continue(result, task(owner="radiology", intent="verify_conflict"))
            assert "补充观察额度为零" in data["execution_limit"]
        return result

    ct = _StubCTSession()
    trace = run("base", hook, ct=ct, max_ct_probes=0)
    assert trace.metrics.ct_probes_pass1 == 9 and trace.metrics.ct_probes_pass2 == 0


def test_return_from_final_carries_new_diagnostic_guidelines_and_retains_clinical_limits():
    original = models()["chair"]
    checks = []

    def respond(messages, info):
        fields = info.output_tools[0].parameters_json_schema["properties"]
        if "reopen" in fields and "reopened" not in checks:
            if len(messages) == 1:
                return ModelResponse(parts=[ToolCallPart("search_guidelines", {
                    "query": "核实诊断标准", "disease_domains": ["通用ILD"]})])
            checks.append("reopened")
            return ModelResponse(parts=[ToolCallPart("final_result", {"reopen": "重新核实人群标准"})])
        answer = original.function(messages, info)
        sent = str(messages)
        if "selected" in fields and not checks:
            answer.parts[0].args["deferred"] = [dict(issue_id="I1", reason="需随访记录", revisit="再次问诊")]
        if checks:
            if "reviewed_stage" in fields:
                assert "chk-wf-01" in sent and "ATS/ERS ILD diagnosis" in sent
                checks.append("seen")
            if "reopen" in fields:
                assert "需随访记录" in sent
                checks.append("conditions")
        return answer

    def independent(messages, info):
        answer = original.function(messages, info)
        if "seen" in checks:
            assert "ATS/ERS ILD diagnosis" in str(messages)
            answer.parts[0].args["findings"][0]["sources"] = ["chk-wf-01"]
            checks.append("checked")
        return answer

    trace = run(overrides={"chair": FunctionModel(respond), "independent": FunctionModel(independent)})
    assert checks == ["reopened", "seen", "checked", "conditions"]
    assert trace.metacognition.reopened[0].retrieval_indices == [0]
    assert trace.metacognition.states[-1].guideline_ids == ["chk-wf-01"]
    assert "chk-wf-01" not in trace.metacognition.states[-1].facts


def test_superseded_sources_can_be_audited_but_cannot_support_diagnosis():
    events = []
    def hook(result, data, messages, info):
        if "selected" in result and data["state"]["version"] == 1:
            return _continue(result, task())
        if "reviewed_stage" in result and data["version"] == 2:
            assert "before:S1" in data["prior_facts"] and "S1" not in data["facts"]
            result["uptake"] = [dict(activity_id="v1.1", issue_id="I1", effect="撤回不成立的推断")]
        if "findings" in result and data["before"]:
            assert "before:S1" in data["source_ids"]
            change = data["activities"][0]["signed_changes"]["pulmonology"]
            assert "case_id" not in str(change)
            assert change["before"]["clinical_summary"] != change["after"]["clinical_summary"]
            result["findings"][0]["sources"] = ["before:S1"]
        return result

    def pulmonary(messages, info):
        result = _confirmed_test_model(events, None).function(messages, info)
        if "updated_opinion" in result.parts[0].args:
            result.parts[0].args["updated_opinion"]["withdrawn_findings"] = [1]
        return result

    trace = run("feedback", hook, overrides={"pulmonology": FunctionModel(pulmonary)})
    assert trace.metacognition.reviews[-1].findings[0].sources == ["before:S1"]


def test_preserve_medication_history_and_correct_summary_before_synthesis():
    original = _specialist_model("pulmonology", has_hrct=False)
    visits = []

    def specialist(messages, info):
        answer = original.function(messages, info)
        visits.append(1)
        args = answer.parts[0].args
        history = "既往曾服用合成药 5 mg/d，现已停药。"
        args["clinical_summary"] = history if len(visits) == 1 else "曾用合成药，现已停药。"
        args["objective_findings"][0]["finding"] = history
        return answer

    trace = run(overrides={"pulmonology": FunctionModel(specialist)})
    assert len(visits) == 2
    op = trace.initial_opinions["pulmonology"]
    assert "5 mg/d" in op.objective_findings[0].statement
    assert "曾用合成药" in trace.decision.narrative_report_md
    assert "5 mg/d" not in trace.decision.narrative_report_md


@pytest.mark.parametrize("mode", list(GROUPS))
def test_model_facing_enums_have_compatible_types_and_complete_definitions(mode):
    def inspect(result, data, messages, info):
        for tool in [*info.output_tools, *info.function_tools]:
            root = tool.parameters_json_schema

            def visit(node):
                if isinstance(node, dict):
                    if "enum" in node:
                        types = dict(integer=int, string=str, array=list, object=dict, boolean=bool, number=(float, int))
                        assert node["enum"]
                        assert all(isinstance(item, types[node["type"]]) for item in node["enum"])
                    if "$ref" in node:
                        ref = node["$ref"]
                        assert ref.startswith("#/$defs/") and ref.split("/")[-1] in root["$defs"]
                    for child in node.values():
                        visit(child)
                if isinstance(node, list):
                    for child in node:
                        visit(child)
            visit(root)
        return result

    run(mode, inspect, ct=_StubCTSession())


def test_trace_requires_explicit_protocol_and_rejects_unrecognized_controls():
    record = run().model_dump()
    del record["protocol"]
    with pytest.raises(ValueError, match="protocol"):
        MDDTrace.model_validate(record)
    record["protocol"] = "unknown"
    with pytest.raises(ValueError, match="protocol"):
        MDDTrace.model_validate(record)
    record["protocol"] = PROTOCOL
    record["metacognition"]["retrieval_override"] = True
    with pytest.raises(ValueError, match="retrieval_override"):
        MDDTrace.model_validate(record)


def test_revision_without_new_task_cannot_simultaneously_stop(tmp_path):
    def choose(result, data, messages, info):
        if "selected" in result and data["state"]["version"] == 1:
            result["revision"] = "修正起始时间与记载时间混淆"
            if "execution_limit" in data:
                assert "二选一" in data["execution_limit"]
                result["stop_reason"] = ""
        if "reviewed_stage" in result and data["version"] == 2:
            result["limits"] = ["起点和首次记载日期不能等同。"]
        return result
    trace = run("base", choose, output_dir=tmp_path)
    decision = trace.metacognition.choices[0]
    assert len(decision.rejected_proposals) == 1 and decision.rejected_proposals[0].stop_reason
    assert not decision.proposal.stop_reason and decision.proposal.revision
    assert not trace.metacognition.activities and len(trace.metacognition.states) == 2
    data = trace.model_dump()
    data['metacognition']['choices'][0]['rejected_proposals'] = []
    with pytest.raises(ValueError, match="重选"):
        MDDTrace.model_validate(data)


@pytest.mark.parametrize("blocked", [True, False])
def test_last_choice_separates_details_from_mandatory_correction(tmp_path, blocked):
    from mdd_orchestrator.metacognition import UnresolvedRevision

    def inspect(result, data, messages, info):
        if "findings" in result:
            result["findings"][0]["needs_response"] = True
        if "selected" in result:
            fields = info.output_tools[0].parameters_json_schema["properties"]
            assert "blocked_by" in fields and "revision" not in fields
            assert fields["selected"]["maxItems"] == 0
            assert data["respond_to"] == ["F1"]
            result.update(responses=[dict(finding_id="F1", disposition="accept", sources=["S1"],
                                          rationale="核对事实与安排", requires_revision=blocked)])
            if blocked:
                result.update(blocked_by="原时序判断错误，无法按本版定稿", stop_reason="")
            else:
                result.update(handoff=["复核时分别询问首次接触及停止接触的时间。"])
        if "reopen" in result:
            assert not blocked and "分别询问" in str(data["clinical_limits"])
        return result
    if blocked:
        with pytest.raises(UnresolvedRevision):
            run(hook=inspect, budget=MetaBudget(max_batches=0), output_dir=tmp_path)
        assert not list(tmp_path.rglob("*_decision.json"))
    else:
        trace = run(hook=inspect, budget=MetaBudget(max_batches=0), output_dir=tmp_path)
        assert "分别询问" in trace.metacognition.choices[0].proposal.handoff[0]
