"""程序对齐、模型修订与逐版本读回应使用相同的临床边界。"""
import json

import pytest
from pydantic_ai.messages import ModelResponse, RetryPromptPart, ToolCallPart, ToolReturnPart, UserPromptPart
from pydantic_ai.models.function import FunctionModel

from configs.llm_config import LLMParams
from mdd_orchestrator.meta_audit import verify_trace
from mdd_orchestrator.metacognition import Team, _board, passages
from schemas.mdd_decision import MDDTrace
from schemas.metacognition import MetaAudit, MetaBudget, Synthesis
from tests.factories import make_guideline_result
from tests.meta_fixtures import models, synthesis
from tests.test_mdd_orchestrator_workflow import _StubRetriever
from tests.test_meta_strategies import make_state
from tests.test_metacognition import run


def _search():
    return ModelResponse(parts=[ToolCallPart("search_guidelines", {
        "query": "核实诊断标准", "disease_domains": ["通用ILD"]})])


def _replies(messages):
    return [str(p.content) for m in messages for p in m.parts
            if isinstance(p, (RetryPromptPart, ToolReturnPart)) and p.tool_name == "final_result"]


def _claim(fact, guide=None):
    return dict(diagnosis="待核方向", priority="secondary", rationale="需核实病程",
                supporting_specialties=["pulmonology"], supporting_fact_ids=[fact],
                cited_guidelines=[dict(chunk_id=guide, key_point="需综合判断")] if guide else [])


def test_synthesis_distinguishes_missing_links_from_external_focus():
    data = synthesis()
    data["issues"][0].update(status="external", revisit="补录病程后")
    with pytest.raises(ValueError, match="focus=I1.*null"):
        Synthesis.model_validate(data)
    data["focus"] = None
    Synthesis.model_validate(data)
    data["issues"][0]["linked"] = ["I2"]
    with pytest.raises(ValueError, match="I1.*linked.*I2"):
        Synthesis.model_validate(data)


def test_renamed_finding_does_not_look_like_loss_of_all_its_evidence():
    def hook(result, data, messages, info):
        if "reviewed_stage" in result:
            finding = _claim("S1")
            finding.pop("priority")
            finding["diagnosis"] = "原表述" if data["version"] == 1 else "更正后的表述"
            result["synthesis"]["established_phenotype"] = finding
        if "selected" in result and data["state"]["version"] == 1:
            result.update(stop_reason="", revision="更正病变性质")
        if "findings" in result and data["before"]:
            assert data["after"]["prior_support_links"]["原表述"] == {
                "still_cited": ["S1"], "no_longer_cited": [],
            }
            assert "lost_support" not in data["after"]
        return result

    trace = run("full", hook)
    assert trace.metacognition.states[-1].lost_support == {"原表述": ["S1"]}
    verify_trace(trace)


def test_filling_citation_filename_is_not_a_clinical_revision():
    retries = []

    def hook(result, data, messages, info):
        if "reviewed_stage" in result:
            result["ordered_diagnoses"] = [_claim("S1", "chk-wf-01")]
            if data["version"] == 2:
                retries.extend(_replies(messages))
                if retries:
                    result["limits"] = ["原文不能确定起病时间。"]
        if "selected" in result and data["state"]["version"] == 1:
            result.update(stop_reason="", revision="澄清时间限制")
        return result

    model = models(hook)["chair"]

    def chair(messages, info):
        if "reviewed_stage" in info.output_tools[0].parameters_json_schema["properties"]:
            data = json.loads(next(p.content for m in messages for p in m.parts if isinstance(p, UserPromptPart)))
            if data["version"] == 1 and len(messages) == 1:
                return _search()
        return model.function(messages, info)

    trace = run("full", hook, overrides={"chair": FunctionModel(chair)})
    assert len(retries) == 1 and "实际修改" in retries[0]
    verify_trace(trace)


def test_renaming_an_issue_is_not_a_revision_but_correcting_a_finding_is():
    retries = []

    def hook(result, data, messages, info):
        if "selected" in result and data["state"]["version"] == 1:
            result.update(stop_reason="", revision="区分记录日期与实际起点")
        if "reviewed_stage" in result and data["version"] == 2:
            result["issues"][0]["question"] += "？"
            retries.extend(_replies(messages))
            if retries:
                result["synthesis"]["confirmed_key_findings"] = ["只能确认首次记录日期。"]
        return result

    trace = run("full", hook)
    assert len(retries) == 1 and "实际修改" in retries[0]
    assert trace.metacognition.states[-1].changes == {"判断与行动条件": ["已确认所见"]}
    MDDTrace.model_validate_json(trace.model_dump_json())


def test_renaming_an_issue_cannot_be_credited_as_progress_after_reopening():
    retries = []

    def hook(result, data, messages, info):
        if "reopen" in result and data["reviewed"]["version"] == 1:
            return dict(reopen="复核记录日期对时序判断的影响")
        if "reviewed_stage" in result and data["version"] == 2:
            result["issues"][0]["question"] += "？"
        if "findings" in result and data["before"]:
            assert not data["after"]["changes"]
            retries.extend(_replies(messages))
            if not retries:
                test = dict(verdict="成立", reason="已重写问题", sources=["S1"])
                result["findings"][0].update(status="changed", relevance=test, validity=test, materiality=test)
        return result

    trace = run("full", hook)
    assert len(retries) == 1 and "均未改变" in retries[0]
    assert trace.metacognition.reviews[-1].results == {"F1": "unchanged"}
    MDDTrace.model_validate_json(trace.model_dump_json())


def test_guideline_retained_by_issue_after_diagnosis_withdrawn_then_released():
    received = []

    def hook(result, data, messages, info):
        if "reviewed_stage" in result:
            received.append(("综合", data["version"], list(data["guidelines"])))
            if data["version"] == 1:
                result["ordered_diagnoses"] = [_claim("S1", "chk-wf-01")]
            elif data["version"] == 2:
                result["issues"][0]["sources"] = ["chk-wf-01"]
        elif "findings" in result:
            received.append(("监控", data["after"]["version"], list(data["guidelines"])))
        elif "selected" in result and data["state"]["version"] < 3:
            result.update(stop_reason="", revision="核实引文实际支持的判断及范围")
        return result

    original = models(hook)["chair"]

    def chair(messages, info):
        if "reviewed_stage" in info.output_tools[0].parameters_json_schema["properties"]:
            data = json.loads(next(p.content for m in messages for p in m.parts if isinstance(p, UserPromptPart)))
            if data["version"] == 1 and len(messages) == 1:
                return _search()
        return original.function(messages, info)

    trace = run(hook=hook, overrides={"chair": FunctionModel(chair)})
    verify_trace(MDDTrace.model_validate_json(trace.model_dump_json()))
    assert received == [
        ("综合", 1, []), ("监控", 1, ["chk-wf-01"]),
        ("综合", 2, ["chk-wf-01"]), ("监控", 2, ["chk-wf-01"]),
        ("综合", 3, ["chk-wf-01"]), ("监控", 3, []),
    ]
    assert trace.metacognition.states[1].ordered_diagnoses == []


def test_core_conflict_restored_before_accepting_synthesis_output():
    retries = []

    def hook(result, data, messages, info):
        if "reviewed_stage" in result:
            first = data["version"] == 1
            result["synthesis"]["updated_conflicts"] = [
                dict(conflict_id="C1", topic="起点", is_core=first, summary="起点仍有分歧", resolved=False)
            ]
            if not first:
                retries.extend(_replies(messages))
                if not retries:
                    from tests.admission_fixtures import assessment
                    result.update(reviewed_stage=3, admission=assessment("待核方向", "S1").model_dump(), ordered_diagnoses=[
                        _claim("S1") | dict(priority="primary")])
                else:
                    result["limits"] = ["现有材料不能解决核心分歧"]
        elif "selected" in result and data["state"]["version"] == 1:
            result.update(stop_reason="", revision="复核分歧对当前决定的影响")
        return result

    trace = run("base", hook)
    assert len(retries) == 1 and "未解核心分歧" in retries[0]
    assert trace.decision.final_stage == 1 and trace.conflicts[0].is_core
    verify_trace(trace)


@pytest.mark.parametrize("target", ["issue", "diagnosis"])
@pytest.mark.parametrize("source", ["fresh", "private", "discarded", "pediatric", "treatment", "blank"])
def test_guideline_scope_matches_synthesis_and_readback(source, target):
    state = make_state()
    retriever = _StubRetriever()
    result = retriever._result = make_guideline_result("guide")
    chunk = result.chunks[0]
    if source == "pediatric":
        chunk.meta.population = "儿科"
    elif source == "treatment":
        chunk.meta.clinical_stages = ("治疗与干预",)
    elif source == "blank":
        chunk.content = "  "
    if source == "private":
        state["retrieval_traces_by_role"]["pulmonology"] = [result]
    rejected = []
    candidate = synthesis()
    if target == "issue":
        candidate["issues"][0]["sources"] = ["guide"]
    else:
        candidate["ordered_diagnoses"] = [_claim("H1", "guide")]

    def chair(messages, info):
        if source not in ("private", "discarded") and len(messages) == 1:
            return _search()
        rejected.extend(_replies(messages))
        return ModelResponse(parts=[ToolCallPart("final_result", synthesis() if rejected else candidate)])

    team = Team(state, MetaAudit(budget=MetaBudget(), max_ct_probes=1, usual_rounds=1), retriever,
                {"chair": FunctionModel(chair)}, {"chair": LLMParams(max_steps=4)}, None, [])
    previous = None
    if source == "discarded":
        # 上版主持人看过但未采信的检索，不能凭历史缓存重新引用。
        state["retrieval_traces_by_role"]["chair"] = [result]
        team.role_models["chair"] = models()["chair"]
        board = _board(team.shared, [])
        team._sources(board, None, None)
        previous = team.synthesize(board, None, 1, "", "")
        team.role_models["chair"] = FunctionModel(chair)
    board = _board(team.shared, [])
    team._sources(board, previous, previous)
    assert not board["guidelines"]
    row = team.synthesize(board, previous, 2 if previous else 1, "", "")
    replay = passages(team.shared, [], Synthesis(**candidate), [], state["retrieval_traces_by_role"],
                      previous=previous)
    assert row.guideline_ids == sorted(replay) == (["guide"] if source == "fresh" else [])
    assert len(rejected) == (0 if source == "fresh" else 1)
    if rejected:
        assert "不可见" in rejected[0]


@pytest.mark.parametrize("when", ["initial", "recheck"])
def test_usual_replays_only_visible_guidelines_at_the_time_of_each_answer(when):
    from tests.test_mdd_orchestrator_workflow import _specialist_model

    original = _specialist_model("pulmonology", has_hrct=False)

    def specialist(messages, info):
        recheck = "updated_opinion" in info.output_tools[0].parameters_json_schema["properties"]
        if recheck == (when == "recheck") and len(messages) == 1:
            return _search()
        reply = original.function(messages, info)
        if recheck and when == "recheck":
            reply.parts[0].args["responses"][0]["cited_chunk_ids"] = ["chk-wf-01"]
        return reply

    def chair(result, data, messages, info):
        if "dispatched_queries" in result and data["next_round"] == 1:
            result["dispatched_queries"] = [dict(query_id="Q1", target_specialty="pulmonology",
                                                question="曾核实暴露起点吗？")]
        return result

    trace = run("usual", chair, overrides={"pulmonology": FunctionModel(specialist)})
    log = trace.metacognition
    assert log.initial_retrieval_counts["pulmonology"] == int(when == "initial")
    assert [r["pulmonology"] for r in log.usual_retrieval_counts] == [1, 1]
    verify_trace(MDDTrace.model_validate_json(trace.model_dump_json()))
    if when == "initial":
        # 初评召回过，但没有引用、也没有传给本轮专科。
        trace.arbitration_rounds[0].responses[0].cited_chunk_ids = ["chk-wf-01"]
    else:
        # 同一片段不能倒流到早于首次检索的轮次。
        log.usual_retrieval_counts[0]["pulmonology"] = 0
    with pytest.raises(ValueError, match="回执引用"):
        verify_trace(trace)


@pytest.mark.parametrize("clinical", [True, False])
def test_medication_cannot_use_an_id_prefix_as_a_proxy_for_reported_clinical_data(clinical):
    from tests.test_meta_final import _state, _run, _Retriever, _therapy, _draft, _answer

    shared, row = _state(stage=3)
    fid = "B42" if clinical else "S77"
    shared.source_facts[fid] = row.facts[fid] = "合成材料"
    shared.latest_opinions["pulmonology"].objective_findings[0].supporting_fact_ids.append(fid)
    shared.clinical_fact_ids = {fid} if clinical else set()
    retriever = _Retriever()
    attempts = []

    def respond(messages, info):
        if not retriever.calls:
            return ModelResponse(parts=[ToolCallPart("search_guidelines", dict(
                query="合成依据", disease_domains=["通用ILD"], clinical_stages=["治疗与干预"],
            ))])
        attempts.append(1)
        therapy = _therapy()
        therapy["medications"][0]["supporting_fact_ids"] = [fid]
        if len(attempts) == 2:
            therapy.update(medications=[], withholding_reason="缺少临床依据，待补充。")
        return _answer(dict(_draft(), treatment_guidance=therapy))

    result = _run(shared, row, respond, retriever)
    assert len(attempts) == (1 if clinical else 2)
    assert bool(result.decision.treatment_guidance.medications) is clinical
