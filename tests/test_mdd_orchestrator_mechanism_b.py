"""跨科同源证据、实际反事实输入与复核结果的隔离。"""

import json

import pytest
from pydantic_ai.messages import ModelResponse, ToolCallPart
from pydantic_ai.models.function import FunctionModel

from configs.llm_config import LLMParams
from mdd_orchestrator.boundary_probe import observation_index
from mdd_orchestrator.chair import _serialize_gating_payload, collect_board_fact_ids
from mdd_orchestrator.mechanism_b import (
    finalize_mechanism_b_falsification,
    plan_mechanism_b_falsification,
    review_conflicts,
    revise_affected_summaries,
)
from schemas.mdd_state import MergedEvidenceSummary, QueryResponse, SharedMDDState
from schemas.specialist_opinion import (
    DifferentialCandidate,
    ObjectiveFinding,
    SpecialistOpinion,
)


@pytest.mark.parametrize(
    "status", ["confirmed", "not_recorded", "excluded", "limited_by_exam"]
)
@pytest.mark.parametrize("independent", [True, False])
@pytest.mark.parametrize("scope", ["conditions", "observation"])
@pytest.mark.parametrize("action", ["retain", "limit", "correct", "uncertain"])
def test_mask_same_observation_and_use_only_real_response(status, independent, scope, action):
    support = "S1" if independent else "L2"
    state = SharedMDDState(
        case_id="03",
        active_specialties=["pulmonology", "rheumatology"],
        source_facts={
            "S1": "独立事实",
            "L1": "原始检测值",
            "L2": "转抄检测结果",
            "L3": "未引用事实",
        },
        latest_opinions={
            spec: SpecialistOpinion(
                case_id="03",
                specialty=spec,
                clinical_summary="原有诊断",
                differential_diagnoses=[
                    DifferentialCandidate(
                        diagnosis="已有证据的丙病",
                        support_strength="moderate",
                        supporting_fact_ids=[support],
                        rationale="有临床支持。",
                    )
                ],
                objective_findings=[
                    ObjectiveFinding(
                        dimension="检测", finding="多科转述", supporting_fact_ids=["L1"]
                    ),
                    ObjectiveFinding(
                        dimension="其他",
                        finding="其它所见",
                        supporting_fact_ids=["S1", "L2"],
                    ),
                ],
            )
            for spec in ["pulmonology", "rheumatology"]
        },
        merged_evidence=MergedEvidenceSummary(),
    )
    snapshots = []

    def respond(messages, info):
        data = json.loads(
            next(
                p.content
                for m in messages
                for p in m.parts
                if p.part_kind == "user-prompt"
            )
        )
        props = info.output_tools[0].parameters_json_schema["properties"]
        if "candidates" in props:
            assert len(data["observations"]) == 3
            assert all("supporting_fact_ids" not in e for e in data["observations"])
            schema = info.output_tools[0].parameters_json_schema
            keys = schema["$defs"]["CandidatePivotDraft"]["properties"]["evidence_id"]
            assert set(keys["enum"]) == {e["evidence_id"] for e in data["observations"]}
            item = next(i for i in data["observations"] if i["evidence_id"] == "L1")
            assert item["sources"] == ["pulmonology", "rheumatology"]
            candidate = {
                "evidence_id": "L1",
                "same_observation_ids": ["L2"],
                "claim": "原有诊断高度依赖检测结果。",
            }
            out = {"candidates": [candidate, {"evidence_id": "L2", "claim": "转述"}]}
        elif "assessments" in props:
            assert "假设下的乙病" not in str(data)
            out = {
                "assessments": [
                    {
                        "evidence_id": "L1",
                        "action": action,
                        "basis_ids": ["L1"],
                        "finding": "结果待核对。",
                        "affected_claim": "原有诊断",
                        "affects_primary": True,
                        "query_scope": scope,
                        "alternative": {
                            "diagnosis": "已有证据的丙病",
                            "evidence_ids": [support],
                        },
                        "query": {
                            "query_id": "Q1",
                            "target_specialty": "rheumatology",
                            "question": "该项结果属实吗？",
                        },
                    }
                ]
            }
        elif "candidate_1" in props:
            out = dict.fromkeys(props, False)
        else:
            snapshots.append(data)
            out = {
                "primary_etiology": "甲病"
                if "L1" in data["observations"]
                else "假设下的乙病",
                "anchor_stable": "L1" in data["observations"],
            }
        return ModelResponse(parts=[ToolCallPart("final_result", out)])

    plan = plan_mechanism_b_falsification(
        state,
        reading=None,
        model=FunctionModel(respond),
        independent_model=FunctionModel(respond),
        config=LLMParams(max_steps=4),
    )
    assert plan.probes_used == len(snapshots) == 2
    assert min(snapshots, key=lambda d: len(d["observations"]))["observations"] == {
        "S1": "独立事实"
    }
    assert "转述" not in str(snapshots) and "原有诊断" not in str(snapshots)
    assert plan.pivots[0].flipped_axes == ["primary_etiology", "anchor_stable"]
    (query,) = plan.dispatched_queries
    assert query.query_id == "B-L1" and query.intent == "verify_conflict"
    reply = QueryResponse(
        query_id=query.query_id,
        target_specialty=query.target_specialty,
        status=status,
        answer="实际答复",
        supporting_fact_ids=["L1"],
    )
    result = finalize_mechanism_b_falsification(
        plan, responses=[reply], dispatched=[query]
    )
    assert result.pivots[0].review == status
    assert bool(result.pivots[0].suggested_alternative) == (
        independent and (action in ("limit", "correct") or (status == "excluded" and scope == "observation"))
    )
    state.falsification_result = result
    state.conflicts = review_conflicts(result)
    assert not state.conflicts
    retained = (
        {"S1"}
        if status == "excluded" and scope == "observation"
        else {"S1", "L1", "L2"}
    )
    assert set(observation_index(state)) == retained - {"L2"}
    assert collect_board_fact_ids(state) == retained
    if len(retained) == 1:
        payload = _serialize_gating_payload(state)
        assert "原始检测值" not in str(payload) and "转抄检测结果" not in str(payload)
        assert bool(payload["revisions"][0]["alternative"]) == independent
    assert "假设下的乙病" not in str(_serialize_gating_payload(state))


def test_no_observations_no_speculative_calls():
    plan = plan_mechanism_b_falsification(SharedMDDState(case_id="03"), reading=None)
    assert plan.probes_used == 0 and not plan.dispatched_queries


@pytest.mark.parametrize(
    "action,basis,conflict",
    [
        ("uncertain", ["X"], False),
        ("retain", ["X"], False),
        ("correct", ["X"], False),
        ("limit", ["X"], False),
        ("withdraw", ["X"], False),
        ("withdraw", ["Y"], False),
        ("conflict", ["X"], False),
        ("conflict", ["Y"], True),
    ],
)
def test_reliability_intervention_requires_actual_evidence(action, basis, conflict):
    state = SharedMDDState(
        case_id="03",
        active_specialties=["pulmonology"],
        source_facts={"X": "原始记录", "Y": "另一份记录"},
        latest_opinions={
            "pulmonology": SpecialistOpinion(
                case_id="03",
                specialty="pulmonology",
                clinical_summary="原有解释",
                differential_diagnoses=[
                    DifferentialCandidate(diagnosis=name, rationale=why, supporting_fact_ids=["X"], support_strength="moderate")
                    for name, why in [("甲", "需修订的推断"), ("乙", "同一报告的独立依据")]
                ],
                objective_findings=[
                    ObjectiveFinding(
                        dimension="临床",
                        finding="专科引述",
                        supporting_fact_ids=["X", "Y"],
                    )
                ],
            )
        },
        merged_evidence=MergedEvidenceSummary(),
    )

    def respond(messages, info):
        data = json.loads(
            next(
                p.content
                for m in messages
                for p in m.parts
                if p.part_kind == "user-prompt"
            )
        )
        props = info.output_tools[0].parameters_json_schema["properties"]
        if "candidates" in props:
            out = {"candidates": [{"evidence_id": "X", "claim": "原有解释"}]}
        elif "assessments" in props:
            out = {
                "assessments": [
                    {
                        "evidence_id": "X",
                        "action": action,
                        "basis_ids": basis,
                        "finding": "核实的局限",
                        "affected_claim": "原判断的适用范围",
                        "affected_summaries": ["pulmonology"],
                        "affected_diagnoses": [{"specialty": "pulmonology", "diagnosis": "甲"}],
                        "affects_primary": True,
                    }
                ]
            }
        else:
            out = {
                "primary_etiology": "假想病因" if "X" in data["observations"] else "",
                "anchor_stable": False,
            }
        return ModelResponse(parts=[ToolCallPart("final_result", out)])

    plan = plan_mechanism_b_falsification(
        state,
        reading=None,
        model=FunctionModel(respond),
        independent_model=FunctionModel(respond),
    )
    assert plan.pivots[0].flipped and not plan.dispatched_queries
    result = finalize_mechanism_b_falsification(plan, responses=[], dispatched=[])
    state.falsification_result = result
    assert bool(review_conflicts(result)) == conflict
    assert ("X" not in observation_index(state)) == (
        action == "withdraw" and basis == ["Y"]
    )
    assert "Y" in observation_index(state)
    payload = _serialize_gating_payload(state)
    assert "假想病因" not in str(payload)
    if action in ("limit", "correct"):
        assert "原始记录" in str(payload["observations"])
        assert "核实的局限" in str(payload["revisions"])
        assert "核实的局限" not in observation_index(state)["X"].statement
        assert not any("evidence_id" in e for e in payload["observations"])
        assert "原有解释" not in str(payload)
        assert "同一报告的独立依据" in str(payload)
        assert "需修订的推断" not in str(payload)

    def sign(messages, info):
        request = str(messages)
        assert "原有解释" in request and "核实的局限" in request
        assert "假想病因" not in request and "原判断的适用范围" not in request
        return ModelResponse(parts=[ToolCallPart("final_result", {"clinical_summary": "修订后的本科意见"})])

    revised = revise_affected_summaries(
        state.latest_opinions, result, models={"pulmonology": FunctionModel(sign)}, configs={},
    )
    if result.pivots[0].assessment.action in ("limit", "correct", "withdraw"):
        assert result.previous_summaries == {"pulmonology": "原有解释"}
        assert revised["pulmonology"].clinical_summary == "修订后的本科意见"
        assert state.latest_opinions["pulmonology"].clinical_summary == "原有解释"
        assert revised["pulmonology"].objective_findings == state.latest_opinions["pulmonology"].objective_findings
    else:
        assert revised is state.latest_opinions and not result.previous_summaries


@pytest.mark.parametrize("action", ["correct", "retain"])
def test_verified_imaging_detail_replaces_the_old_observation_only_after_review(action):
    from types import SimpleNamespace
    from schemas.radiology_reading import HRCTPatternSynthesis, ObservationClarification

    original = ObjectiveFinding(dimension="分布", finding="双肺，累及特定区域", supporting_fact_ids=["CT2"])
    state = SharedMDDState(
        case_id="03", active_specialties=["radiology"], has_hrct=True,
        latest_opinions={"radiology": SpecialistOpinion(
            case_id="03", specialty="radiology", clinical_summary="影像科意见。", objective_findings=[original],
        )},
    )
    reading = SimpleNamespace(
        pattern_synthesis=HRCTPatternSynthesis(primary_pattern="无法归类"), unreported_attributes={},
        clarifications=[ObservationClarification(finding_number="1", observed="双肺可见", unspecified="区域关系")],
    )
    key, = observation_index(state)

    def respond(messages, info):
        data = json.loads(next(p.content for m in messages for p in m.parts if p.part_kind == "user-prompt"))
        props = info.output_tools[0].parameters_json_schema["properties"]
        if "candidates" in props:
            assert data["影像科逐项核对所见"][key]["实见"] == "双肺可见"
            out = {"candidates": [{"evidence_id": key, "claim": "原记载范围"}]}
        elif "assessments" in props:
            out = {"assessments": [{
                "evidence_id": key, "basis_ids": [key], "action": action,
                "finding": "局部范围未明确", "affected_claim": "不能据此推断病因", "affects_primary": True,
            }]}
        else:
            assert "影像科逐项核对所见" not in data
            assert "特定区域" not in str(data)
            assert data["observations"].get(key, "双肺可见") == "双肺可见"
            out = {"primary_etiology": "", "anchor_stable": False}
        return ModelResponse(parts=[ToolCallPart("final_result", out)])

    plan = plan_mechanism_b_falsification(
        state, reading=reading, model=FunctionModel(respond), independent_model=FunctionModel(respond),
    )
    assert "特定区域" in observation_index(state)[key].statement
    state.falsification_result = finalize_mechanism_b_falsification(plan, responses=[], dispatched=[])
    assert observation_index(state)[key].statement == "双肺可见"
    assert observation_index(state)[key].supporting_fact_ids == ["CT2"]
    assert "特定区域" in state.falsification_result.pivots[0].evidence.statement
    result = state.falsification_result
    assert result.baseline_corrections == {key: "双肺可见"}
    assert result.matches_baseline(list(observation_index(state).values()))
    assert not result.matches_baseline(result.observations)
    # 复核后正文与编号可能不变，但新的回填纠正了所见范围。
    state.verified_imaging = {(original.statement, ("CT2",)): "补阅后仅一侧可确认"}
    revised = observation_index(state)
    assert revised[key].statement == "补阅后仅一侧可确认"
    assert not result.matches_baseline(list(revised.values()))
    original.finding = "补阅后的新记录"
    assert not result.matches_baseline(list(observation_index(state).values()))
    assert "补阅后的新记录" in observation_index(state)[key].statement


@pytest.mark.parametrize("reason", ["已有答复", "预算", "不影响主要判断"])
def test_review_records_why_a_question_was_not_sent(reason):
    from schemas.mdd_state import ArbitrationRoundRecord, TargetedQuery

    query = TargetedQuery(query_id="Q", target_specialty="pulmonology", question="请核对已有记录。")
    state = SharedMDDState(
        case_id="03", active_specialties=["pulmonology"], source_facts={"F": "原始记录"},
        latest_opinions={"pulmonology": SpecialistOpinion(
            case_id="03", specialty="pulmonology", clinical_summary="临床意见",
            objective_findings=[ObjectiveFinding(dimension="病程", finding="已记录", supporting_fact_ids=["F"])],
        )},
    )
    if reason == "已有答复":
        state.arbitration_rounds = [ArbitrationRoundRecord(
            round_index=1, dispatched_queries=[query], responses=[
                QueryResponse(query_id="Q", target_specialty="pulmonology", status="confirmed",
                              answer="已核实。", supporting_fact_ids=["F"]),
            ],
        )]

    def respond(messages, info):
        props = info.output_tools[0].parameters_json_schema["properties"]
        if "candidates" in props:
            out = {"candidates": [dict(evidence_id="F", claim="病程依据")]}
        elif "assessments" in props:
            out = {"assessments": [dict(
                evidence_id="F", action="limit", basis_ids=["F"], finding="范围有限",
                affected_claim="病程判断", affects_primary=reason != "不影响主要判断", query=query.model_dump(),
            )]}
        else:
            out = dict(primary_etiology="病因甲", anchor_stable=True)
        return ModelResponse(parts=[ToolCallPart("final_result", out)])

    plan = plan_mechanism_b_falsification(
        state, reading=None, model=FunctionModel(respond), independent_model=FunctionModel(respond),
        max_queries=0 if reason == "预算" else 1,
    )
    assert not plan.dispatched_queries
    assert reason in plan.pivots[0].dispatch_reason


def test_two_claims_share_one_actual_reply_at_the_query_limit():
    state = SharedMDDState(
        case_id="03", active_specialties=["pulmonology"],
        source_facts={"S1": "病程", "S2": "暴露史"},
        latest_opinions={"pulmonology": SpecialistOpinion(
            case_id="03", specialty="pulmonology", clinical_summary="尚需核实",
            objective_findings=[ObjectiveFinding(dimension="病史", finding="待核对时序",
                                                  supporting_fact_ids=["S1", "S2"])],
        )},
    )

    def respond(messages, info):
        props = info.output_tools[0].parameters_json_schema["properties"]
        if "candidates" in props:
            out = dict(candidates=[dict(evidence_id=k, claim="核对时序") for k in state.source_facts])
        elif "assessments" in props:
            out = dict(assessments=[dict(
                evidence_id=k, action="uncertain", basis_ids=[k], finding="时间未明确",
                affected_claim="发病时间", affects_primary=True,
                query=dict(query_id=k, target_specialty="pulmonology", question="发病是否早于接触？"),
            ) for k in state.source_facts])
        else:
            out = dict(primary_etiology="病因甲", anchor_stable=True)
        return ModelResponse(parts=[ToolCallPart("final_result", out)])

    plan = plan_mechanism_b_falsification(
        state, reading=None, model=FunctionModel(respond), independent_model=FunctionModel(respond),
        max_queries=1,
    )
    query, = plan.dispatched_queries
    result = finalize_mechanism_b_falsification(
        plan, dispatched=plan.dispatched_queries, responses=[QueryResponse(
            query_id=query.query_id, target_specialty="pulmonology", status="not_recorded",
            answer="时间未记录。",
        )],
    )
    assert len(result.pivots) == 2
    assert all(p.query_id == query.query_id and p.review == "not_recorded" and not p.withdrawn
               for p in result.pivots)


def test_no_selection_preserves_inventory_and_distinguishes_budget_and_no_observations():
    state = SharedMDDState(case_id="03")
    empty = plan_mechanism_b_falsification(state, reading=None)
    assert empty.skip_reason and empty.observations == []
    state.source_facts = {"X": "已回报"}
    state.latest_opinions = {"pulmonology": SpecialistOpinion(
        case_id="03", specialty="pulmonology", clinical_summary="有所见",
        objective_findings=[ObjectiveFinding(dimension="化验", finding="已回报", supporting_fact_ids=["X"])],
    )}
    zero = plan_mechanism_b_falsification(state, reading=None, max_pivots=0)
    assert zero.skip_reason and not zero.probes_used
    def respond(messages, info):
        return ModelResponse(parts=[ToolCallPart("final_result", {"candidates": []})])
    plan = plan_mechanism_b_falsification(state, reading=None, model=FunctionModel(respond))
    result = finalize_mechanism_b_falsification(plan, dispatched=[], responses=[])
    assert len({zero.skip_reason, empty.skip_reason, result.skip_reason}) == 3
    assert result.skip_reason and not result.triggered and result.baseline_state is None
    assert result.observations == zero.observations == list(observation_index(state).values())
