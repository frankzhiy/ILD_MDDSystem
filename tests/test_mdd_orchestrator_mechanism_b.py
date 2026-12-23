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
def test_mask_same_observation_and_use_only_real_response(status, independent, scope):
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
                        "action": "uncertain",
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
        elif "equivalent" in props:
            out = {"equivalent": False}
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
        independent and status == "excluded" and scope == "observation"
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
        assert "原有解释" not in str(payload)
