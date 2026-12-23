"""mdd_orchestrator/mechanism_c.py：尺子 1 解耦分桶、最坏情况翻转与三态锁死测试。"""

from __future__ import annotations

import json

import pytest

from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from configs.llm_config import LLMParams
from mdd_orchestrator.mechanism_c import determine_locked_stage, run_mechanism_c_gating
from schemas.mdd_state import (
    ConflictRecord,
    DiagnosticConclusion,
    GlobalEvidenceGap,
    MergedEvidenceSummary,
    SharedMDDState,
)
from schemas.specialist_opinion import (
    DifferentialCandidate,
    ObjectiveFinding,
    SpecialistOpinion,
)
from tools.ragflow.retrieve import RetrievalFilter, RetrievalResult


class _StubRetriever:
    def retrieve(
        self, query: str, filt: RetrievalFilter | None = None
    ) -> RetrievalResult:
        del filt
        return RetrievalResult(
            query=query, chunks=[], applied_stage="strict", matched_document_count=0
        )


def _make_state_with_gaps(
    *,
    true_gaps: list[str],
    pending_gaps: list[str] = (),
    strength: str = "strong",
) -> SharedMDDState:
    return SharedMDDState(
        case_id="03",
        active_specialties=["pulmonology", "rheumatology"],
        has_hrct=False,
        latest_opinions={
            "pulmonology": SpecialistOpinion(
                case_id="03",
                specialty="pulmonology",
                clinical_summary="抗 PL-7 阳性抗合成酶综合征相关 ILD",
                objective_findings=[
                    ObjectiveFinding(
                        dimension="抗体",
                        finding="抗 PL-7 强阳性",
                        supporting_fact_ids=["P1"],
                    )
                ],
                differential_diagnoses=[
                    DifferentialCandidate(
                        diagnosis="抗合成酶综合征相关ILD",
                        support_strength=strength,  # type: ignore[arg-type]
                        supporting_fact_ids=["P1"],
                        rationale="抗 PL-7 强阳性",
                    )
                ],
            ),
        },
        source_facts={"P1": "抗 PL-7 强阳性"},
        merged_evidence=MergedEvidenceSummary(
            working_diagnosis=DiagnosticConclusion(
                diagnosis="抗合成酶综合征相关ILD",
                priority="primary",
                support_strength=strength,
                rationale="抗 PL-7 强阳性",
                supporting_fact_ids=["P1"],
                supporting_specialties=["pulmonology"],
            ),
            true_gaps=[
                GlobalEvidenceGap(item=g, reason_needed="待补") for g in true_gaps
            ],
            pending_gaps=[
                GlobalEvidenceGap(item=g, is_pending=True, reason_needed="在途")
                for g in pending_gaps
            ],
        ),
    )


def test_determine_locked_stage_rules() -> None:
    assert (
        determine_locked_stage(
            anchor_stable=False,
            has_moderate_or_strong_candidate=True,
            has_unresolved_core_conflict=False,
            minimal_flipping_set=[],
        )[0]
        == 2
    )
    assert (
        determine_locked_stage(
            anchor_stable=True,
            has_moderate_or_strong_candidate=False,
            has_unresolved_core_conflict=False,
            minimal_flipping_set=[],
        )[0]
        == 1
    )
    assert (
        determine_locked_stage(
            anchor_stable=True,
            has_moderate_or_strong_candidate=True,
            has_unresolved_core_conflict=True,
            minimal_flipping_set=[],
        )[0]
        == 2
    )
    assert (
        determine_locked_stage(
            anchor_stable=True,
            has_moderate_or_strong_candidate=True,
            has_unresolved_core_conflict=False,
            minimal_flipping_set=["抗Scl-70抗体"],
        )[0]
        == 2
    )
    assert (
        determine_locked_stage(
            anchor_stable=True,
            has_moderate_or_strong_candidate=True,
            has_unresolved_core_conflict=False,
            minimal_flipping_set=[],
        )[0]
        == 3
    )


def _run(
    state, buckets, *, changes=lambda items: False, mismatch=False, missing_once=False
):
    partition_calls = 0

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal partition_calls
        props = info.output_tools[0].parameters_json_schema["properties"]
        payload = json.loads(
            next(
                p.content
                for m in messages
                for p in m.parts
                if p.part_kind == "user-prompt"
            )
        )
        if "items" in props:
            partition_calls += 1
            items = [
                {
                    "item": g,
                    "gap_id": "temp",
                    "source_items": [g],
                    "bucket": bucket,
                    "finding": g,
                    "result": "阳性",
                    "feasibility": "床旁评估。",
                    "urgent": g == "急症排查",
                    "rationale": "检查目的。",
                }
                for g, bucket in buckets.items()
            ]
            anchor = state.merged_evidence.working_diagnosis
            out = {
                "review": {
                    "diagnosis": anchor.diagnosis,
                    "support_strength": anchor.support_strength,
                    "supporting_ids": ["P1"],
                    "discriminating_ids": ["P1"],
                    "opposing_ids": [],
                    "competing_ids": ["P1"] if mismatch else [],
                    "rationale": anchor.rationale,
                }
                if anchor and anchor.support_strength != "weak"
                else None,
                "items": items[1:] if missing_once and partition_calls == 1 else items,
            }
        elif "primary_etiology" in props:
            extra = payload.get("additional_observations", [])
            assert all(set(o) == {"finding", "result"} for o in extra)
            assert "检查目的" not in str(payload) and "抗合成酶综合征" not in str(
                payload
            )
            out = {
                "imaging_pattern": ("UIP型" if extra else "NSIP型")
                if state.has_hrct
                else None,
                "primary_etiology": "其他病因" if mismatch else "抗合成酶综合征相关ILD",
                "anchor_stable": not changes({o["finding"] for o in extra}),
            }
        elif "equivalent" in props:
            out = {"equivalent": False}
        elif "treatment_guidance" in props and "final_stage" not in props:
            out = {
                "treatment_guidance": {
                    "core_strategy": "观察。",
                    "withholding_reason": "等候结果。",
                    "pre_treatment_safety": "暂缓。",
                    "supportive_and_comorbidity_care": "评估氧合。",
                    "monitoring_and_followup": "定期复查。",
                }
            }
        elif "basic_gap_ids" in props:
            options = payload["gating_constraints"]["basic_options"]
            out = {"basic_gap_ids": list(options)[:1]}
        else:
            assert "recommended_workups" not in props
            out = {"differentials": []}
        return ModelResponse(parts=[ToolCallPart("final_result", out)])

    result = run_mechanism_c_gating(
        state,
        model=FunctionModel(respond),
        independent_model=FunctionModel(respond),
        config=LLMParams(max_steps=5),
        retriever=_StubRetriever(),
    )
    assert partition_calls == (2 if missing_once else 1)
    return result


def test_partition_complete_and_safety_goes_to_treatment():
    state = _make_state_with_gaps(
        true_gaps=["严重度", "不耐受", "急症排查"], pending_gaps=["在途检查"]
    )
    res = _run(
        state,
        {
            "严重度": "auxiliary",
            "不耐受": "infeasible",
            "在途检查": "treatment_safety",
            "急症排查": "treatment_safety",
        },
        missing_once=True,
    )
    assert res.decision.final_stage == 3 and res.audit.probes_used == 1
    assert res.decision.conclusions == [state.merged_evidence.working_diagnosis]
    assert [w.item for w in res.decision.recommended_workups] == ["急症排查"]
    assert (
        "追踪已送检结果：在途检查"
        in res.decision.treatment_guidance.pre_treatment_safety
    )
    assert all(not g.worst_case_hypothesis for g in res.audit.partitioned_gaps)


def test_loss_of_support_without_change_of_name_locks_only_decisive_pending_test():
    state = _make_state_with_gaps(
        true_gaps=["甲", "急症排查", "乙"], pending_gaps=["丙"]
    )
    res = _run(
        state,
        {
            "甲": "diagnostic",
            "乙": "diagnostic",
            "急症排查": "treatment_safety",
            "丙": "diagnostic",
        },
        changes=lambda items: "丙" in items,
    )
    assert res.decision.final_stage == 2
    assert res.audit.minimal_flipping_set == ["丙"]
    assert [w.item for w in res.decision.recommended_workups] == [
        "急症排查",
        "追踪已送检结果：丙",
    ]
    assert res.audit.probes_used == 4 and not res.audit.joint_worst_case_checked


def test_joint_flip_removes_redundant_gap_and_retains_joint_trace():
    names = ["甲", "乙", "丙"]
    state = _make_state_with_gaps(true_gaps=names)
    res = _run(
        state,
        dict.fromkeys(names, "diagnostic"),
        changes=lambda items: {"乙", "丙"} <= items,
    )
    assert res.decision.final_stage == 2
    assert res.audit.minimal_flipping_set == ["乙", "丙"]
    assert res.audit.joint_worst_case_flipped
    assert [p.gap_id for p in res.audit.joint_probes] == ["G1+G2+G3", "G2+G3"]
    assert [w.item for w in res.decision.recommended_workups] == ["乙", "丙"]


def test_stable_combination_releases_treatment():
    state = _make_state_with_gaps(true_gaps=["甲", "乙"])
    res = _run(state, {"甲": "diagnostic", "乙": "diagnostic"})
    assert res.decision.final_stage == 3 and res.audit.probes_used == 4
    assert not res.decision.recommended_workups


def test_core_disagreement_without_decisive_test_requests_review_only():
    state = _make_state_with_gaps(true_gaps=[])
    state.conflicts = [
        ConflictRecord(
            conflict_id="review-L1",
            is_core=True,
            topic="检查质量",
            summary="待核实",
            resolved=False,
        )
    ]
    res = _run(state, {})
    assert res.decision.final_stage == 2
    (review,) = res.decision.recommended_workups
    assert review.category == "auxiliary_followup" and "检查质量" in review.purpose
    state.conflicts = []
    assert _run(state, {}, mismatch=True).decision.final_stage == 2


def test_unstable_direction_preserves_urgent_issue_without_inventing_diagnostics():
    state = _make_state_with_gaps(true_gaps=["急症排查"], strength="weak")
    res = _run(state, {"急症排查": "treatment_safety"})
    assert res.decision.final_stage == 1
    assert [w.item for w in res.decision.recommended_workups] == [
        "急症排查",
    ]


def test_pattern_change_alone_does_not_block_stable_etiology():
    state = _make_state_with_gaps(true_gaps=["甲"])
    state.has_hrct = True
    state.merged_evidence.working_pattern = "NSIP型"
    res = _run(state, {"甲": "diagnostic"})
    assert res.decision.final_stage == 3
    assert res.audit.diagnostic_probes[0].flipped_axes == ["imaging_pattern"]
    assert not res.audit.minimal_flipping_set


def test_stage1_options_preserve_pending_and_exclude_unavailable_or_monitoring():
    state = _make_state_with_gaps(
        true_gaps=["急症排查", "无法耐受的检查", "随访项目"],
        pending_gaps=["在途病因检查"],
    )
    state.merged_evidence.working_diagnosis = None
    res = _run(
        state,
        {
            "急症排查": "treatment_safety",
            "无法耐受的检查": "infeasible",
            "随访项目": "auxiliary",
            "在途病因检查": "diagnostic",
        },
    )
    assert res.decision.final_stage == 1
    assert res.audit.probes_used == 1
    assert [w.item for w in res.decision.recommended_workups] == [
        "急症排查",
        "追踪已送检结果：在途病因检查",
    ]


def test_no_feasible_diagnostic_gap_reviews_outstanding_question_without_new_test():
    state = _make_state_with_gaps(true_gaps=["无法耐受的检查"])
    state.merged_evidence.working_diagnosis = None
    state.conflicts = [
        ConflictRecord(
            conflict_id="C1",
            is_core=True,
            topic="病程与暴露的先后关系",
            summary="需核对时序",
            resolved=False,
        )
    ]
    result = _run(state, {"无法耐受的检查": "infeasible"})
    assert result.decision.final_stage == 1
    (review,) = result.decision.recommended_workups
    assert review.category == "auxiliary_followup"
    assert state.conflicts[0].topic in review.purpose


@pytest.mark.parametrize(
    "independent_ids,discriminating,opposing,expected",
    [
        ([], [], [], 1),
        (["P1"], [], [], 2),
        (["P1"], ["P1"], ["P2"], 2),
        (["P1"], ["P1"], [], 3),
    ],
)
def test_independent_candidate_without_initial_etiology(
    independent_ids, discriminating, opposing, expected
):
    state = _make_state_with_gaps(true_gaps=[])
    state.merged_evidence.working_diagnosis = None
    state.source_facts["P2"] = "另一项观察"
    state.latest_opinions["pulmonology"].clinical_summary = "原判断仍不明确"
    state.latest_opinions["pulmonology"].objective_findings.append(
        ObjectiveFinding(
            dimension="另一观察", finding="待比较", supporting_fact_ids=["P2"]
        )
    )
    calls = []

    def independent(messages, info):
        data = json.loads(
            next(
                p.content
                for m in messages
                for p in m.parts
                if p.part_kind == "user-prompt"
            )
        )
        assert set(data) == {"observations", "base_anchors", "has_hrct"}
        assert "原判断" not in str(data) and "抗合成酶综合征" not in str(data)
        calls.append("blind")
        return ModelResponse(
            parts=[
                ToolCallPart(
                    "final_result",
                    {
                        "primary_etiology": "新方向",
                        "anchor_stable": True,
                        "support_ids": independent_ids,
                    },
                )
            ]
        )

    def chair(messages, info):
        props = info.output_tools[0].parameters_json_schema["properties"]
        data = json.loads(
            next(
                p.content
                for m in messages
                for p in m.parts
                if p.part_kind == "user-prompt"
            )
        )
        if "items" in props:
            calls.append("review")
            assert data["eligible_hypotheses"] == (
                ["新方向"] if independent_ids else []
            )
            out = {
                "items": [],
                "review": {
                    "diagnosis": "新方向",
                    "support_strength": "moderate",
                    "supporting_ids": ["P1"],
                    "discriminating_ids": discriminating,
                    "opposing_ids": opposing,
                    "competing_ids": [],
                    "rationale": "已有可核实依据。",
                }
                if independent_ids
                else None,
            }
        else:
            calls.append("finish")
            if expected > 1:
                assert (
                    data["merged_evidence"]["working_diagnosis"]["diagnosis"]
                    == "新方向"
                )
            out = {}
            if expected == 3:
                out["treatment_guidance"] = {
                    "core_strategy": "观察。",
                    "withholding_reason": "等候结果。",
                    "pre_treatment_safety": "暂缓。",
                    "supportive_and_comorbidity_care": "评估氧合。",
                    "monitoring_and_followup": "定期复查。",
                }
        return ModelResponse(parts=[ToolCallPart("final_result", out)])

    result = run_mechanism_c_gating(
        state,
        model=FunctionModel(chair),
        independent_model=FunctionModel(independent),
        config=LLMParams(max_steps=5),
        retriever=_StubRetriever(),
    )
    assert calls == ["blind", "review", "finish"]
    assert result.decision.final_stage == expected
    assert state.merged_evidence.working_diagnosis is None
    if expected > 1:
        (conclusion,) = result.decision.conclusions
        assert conclusion.diagnosis == "新方向" and conclusion.supporting_fact_ids == [
            "P1"
        ]
    else:
        assert not result.decision.conclusions
