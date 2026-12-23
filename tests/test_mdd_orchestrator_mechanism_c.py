"""mdd_orchestrator/mechanism_c.py：尺子 1 解耦分桶、最坏情况翻转与三态锁死测试。"""

from __future__ import annotations

import json

import pytest

from pydantic_ai import ModelRetry
from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from agents.specialist_runtime import validate_patient_description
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
from tests.factories import make_guideline_result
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
    state, buckets, *, changes=lambda items: False, mismatch=False, missing_once=False, challenge=None, pattern_review=None,
    resolutions=(), conflict_check=None, indications=None, verify_guideline=False,
    review_strength=None, wrong_sex_once=False,
):
    partition_calls = 0
    prior = make_guideline_result("old")
    new = make_guideline_result("new")

    class ReviewRetriever:
        def retrieve(self, query, filt):
            assert not filt.allow_treatment_stages and filt.population_group == "adult"
            assert len(filt.allowed_domains) == 11
            return new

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
            assert payload["base_anchors"] == state.base_anchors.model_dump(exclude_none=True)
            assert payload["has_hrct"] == state.has_hrct
            if verify_guideline:
                schema = info.output_tools[0].parameters_json_schema["$defs"]["GuidelineCitation"]
                choices = set(schema["properties"]["chunk_id"]["enum"])
                assert "unseen" not in choices
            if verify_guideline and "new" not in str([p.content for m in messages for p in m.parts if p.part_kind == "tool-return"]):
                assert choices == {"old"}
                assert payload["guidelines"] == {"old": prior.chunks[0].content}
                return ModelResponse(parts=[ToolCallPart("search_guidelines", {
                    "query": "跨学科诊断依据", "disease_domains": ["通用ILD"],
                })])
            partition_calls += 1
            items = []
            for key, entry in payload["raw_gaps"].items():
                name = entry["item"]
                items.append({
                    "item": name,
                    "gap_id": "temp",
                    "source_items": [key],
                    "bucket": buckets[name],
                    "finding": name,
                    "result": "阳性",
                    "feasibility": "床旁评估。",
                    "delay_consequence": "影响当下处置。" if name == "急症排查" else "可待常规复核。",
                    "urgent": name == "急症排查",
                    "rationale": "检查目的。",
                })
            anchor = state.merged_evidence.working_diagnosis
            if anchor and anchor.support_strength == "weak":
                assert payload["eligible_hypotheses"] == []
            out = {
                "pattern_review": pattern_review,
                "resolutions": list(resolutions),
                "review": {
                    "diagnosis": anchor.diagnosis,
                    "support_strength": review_strength or anchor.support_strength,
                    "supporting_ids": ["P1"],
                    "discriminating_ids": ["P1"],
                    "opposing_ids": [],
                    "competing_ids": ["P1"] if mismatch else [],
                    "challenge": challenge,
                    "rationale": anchor.rationale,
                }
                if anchor and anchor.support_strength != "weak"
                else None,
                "items": items[1:] if missing_once and partition_calls == 1 else items,
            }
            if wrong_sex_once and partition_calls == 1:
                out["review"]["rationale"] = "老年男性、既往有相关暴露。"
            if verify_guideline:
                assert choices == {"old", "new"}
                out["review"]["diagnosis"] = "抗合成酶综合征相关ILD"
                out["review"]["guideline_review"] = "重新核对诊断适用范围，原文仅用于检查指征。"
                # 伪造一个早先曾被召回、但此次未提供给主持人的引用。运行时校验仍须拒绝。
                cid = "unseen" if partition_calls == 1 else "new"
                out["review"]["cited_guidelines"] = [dict(chunk_id=cid, key_point="诊断依据")]
                out["items"][0]["cited_guidelines"] = [dict(chunk_id="old", key_point="核查指征")]
        elif "indications" in props:
            assert set(payload) == {"base_anchors", "observations", "has_hrct", "candidates"}
            assert all(set(c) == {"item", "finding"} for c in payload["candidates"].values())
            out = {"indications": indications if indications is not None else [
                dict(gap_id=k, reason="有实际疑点", **v) for k, v in payload["candidates"].items()
            ]}
        elif "primary_etiology" in props:
            extra = payload.get("additional_observations", [])
            if extra:
                assert not {"support_ids", "alternative_ids", "opposing_ids"}.intersection(props)
            else:
                assert "support_ids" in props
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
                **({"support_ids": ["P1"]} if verify_guideline and not extra else {}),
            }
        elif "candidate_1" in props:
            out = dict.fromkeys(props, False)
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
        elif "conflict_gap_ids" in props:
            options = payload["gating_constraints"]["conflict_options"]
            assert set(options) == set(props["conflict_gap_ids"]["items"]["enum"])
            out = {
                "conflict_gap_ids": [conflict_check] if conflict_check else [],
                "selection_reason": "调阅原报告可核实转述。" if conflict_check else "候选不能直接核实当前分歧。",
            }
        elif "basic_gap_ids" in props:
            options = payload["gating_constraints"]["basic_options"]
            out = {"basic_gap_ids": list(options)[:1]}
        else:
            assert "recommended_workups" not in props
            out = {"differentials": []}
        return ModelResponse(parts=[ToolCallPart("final_result", out)])

    result = run_mechanism_c_gating(
        state, age="65岁" if verify_guideline else None,
        model=FunctionModel(respond),
        independent_model=FunctionModel(respond),
        config=LLMParams(max_steps=5),
        retriever=ReviewRetriever() if verify_guideline else _StubRetriever(),
        prior_retrieval_traces=[prior, make_guideline_result("unseen")] if verify_guideline else [],
    )
    assert partition_calls == (2 if missing_once or verify_guideline or wrong_sex_once else 1)
    return result


def test_review_corrects_demographic_contradiction_and_keeps_weak_support():
    state = _make_state_with_gaps(true_gaps=[])
    state.base_anchors.sex = "女"
    result = _run(state, {}, review_strength="weak", wrong_sex_once=True)
    assert result.audit.review.support_strength == "weak"
    assert "男性" not in result.audit.review.rationale
    assert result.decision.conclusions[0].support_strength == "weak"
    assert result.decision.final_stage == result.audit.locked_stage == 2
    assert result.decision.treatment_guidance is None
    assert result.decision.recommended_workups[0].priority == "targeted"


def test_sex_check_does_not_infer_unknown_or_mistake_population_for_patient():
    validate_patient_description(None, "老年男性，既往有相关暴露。")
    validate_patient_description("女性", "该病多见于男性。女性患者也可出现。")
    validate_patient_description("男", "本例为男性。")
    with pytest.raises(ModelRetry):
        validate_patient_description("男", "已调阅病历。患者为女性，既往无暴露。")


def test_urgent_diagnostic_workup_is_preserved_once_independent_of_flip():
    for flipped in (False, True):
        state = _make_state_with_gaps(true_gaps=["急症排查"])
        res = _run(state, {"急症排查": "diagnostic"}, changes=lambda items: flipped and bool(items))
        assert [w.item for w in res.decision.recommended_workups] == ["急症排查"]
        workup = res.decision.recommended_workups[0]
        assert workup.urgent and workup.category == "diagnostic"
        assert res.audit.minimal_flipping_set == (["急症排查"] if flipped else [])
        assert res.decision.final_stage == (2 if flipped else 3)


def test_urgent_diagnostic_is_already_included_when_selecting_basic_workups():
    state = _make_state_with_gaps(true_gaps=["急症排查"], strength="weak")
    res = _run(state, {"急症排查": "diagnostic"})
    assert res.decision.final_stage == 1
    assert [w.item for w in res.decision.recommended_workups] == ["急症排查"]


def test_source_status_is_preserved_for_identically_named_items():
    state = _make_state_with_gaps(true_gaps=["同名检查"], pending_gaps=["同名检查"])
    res = _run(state, {"同名检查": "diagnostic"}, changes=bool)
    assert [(i.source_items, i.is_pending) for i in res.audit.partitioned_gaps] == [
        (["同名检查"], False), (["同名检查"], True)
    ]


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
    "independent_ids,discriminating,opposing,strength,expected",
    [
        ([], [], [], "moderate", 1),
        (["P1"], [], [], "moderate", 2),
        (["P1"], ["P1"], ["P2"], "moderate", 2),
        (["P1"], ["P1"], [], "moderate", 3),
        (["P1"], ["P1"], [], "weak", 2),
    ],
)
def test_independent_candidate_without_initial_etiology(
    independent_ids, discriminating, opposing, strength, expected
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
                    "support_strength": strength,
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


def test_existing_disagreement_is_not_a_change_caused_by_a_test():
    state = _make_state_with_gaps(true_gaps=["检查甲"])
    result = _run(state, {"检查甲": "diagnostic"}, mismatch=True)
    assert result.decision.final_stage == 2
    assert not result.audit.minimal_flipping_set
    assert result.audit.diagnostic_probes[0].baseline_etiology == "其他病因"
    assert not result.audit.diagnostic_probes[0].flipped


def test_resolved_challenge_does_not_veto_discriminating_evidence():
    state = _make_state_with_gaps(true_gaps=[])
    resolved = _run(state, {}, mismatch=True, challenge="resolved")
    assert resolved.audit.review.competing_ids
    assert resolved.decision.final_stage == 3
    assert _run(state, {}, mismatch=True, challenge="unresolved").decision.final_stage == 2


def test_pattern_revision_needs_real_imaging_observations():
    state = _make_state_with_gaps(true_gaps=[])
    proposal = dict(pattern="混合型", components=["NSIP型", "OP型"],
                    imaging_ids=["P1"], rationale="影像形态与分布。")
    assert _run(state, {}, pattern_review=proposal).audit.pattern_review is None
    state.has_hrct = True
    state.active_specialties.append("radiology")
    state.latest_opinions["radiology"] = SpecialistOpinion(
        case_id="03", specialty="radiology", clinical_summary="混合模式。",
        objective_findings=[ObjectiveFinding(
            dimension="形态", finding="可核实的影像征象", supporting_fact_ids=["CT1"],
        )],
    )
    from mdd_orchestrator.boundary_probe import observation_index
    observation = next(k for k, v in observation_index(state).items() if "radiology" in v.sources)
    proposal["imaging_ids"] = [observation]
    review = _run(state, {}, pattern_review=proposal).audit.pattern_review
    assert review and review.components == ["NSIP型", "OP型"]
    proposal["components"] = ["OP型"]
    assert _run(state, {}, pattern_review=proposal).audit.pattern_review is None
    proposal["pattern"] = "OP型"
    assert _run(state, {}, pattern_review=proposal).audit.pattern_review.components == []


@pytest.mark.parametrize(
    "challenge, evidence, depth",
    [("resolved", "P1", 3), ("unresolved", "P1", 2), ("resolved", "absent", 2)],
)
def test_conflict_resolution_needs_existing_evidence_and_keeps_merge(challenge, evidence, depth):
    state = _make_state_with_gaps(true_gaps=[])
    original = ConflictRecord(
        conflict_id="C1", is_core=True, topic="原始报告是否阳性",
        summary="两科转述相反", resolved=False,
    )
    state.conflicts = [original]
    state.merged_evidence.updated_conflicts = [original]
    result = _run(state, {}, challenge=challenge, resolutions=[
        {"conflict_id": "C1", "evidence_ids": [evidence], "resolution_note": "已核对原报告。"},
    ])
    assert result.decision.final_stage == depth
    assert result.conflicts[0].resolved == bool(result.audit.resolutions) == (depth == 3)
    assert not state.conflicts[0].resolved and not state.merged_evidence.updated_conflicts[0].resolved


def test_core_dispute_preserves_direct_review_separately_from_flipping_tests():
    state = _make_state_with_gaps(true_gaps=["调阅原报告", "独立检查", "无关检查"])
    state.conflicts = [ConflictRecord(
        conflict_id="C1", is_core=True, topic="病史记录", summary="原报告与转述不符", resolved=False,
    )]
    result = _run(
        state, dict.fromkeys(["调阅原报告", "独立检查", "无关检查"], "diagnostic"),
        changes=lambda items: "独立检查" in items, conflict_check="G1",
        indications=[dict(gap_id="G2", item="独立检查", finding="独立检查", reason="有独立线索")],
    )
    assert result.audit.locked_stage == 2
    assert "调阅原报告可核实转述" in result.decision.stage_rationale
    assert result.audit.minimal_flipping_set == ["独立检查"]
    assert [(w.item, w.priority) for w in result.decision.recommended_workups] == [
        ("独立检查", "essential"), ("调阅原报告", "targeted"),
    ]


def test_indications_select_one_observation_without_losing_urgent_or_pending_status():
    state = _make_state_with_gaps(
        true_gaps=["无临床线索的筛查", "急症排查"], pending_gaps=["组合检查（定向检测含单项指标、其他项目）"]
    )
    result = _run(
        state, {name: "diagnostic" for name in ("无临床线索的筛查", "急症排查", "组合检查（定向检测含单项指标、其他项目）")},
        indications=[dict(gap_id="G3", reason="已有临床疑点", item="定向检测", finding="单项指标", result="升高", feasibility="核对单项报告")],
        changes=lambda items: items == {"单项指标"},
    )
    audit = result.audit
    assert [p.gap_id for p in audit.diagnostic_probes] == ["G3"]
    assert audit.diagnostic_probes[0].worst_case_hypothesis == "单项指标：升高"
    assert audit.minimal_flipping_set == ["定向检测"]
    assert result.decision.recommended_workups[-1].feasibility_note == "核对单项报告"
    assert audit.partitioned_gaps[2].source_items == ["组合检查（定向检测含单项指标、其他项目）"]
    assert [w.item for w in result.decision.recommended_workups] == ["急症排查", "追踪已送检结果：定向检测"]


def test_no_indicated_pressure_test_does_not_silence_real_counterevidence():
    state = _make_state_with_gaps(true_gaps=["泛化筛查"])
    result = _run(state, {"泛化筛查": "diagnostic"}, indications=[], challenge="unresolved")
    assert result.audit.indications == []
    assert not result.audit.diagnostic_probes
    assert result.decision.final_stage == 2


def test_undetermined_etiology_limits_basic_choices_without_simulating_results():
    state = _make_state_with_gaps(true_gaps=["组合项目", "常规筛查"])
    state.merged_evidence.working_diagnosis = None
    result = _run(
        state, {"组合项目": "diagnostic", "常规筛查": "diagnostic"},
        indications=[dict(gap_id="G1", item="关键病史", finding="接触情况", result="存在", feasibility="本次询问", reason="已有相关记录")],
    )
    assert result.decision.final_stage == 1
    assert [w.item for w in result.decision.recommended_workups] == ["关键病史"]
    assert not result.audit.diagnostic_probes


def test_chair_rechecks_cross_domain_guidelines_before_locking_and_rebinds_citations():
    from schemas.specialist_opinion import GuidelineCitation

    state = _make_state_with_gaps(true_gaps=["复核原记录"])
    initial = state.merged_evidence.working_diagnosis
    initial.diagnosis = "团队原候选"
    initial.cited_guidelines = [GuidelineCitation(chunk_id="old", key_point="原有依据")]
    result = _run(state, {"复核原记录": "diagnostic"}, changes=bool, verify_guideline=True)
    assert result.decision.conclusions[0].diagnosis != initial.diagnosis
    assert [c.chunk_id for c in result.decision.conclusions[0].cited_guidelines] == ["new"]
    assert result.decision.recommended_workups[0].cited_guidelines[0].chunk_id == "old"
    assert result.decision.recommended_workups[0].cited_guidelines[0].document_name
    assert result.audit.review.guideline_review
    assert len(result.retrieval_trace) == 1


def test_pending_result_cannot_be_transferred_to_another_exam():
    from mdd_orchestrator.mechanism_c import _review_indications
    from schemas.mdd_state import PartitionedGapItem
    candidate = PartitionedGapItem(
        source_items=["病原学培养"], item="病原学培养", finding="培养结果", result="阳性",
        feasibility="待回报", rationale="判断病因", bucket="diagnostic", gap_id="G1", is_pending=True,
    )
    calls = []

    def respond(messages, info):
        calls.append(1)
        item = "自身抗体检测" if len(calls) == 1 else "病原学培养"
        finding = "其他抗体" if len(calls) == 2 else item
        return ModelResponse(parts=[ToolCallPart("final_result", {"indications": [
            dict(gap_id="G1", item=item, finding=finding, reason="判断病因", result="阳性", feasibility="核查报告")
        ]})])

    decision = _review_indications({}, [candidate], model=FunctionModel(respond),
                                   config=LLMParams(max_steps=4), on_progress=None)
    assert len(calls) == 3 and decision[0].item == "病原学培养"


@pytest.mark.parametrize("bucket", ["auxiliary", "infeasible"])
@pytest.mark.parametrize("stage", [1, 2, 3])
def test_urgent_assessment_survives_c_even_with_direct_conflict_review(bucket, stage):
    state = _make_state_with_gaps(
        true_gaps=["急症排查", "常规随访", "查阅既往报告"],
        strength="weak" if stage == 1 else "strong",
    )
    if stage == 2:
        state.conflicts = [ConflictRecord(
            conflict_id="C1", is_core=True, topic="病史", summary="两次记录不符", resolved=False,
        )]
    result = _run(
        state, {"急症排查": bucket, "常规随访": "auxiliary", "查阅既往报告": "diagnostic"},
        conflict_check="G3" if stage == 2 else None,
    )
    assert result.decision.final_stage == stage
    workups = result.decision.recommended_workups
    urgent, = [w for w in workups if w.urgent]
    assert urgent.category == "auxiliary_followup"
    assert "急症排查" in urgent.item and "床旁评估" in urgent.feasibility_note
    if bucket == "infeasible":
        assert urgent.item != "急症排查" and "暂缓" in urgent.feasibility_note
    assert all(w.item != "常规随访" for w in workups)
    if stage == 2:
        assert [w.item for w in workups if not w.urgent] == ["查阅既往报告"]
    assert all(p.gap_id == "G3" for p in result.audit.diagnostic_probes)


def test_current_review_requires_explicit_urgency_and_consequence_but_history_stays_readable():
    from pydantic import ValidationError
    from mdd_orchestrator.mechanism_c import ReviewedGap
    from schemas.mdd_state import PartitionedGapItem

    prior = dict(source_items=["m1"], item="复评", bucket="treatment_safety",
                 rationale="核查临床条件", feasibility="已有资料可供核对")
    assert PartitionedGapItem.model_validate(prior).delay_consequence is None
    assert {"urgent", "delay_consequence"} <= set(ReviewedGap.model_json_schema()["required"])
    for omitted in ({}, {"urgent": False}, {"delay_consequence": "需要当下处置"},
                    {"urgent": False, "delay_consequence": "  "},
                    {"urgent": "false", "delay_consequence": "可等待"}):
        with pytest.raises(ValidationError):
            ReviewedGap.model_validate({**prior, **omitted})
    for urgent in [False, True]:
        recorded = ReviewedGap(**prior, urgent=urgent, delay_consequence="核对延迟的实际影响")
        restored = PartitionedGapItem.model_validate_json(recorded.model_dump_json())
        assert restored.urgent is urgent and restored.delay_consequence == recorded.delay_consequence
