"""B 在同源复述、独立佐证和异议间的边界，全部使用合成资料与模型替身。"""

from types import SimpleNamespace
import json

import pytest
from pydantic_ai.messages import ModelResponse, ToolCallPart
from pydantic_ai.models.function import FunctionModel

from configs.llm_config import LLMParams
from mdd_orchestrator.belief import propagate
from mdd_orchestrator.consensus import form_consensus, verify_consensus
from mdd_orchestrator.html_renderer import render_clinical_html, render_mdd_html
from mdd_orchestrator.mechanism_b import build_evidence_map
from mdd_orchestrator.mechanism_c import record_shifts
from schemas.case_views import ClinicalFact
from schemas.consensus import ConsensusAudit, EvidenceFirst
from schemas.ct_observation import VisualObservation
from schemas.deliberation import ActualShift, Comparison, TrackedDisposition
from schemas.specialist_opinion import ObjectiveFinding
from tests.test_belief import append, edge, initial, predict, question
from tests.test_mdd_orchestrator_html_renderer import _trace_with_qc_images
from tests.test_mdd_orchestrator_workflow import _make_views
from tests.test_schemas_radiology_reading import _sample_quant
from tests.test_team_deliberation import audit as revision_audit, board, dependency


def _board():
    state = board()
    state.ablation_mode = "A+B"
    state.source_facts = {"F1": "第一份原文", "F2": "反向线索", "F3": "未经共享"}
    state.latest_opinions["pulmonology"].differential_diagnoses[0].supporting_fact_ids += ["L3", "F1"]
    state.evidence_map = build_evidence_map(state)
    return state


def _model(inputs, *, retry=False):
    def respond(messages, info):
        data = json.loads(next(p.content for p in messages[0].parts if p.part_kind == "user-prompt"))
        inputs.append(data)
        ids = list(data["observations"])
        return ModelResponse(parts=[ToolCallPart("final_result", {
            "position": "unranked", "leading": None, "alternative": None,
            "basis": ["wrong"] if retry and len(inputs) == 1 else ids[:1],
            "counterevidence": ids[1:], "reason": "obs1 没有区别两者。",
        })])
    return FunctionModel(respond)


def _run(state, visual=(), *, retry=False):
    inputs = []
    audit = form_consensus(
        state, model=_model(inputs, retry=retry), config=LLMParams(max_retries=1),
        raw_ct_observations=visual,
    )
    if inputs:
        assert len(inputs) == 1 + retry and inputs[-1] == audit.projection.model_dump()
    else:
        assert audit.skipped
    return audit


def _trace(state, visual=()):
    views = _make_views()
    for view in (views.pulmonology_view, views.rheumatology_view):
        view.clinical_facts = [
            ClinicalFact(fact_id=k, content=v, source_field="field", polarity=polarity)
            for polarity, data in (("neutral", state.source_facts), ("pending", state.pending_facts))
            for k, v in data.items()
        ]
    views.radiology_view.base_anchors = state.base_anchors
    return SimpleNamespace(
        case_views=views, ablation_mode=state.ablation_mode, case_id=state.case_id,
        raw_ct_observations=visual, ct_quant=state.ct_quant, latest_opinions=state.latest_opinions,
        arbitration_rounds=state.arbitration_rounds, integration=SimpleNamespace(evidence=state.evidence_map),
    )


def test_only_cited_records_and_plain_unranked_names_reach_first_chair():
    state = _board()
    audit = _run(state, retry=True)
    assert audit.projection.observations == {"obs1": "第一份原文", "obs2": "反向线索"}
    assert audit.projection.options == ["病因大类"]
    assert set(audit.unprojected) == {"CT1"}
    assert audit.sources["obs1"].unique_to is None
    assert len(audit.sources["obs1"].supporting) == 3
    assert audit.sources["obs2"].opposing == audit.sources["obs1"].supporting
    assert audit.chair_input()["basis"] == ["F1"]
    assert audit.chair_input()["counterevidence"] == ["F2"]
    assert audit.chair_input()["reason"] == "F1 没有区别两者。"
    verify_consensus(_trace(state), ConsensusAudit.model_validate_json(audit.model_dump_json()))


def test_restatement_and_candidate_order_do_not_change_projection_but_an_independent_fact_does():
    state = _board()
    op = state.latest_opinions["pulmonology"]
    copy = op.differential_diagnoses[0].model_copy(update={"diagnosis": "另一方向"})
    op.differential_diagnoses.append(copy)
    state.evidence_map = build_evidence_map(state)
    before = _run(state).projection
    op.differential_diagnoses.reverse()
    op.differential_diagnoses.append(copy.model_copy(update={"diagnosis": "风湿科首选另一方向"}))
    op.objective_findings.append(ObjectiveFinding(dimension="所见", finding="第一份原文", supporting_fact_ids=["F1"]))
    op.clinical_summary = "不可泄漏的专科表态"
    state.latest_opinions = dict(reversed(state.latest_opinions.items()))
    state.evidence_map = build_evidence_map(state)
    assert _run(state).projection == before
    state.source_facts["F4"] = "第一份原文"
    copy.opposing_fact_ids = ["F4"]
    state.evidence_map = build_evidence_map(state)
    after = _run(state)
    assert list(after.projection.observations.values()).count("第一份原文") == 2
    assert after.sources["obs3"].unique_to == "pulmonology"
    assert after.sources["obs3"].opposing == ["pulmonology.d1"]


def test_ct_visual_ids_checked_without_exposing_reader_or_duplicate_measurements():
    state = _board()
    state.ct_quant = _sample_quant()
    findings = state.latest_opinions["radiology"].objective_findings
    for text, facts in [
        ("网格", ["CT1", "CT2"]), ("网格", ["CT2", "CT1"]), ("分布不均", ["CT1", "CT2"]),
        ("不可用征象", ["CT3"]), ("首选病因", ["CT1"]), ("复述定量", ["Q1"]),
    ]:
        findings.append(ObjectiveFinding(dimension="双下肺", finding=text, supporting_fact_ids=facts))
    state.evidence_map = build_evidence_map(state)
    visual = [
        VisualObservation(obs_id=f"CT{i}", kind="probe", prompt="内部视觉提问", text="原始视觉回答", usable=i < 3)
        for i in (1, 2, 3)
    ]
    audit = _run(state, visual)
    text = audit.projection.model_dump_json()
    assert text.count("网格") == text.count("分布不均") == text.count("定量测量清单") == 1
    assert not any(t in text for t in ("Q1", "内部视觉提问", "原始视觉回答", "CT1", "不可用征象", "首选病因", "复述定量"))
    assert audit.chair_input()["basis"] == ["CT1", "CT2"]
    assert set(audit.unprojected) == {"CT3"}
    verify_consensus(_trace(state, visual), audit)


def test_no_facts_skips_first_chair_and_disabled_branch_rejects_it():
    state = _board()
    state.source_facts.clear()
    audit = _run(state)
    assert audit.chair_input() == {"skipped": audit.skipped}
    verify_consensus(_trace(state), audit)
    state.ablation_mode = "A+C"
    with pytest.raises(ValueError, match="B 分支"):
        _run(state)


def test_trace_rebuilds_projection_and_source_index_from_branch():
    state = _board()
    trace = _trace(state)
    audit = _run(state)
    wrong = audit.model_copy(deep=True)
    wrong.projection.observations["obs1"] = "未共享材料"
    with pytest.raises(ValueError, match="本组实际来源"):
        verify_consensus(trace, wrong)
    wrong = audit.model_copy(deep=True)
    wrong.sources["obs2"].opposing.clear()
    with pytest.raises(ValueError, match="本组实际来源"):
        verify_consensus(trace, wrong)
    audit.preliminary.basis = ["unseen"]
    with pytest.raises(ValueError, match="送审"):
        verify_consensus(trace, audit)
    trace.integration.evidence.by_fact["F1"] = []
    with pytest.raises(ValueError, match="本组来源索引"):
        verify_consensus(trace, audit)


def test_preference_requires_real_choice_and_does_not_force_an_opponent():
    fields = dict(basis=["obs1"], counterevidence=[], reason="可暂定方向。", alternative=None)
    assert EvidenceFirst(position="preferred", leading="甲", **fields).alternative is None
    with pytest.raises(ValueError, match="leading"):
        EvidenceFirst(position="preferred", leading=None, **fields)


def test_evidence_and_comparisons_only_in_research_html(tmp_path):
    trace = _trace_with_qc_images(tmp_path)
    clinical = render_clinical_html(trace)
    assert "先看观察" not in render_mdd_html(trace, images={})
    state = _board()
    state.source_facts["F1"] = "<原文>"
    trace = trace.model_copy(update={
        "protocol": "deliberation-11", "consensus": _run(state),
        "merge_comparison": Comparison(outcome="retain", reason="没有区分依据。"),
        "decision_comparison": Comparison(outcome="open", reason="保留<异议>。"),
    })
    report = render_mdd_html(trace, images={})
    assert "独立判断 · 尚未排序" in report and "合并 · 维持" in report and "终判 · 保留疑问" in report
    assert "obs1 · F1" in report and "多科引用" in report and "未送入首次综合　CT1" in report
    assert "&lt;原文&gt;" in report and "保留&lt;异议&gt;" in report
    assert "<原文>" not in report and "<异议>" not in report
    assert render_clinical_html(trace) == clinical
    state.source_facts.clear()
    trace.consensus = _run(state)
    trace.merge_comparison = trace.decision_comparison = None
    skipped = render_mdd_html(trace, images={})
    assert "跳过独立判断" in skipped and trace.consensus.skipped in skipped and "合并 · 维持" not in skipped


@pytest.mark.parametrize("timing, label", [
    ("prospective", "常规核查派发前记录"), ("masked_replay", "遮蔽回执后回放，非前瞻记录"),
])
def test_research_html_compares_pre_query_expected_and_actual_directions(tmp_path, timing, label):
    trace = _trace_with_qc_images(tmp_path)
    clinical = render_clinical_html(trace)
    state, q = initial(), question()
    forecast = predict(state, q, edge())
    append(state, q)
    belief = propagate(state, [forecast])
    revision = revision_audit(state, dependency())
    change = TrackedDisposition(
        event="r1.q", claim="pulmonology.latest.1", change="qualify", reason="仍有<另一依据>", action="暂缓",
        shift=ActualShift(strength="weaker", relation="stable", action="wait"),
    )
    revision.merge = record_shifts(belief, [change])
    change.shift = ActualShift(strength="weaker", relation="lose", action="redirect")
    revision.decision = record_shifts(belief, [change])
    trace = trace.model_copy(update={
        "protocol": "deliberation-11", "belief": belief, "forecast_timing": timing, "revision": revision,
    })
    report = render_mdd_html(trace, images={})
    assert label in report and "适用的预期" in report and "相对乙领先" in report
    assert "剩余支持　F2" in report and "剩余反证　F3" in report and "新回执" in report
    assert report.count("偏离预期　相对次序、行动") == 1
    assert "仍有&lt;另一依据&gt;" in report and "<另一依据>" not in report
    assert render_clinical_html(trace) == clinical
