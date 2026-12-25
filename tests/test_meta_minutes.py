"""临床纪要保留医学含义，去除内部标识，正文与结构化判断一致。"""

import pytest

from mdd_orchestrator.clinical_minutes import readable_sources
from mdd_orchestrator.html_renderer import render_clinical_html, render_mdd_html
from mdd_orchestrator.meta_final import render_clinical
from schemas.mdd_decision import MDDDecision, MDDTrace
from schemas.mdd_state import GlobalEvidenceGap, RecommendedWorkup, TreatmentGuidance
from schemas.protocol import PROTOCOL
from schemas.specialist_opinion import SpecialistOpinion
from tests.test_mdd_orchestrator_workflow import _StubCTSession
from tests.test_meta_final import _state, _draft, _therapy
from tests.test_metacognition import run


def _dispute(result, data, messages, info):
    if "reviewed_stage" in result:
        result["synthesis"]["updated_conflicts"] = [dict(
            conflict_id="C1", topic="病变范围", summary="两种解释尚不能区分", is_core=True,
            current_impact="CT1、CT2提示局部病变，暂不能归因于暴露（S1）。", resolved=False,
        )]
    return result


def test_dispute_has_clinical_meaning_without_exposing_observation_numbers():
    trace = run("full", _dispute, ct=_StubCTSession())
    assert "CT1、CT2" in trace.decision.unresolved_conflicts[0].current_impact
    assert trace.conflicts == trace.metacognition.states[-1].synthesis.updated_conflicts
    assert "CT1、CT2提示局部病变" in render_mdd_html(trace)
    for text in (trace.decision.narrative_report_md, render_clinical_html(trace)):
        assert "病变范围仍有分歧" in text and "多项影像观察提示局部病变，暂不能归因于暴露。" in text
        assert all(value not in text for value in ("CT1", "CT2", "（S1）", PROTOCOL, "元认知"))
    assert all(call.label != "reporter" for call in trace.metrics.llm_calls)
    assert MDDTrace.model_validate_json(trace.model_dump_json()).decision == trace.decision


def test_readback_refuses_to_substitute_technical_references_for_clinical_terms():
    trace = run("full", _dispute, ct=_StubCTSession())
    record = trace.model_dump(mode="json")
    md = record["decision"]["narrative_report_md"]
    record["decision"]["narrative_report_md"] = md.replace("多项影像观察", "CT1、CT2")
    with pytest.raises(ValueError, match="临床正文"):
        MDDTrace.model_validate(record)


@pytest.mark.parametrize("text", [
    "胸部CT1 mm薄层，HRCT1.0 mm，CT1–2 mm层厚，CT2周后复查，CT3个月后复评。",
    "CT64排，增强CT30秒动脉期，CT2期复核，CT3相扫描，CT1次。",
    "吸气相和呼气相，FEV1/FVC 68%，血氧饱和度91%，肺动脉内径32.5 mm。",
    "维生素B12缺乏，见S1、S2段病变，可见P2亢进，肺动脉瓣第二心音（P2）增强，L1椎体改变。",
    "CTD1、CTD2记录未见异常。CT0、CT01、CT1a均非有效影像观察编号。",
    "Q1 周，Q1h，版本v1.2，软件（v1.2）显示，抗体滴度1∶320，导联V1。",
])
def test_numeric_medical_terms_are_not_citations(text):
    assert readable_sources(text, {"P2", "S1", "S2", "B12", "CT1", "CT2", "CT3", "V1", "L1", "Q1"}) == text


def _radiology_opinion():
    return SpecialistOpinion(
        case_id="SYN", specialty="radiology", clinical_summary="初评倾向 UIP 型。",
        objective_findings=[
            dict(dimension="分布", finding="基底部网格影。", supporting_fact_ids=["CT1"]),
            dict(dimension="实变", finding="双肺斑片状实变。", supporting_fact_ids=["CT2"]),
            dict(dimension="局限", finding="UIP型解释部分受限。", supporting_fact_ids=["CT2"]),
        ],
        pattern_candidates=[
            dict(pattern="UIP型", supporting_fact_ids=["CT1"], rationale="基底部网格影。",
                 opposing_fact_ids=["CT2"], reconsider_if="实变范围经复核明确。"),
            dict(pattern="混合型", components=["NSIP型", "OP型"], supporting_fact_ids=["CT2"],
                 rationale="网格与实变同时存在。", reconsider_if="实变为伪影。"),
        ],
        pattern_comparisons=[dict(left="P1", right="P2", preferred="P1", left_ids=["CT1"], right_ids=["CT2"],
                                  rationale="初评考虑分布更有鉴别价值。", reconsider_if="实变范围经复核明确。")],
    )


@pytest.mark.parametrize("decided", [True, False])
def test_clinical_minutes_only_give_the_team_imaging_conclusion(decided):
    opinion = _radiology_opinion()
    before = opinion.model_dump()
    mixed = opinion.pattern_map["P2"]
    decision = MDDDecision(
        case_id=opinion.case_id, ablation_mode="full", narrative_report_md="",
        final_stage=1, stage_rationale="病因未定。", recommended_workups=_draft()["recommended_workups"],
        pattern_choice="P2" if decided else None, working_pattern=mixed.pattern if decided else None,
        pattern_components=mixed.components if decided else [], pattern_reason="复核实变范围。",
    )
    text = render_clinical(decision, {"radiology": opinion})
    assert all(label not in text for label in ("UIP", "P1", "P2", "CT1", "CT2"))
    if decided:
        assert text.count("混合型") == text.count("NSIP型") == text.count("OP型") == 1
        assert text.index("双肺斑片状实变") < text.index("基底部网格影")
    else:
        assert "影像模式未定" in text and "混合型" not in text
    assert opinion.model_dump() == before


def test_group_only_identical_execution_conditions_and_preserve_pending_items():
    shared, state = _state(stage=2)
    dx = state.ordered_diagnoses[0]
    dx.rationale = "P1记录职业暴露。" + "合成的支持依据。" * 14 + "仍须核实接触时间。"
    other = dx.model_copy(update={"priority": "secondary", "diagnosis": "其他间质性肺病"})
    workup = RecommendedWorkup(**_draft()["recommended_workups"][0])
    items = [
        workup, workup.model_copy(update={"item": "核实暴露时长"}),
        workup.model_copy(update={"item": "尽快复测血氧", "urgent": True}),
        workup.model_copy(update={"item": "运动试验", "feasibility_note": "病情稳定且可耐受时"}),
        workup.model_copy(update={"item": "追踪已送检结果：培养", "feasibility_note": "结果回报时"}),
    ]
    decision = MDDDecision(
        case_id="CT1", protocol=PROTOCOL, ablation_mode="base", narrative_report_md="",
        conclusions=[dx, other], final_stage=2, stage_rationale="需复核", recommended_workups=items,
        comparisons=[dict(left=dx.diagnosis, right=other.diagnosis, preferred=dx.diagnosis,
                          left_ids=["P1"], rationale="职业暴露有记录。", reconsider_if="暴露史被更正。")],
        pending_gaps=[GlobalEvidenceGap(item="培养", is_pending=True, reason_needed="近期变化")],
    )
    before = decision.model_dump()
    text = render_clinical(decision, shared.latest_opinions)
    assert "病例编号**：CT1" in text
    assert "初步考虑职业相关肺病" in text and "其他考虑其他间质性肺病" in text
    assert "病历记录" in text and "P1" not in text and "仍须核实接触时间。" in text
    assert "核实职业史、核实暴露时长（病情允许时床旁追问）" in text
    assert text.index("优先处理") < text.index("尽快复测血氧") < text.index("核实职业史")
    assert "运动试验（病情稳定且可耐受时）" in text
    assert text.count("培养") == 1 and "结果回报时" in text
    assert "既往有暴露，起始时间未明。" in text
    assert decision.model_dump() == before


def test_structured_drug_fields_never_pass_through_identifier_projection():
    shared, state = _state(stage=3)
    tx = _therapy()
    tx.update(cited_guidelines=[dict(chunk_id="treatment", key_point="模拟依据")])
    drug = tx["medications"][0]
    drug.update(drug="合成药CT1", route="模拟途径", frequency="Q1", dose="2.5 mg",
                duration="按方案v1.2复评", adjustment="出现不良反应即暂停",
                rationale="依据P1，须核实合并用药。", safety_assessment="核查未见禁忌。")
    decision = MDDDecision(
        case_id=shared.case_id, protocol=PROTOCOL, ablation_mode="base", narrative_report_md="",
        conclusions=state.ordered_diagnoses, final_stage=3, stage_rationale="模拟判断",
        treatment_guidance=TreatmentGuidance(**tx), admission=state.admission,
    )
    text = render_clinical(decision, shared.latest_opinions)
    for key in ("drug", "route", "frequency", "dose", "duration", "adjustment", "safety_assessment"):
        assert drug[key] in text
    assert "个体化建议，须经临床复核" in text and "须核实合并用药" in text
    assert "P1" not in text
