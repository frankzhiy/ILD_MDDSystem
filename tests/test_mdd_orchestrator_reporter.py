"""会诊纪要的临床内容、输入隔离与落盘测试。"""

from __future__ import annotations

from pathlib import Path

import pytest

from mdd_orchestrator.meta_final import render_clinical
from mdd_orchestrator.reporter import format_run_stem, read_published_trace, save_mdd_outputs
from schemas.mdd_decision import MDDDecision
from schemas.mdd_state import (
    DiagnosticConclusion,
    MedicationPlan,
    GlobalEvidenceGap,
    RecommendedWorkup,
    TreatmentGuidance,
)
from schemas.protocol import PROTOCOL
from schemas.specialist_opinion import GuidelineCitation, SpecialistOpinion
from tests.test_metacognition import run


def _decision_core() -> MDDDecision:
    cites_stage = [
        GuidelineCitation(
            chunk_id="chk-stage-1",
            document_name="026_纤维化性间质性肺疾病急性加重：国际工作组报告.pdf",
            key_point="急性呼吸恶化与急性加重的界定标准。",
        )
    ]
    cites_concl = [
        GuidelineCitation(
            chunk_id="chk-concl-1",
            document_name="056_1-s2.0-S0012369221006863-main.pdf",
            key_point="马赛克衰减与气体陷闭支持 fHP。",
        )
    ]
    return MDDDecision(
        case_id="03",
        protocol=PROTOCOL, ablation_mode="usual",
        final_stage=2,
        stage_rationale="现有证据支持纤维化性间质性肺疾病方向，但需明确是否存在抗原暴露与自身免疫累及。",
        stage_cited_guidelines=cites_stage,
        conclusions=[
            DiagnosticConclusion(
                diagnosis="纤维化性过敏性肺炎（fHP）",
                priority="primary",
                rationale="上中肺马赛克衰减及气体陷闭倾向。",
                supporting_fact_ids=["CT1", "P1"],
                supporting_specialties=["radiology", "pulmonology"],
                limiting_points=["外源性抗原暴露史待进一步核实"],
                cited_guidelines=cites_concl,
            ),
            DiagnosticConclusion(
                diagnosis="特发性肺纤维化（IPF）",
                priority="secondary",
                rationale="若排除外源性暴露与 CTD，则列为重要备选。",
                supporting_fact_ids=["CT1"],
                supporting_specialties=["pulmonology"],
            ),
        ],
        comparisons=[dict(left="纤维化性过敏性肺炎（fHP）", right="特发性肺纤维化（IPF）",
                          common_ids=["CT1"], left_ids=["P1"], preferred="纤维化性过敏性肺炎（fHP）",
                          rationale="暴露情况有鉴别价值", reconsider_if="暴露不成立")],
        recommended_workups=[
            RecommendedWorkup(
                item="支气管肺泡灌洗液细胞分类",
                priority="targeted",
                category="diagnostic",
                purpose="评估淋巴细胞比例",
                expected_impact="辅助区分 fHP 与 IPF",
                feasibility_note="评估耐受后进行",
            ),
            RecommendedWorkup(
                item="静息动脉血气分析",
                priority="essential",
                category="safety_baseline",
                purpose="定量低氧血症与通气状态",
                expected_impact="确定氧疗与操作安全底座",
                feasibility_note="床旁采血可行",
            ),
        ],
        cited_guideline_ids=["chk-stage-1", "chk-concl-1"],
        narrative_report_md="",
    )


def test_report_preserves_final_opinions_and_separates_plan_from_audit() -> None:
    decision = _decision_core()
    opinions = {
        spec: SpecialistOpinion(case_id="03", specialty=spec, clinical_summary=summary)
        for spec, summary in [
            ("pulmonology", "需进一步核实抗原暴露。"), ("radiology", "双肺上中叶见马赛克衰减。"),
            ("pathology", "组织学改变缺乏特异性。"),
        ]
    }
    md = render_clinical(decision, opinions)
    for label, opinion in zip(["呼吸科", "影像科", "病理科"], opinions.values(), strict=True):
        assert md.count(f"**{label}**　{opinion.clinical_summary}") == 1
    assert md.index("## 各科意见") < md.index("## 后续安排")
    assert all(md.count(w.item) == 1 for w in decision.recommended_workups)
    assert all(w.expected_impact not in md for w in decision.recommended_workups)
    assert all(w.feasibility_note in md for w in decision.recommended_workups)
    for token in ("风湿免疫科", "Stage", "消融", "指南", "chk-", "CT1", "评估过程"):
        assert token not in md


def test_urgent_diagnostic_check_is_listed_once_and_first():
    decision = _decision_core()
    decision.recommended_workups[0].urgent = True
    decision.recommended_workups.reverse()
    md = render_clinical(decision, {})
    assert md.index("**优先处理**") < md.index("**处置与用药安全**")
    assert md.count("支气管肺泡灌洗液细胞分类") == 1
    assert "**病因核查**" not in md


def test_minutes_stage1_empty_conclusions_and_no_guidelines() -> None:
    op = SpecialistOpinion(case_id="03", specialty="pulmonology", clinical_summary="核心基线缺失")
    stage1_core = MDDDecision(
        case_id="03",
        protocol=PROTOCOL, ablation_mode="usual",
        final_stage=1,
        stage_rationale="核心影像与肺功能资料缺失，暂不下达诊断。",
        conclusions=[],
        recommended_workups=[
            RecommendedWorkup(
                item="薄层胸部 HRCT",
                priority="essential",
                purpose="明确肺间质病变基本形态",
                expected_impact="建立后续鉴别基础",
                feasibility_note="评估耐受后进行",
            )
        ],
        cited_guideline_ids=[],
        narrative_report_md="",
    )

    md = render_clinical(stage1_core, {"pulmonology": op})
    assert "病因尚未明确" in md
    assert "薄层胸部 HRCT" in md
    assert "Stage" not in md and "治疗与随访" not in md


def test_minutes_stage3_renders_treatment_verbatim() -> None:
    op = SpecialistOpinion(case_id="03", specialty="pulmonology", clinical_summary="支持抗合成酶综合征相关ILD。")
    from tests.admission_fixtures import assessment
    stage3_core = MDDDecision(
        admission=assessment("抗合成酶综合征相关ILD", "S1"),
        case_id="03",
        protocol=PROTOCOL, ablation_mode="full",
        final_stage=3,
        stage_rationale="主诊断锚定稳固，无未解核心分歧。",
        conclusions=[
            DiagnosticConclusion(
                diagnosis="抗合成酶综合征相关ILD",
                priority="primary",
                rationale="抗 PL-7 抗体强阳性伴典型皮损。",
                supporting_fact_ids=["S1"],
                supporting_specialties=["pulmonology"],
            )
        ],
        recommended_workups=[],
        treatment_guidance=TreatmentGuidance(
            medications=[
                MedicationPlan(
                    drug="泼尼松",
                    scope="reference",
                    dose="0.5 mg/kg/d",
                    route="口服",
                    frequency="每日 1 次",
                    duration="4 周后评估减量",
                    adjustment="稳定后每 2–4 周逐步减量",
                    rationale="IIM-ILD 一线抗炎治疗参考方案",
                    missing_inputs=["体重", "活动性感染排查"],
                    chunk_id="chk-tx-1",
                    dose_excerpt="起始剂量 0.5–1 mg/kg/d 口服",
                )
            ],
            core_strategy="激素为基础联合免疫抑制。",
            pre_treatment_safety="先排除活动性感染并核实体重。",
            supportive_and_comorbidity_care="氧疗评估。",
            monitoring_and_followup="4 周复评肺功能与血常规。",
            cited_guidelines=[
                GuidelineCitation(
                    chunk_id="chk-tx-1",
                    document_name="010_IIM_ILD共识.pdf",
                    key_point="激素起始剂量参考。",
                )
            ],
        ),
        cited_guideline_ids=["chk-tx-1"],
        narrative_report_md="",
    )

    md = render_clinical(stage3_core, {"pulmonology": op})
    assert "【参考方案，暂不可直接执行】泼尼松　0.5 mg/kg/d，口服，每日 1 次，4 周后评估减量" in md
    assert "先排除活动性感染并核实体重。" in md
    assert "chk-tx-1" not in md and "Stage" not in md and "0.5–1" not in md


@pytest.mark.parametrize("mode", ["usual", "base", "feedback", "compare", "full"])
def test_save_publishes_each_group_as_an_independent_verifiable_unit(tmp_path: Path, mode: str):
    trace = run(mode)
    case = trace.case_id
    stem = format_run_stem(trace)
    assert stem == f"{case}_{trace.timestamp}_{mode}_{trace.run_id}"
    folder = save_mdd_outputs(trace, tmp_path)
    assert folder == tmp_path / PROTOCOL / mode / stem
    assert read_published_trace(folder, case, mode) == trace
    assert len(list(folder.iterdir())) == 5
    html = (folder / f"{stem}.html").read_text(encoding="utf-8")
    md = (folder / f"{stem}.md").read_text(encoding="utf-8")
    clinical = (folder / "clinical.html").read_text(encoding="utf-8")
    assert "病因尚未明确" in clinical
    for workup in trace.decision.recommended_workups:
        assert workup.item in clinical and workup.feasibility_note in clinical
        assert workup.purpose not in clinical
    assert all(t not in clinical for t in ("<script", "Stage", trace.run_id, "病例编号", PROTOCOL, "科研审计"))
    assert f"<title>ILD-MDD 会诊产物报告 · {case}</title>" in html
    assert f"<strong>病例编号：</strong>{case}" in html and "研究标识：" not in html
    assert f"**病例编号**：{case}" in md
    assert md.strip() == trace.decision.narrative_report_md
    for kind in ("decision", "trace"):
        assert f'"case_id": "{case}"' in (folder / f"{stem}_{kind}.json").read_text(encoding="utf-8")
    with pytest.raises(FileExistsError):
        save_mdd_outputs(trace, tmp_path / PROTOCOL)


def test_unselected_pending_results_are_visible_without_duplicate_actions():
    decision = _decision_core()
    decision.pending_gaps = [
        GlobalEvidenceGap(item=text, is_pending=True, reason_needed="追踪结果")
        for text in ("病原学培养", "追加染色")
    ]
    decision.recommended_workups[0].item = "追踪已送检结果：病原学培养"
    md = render_clinical(decision, {})
    assert md.count("病原学培养") == md.count("追加染色") == 1
    assert "## 待回报项目" in md


@pytest.mark.parametrize("finding", ["示例指标(ZZ)：3.7 mg/L", "示例指标 3.7 mg/L 升高", "尚不能确定QX是否正常"])
def test_signed_measurement_and_interpretation_are_not_rewritten(finding):
    decision = _decision_core()
    decision.conclusions[0].rationale = finding
    decision.conclusions[1].rationale = "次要判断未列入主要依据。"
    before = decision.model_dump()
    md = render_clinical(decision, {})
    assert finding + "。" in md
    assert decision.conclusions[1].rationale not in md
    assert decision.stage_rationale not in md
    assert decision.model_dump() == before
