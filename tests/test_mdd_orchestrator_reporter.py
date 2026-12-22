"""mdd_orchestrator/reporter.py：纯代码确定性渲染（结论置顶、分栏检查、无双写）与落盘测试。"""

from __future__ import annotations

from pathlib import Path

from intake.project import build_case_views
from mdd_orchestrator.reporter import (
    format_run_stem,
    generate_narrative_report,
    save_mdd_outputs,
)
from schemas.mdd_decision import MDDDecision, MDDRunMetrics, MDDTrace
from schemas.mdd_state import (
    DiagnosticConclusion,
    MedicationPlan,
    MergedEvidenceSummary,
    RecommendedWorkup,
    TreatmentGuidance,
)
from schemas.specialist_opinion import GuidelineCitation, SpecialistOpinion
from tests.factories import make_case_input


def _decision_core(*, include_guidelines: bool = True) -> MDDDecision:
    cites_stage = (
        [
            GuidelineCitation(
                chunk_id="chk-stage-1",
                document_name="026_纤维化性间质性肺疾病急性加重：国际工作组报告.pdf",
                key_point="急性呼吸恶化与急性加重的界定标准。",
            )
        ]
        if include_guidelines
        else []
    )
    cites_concl = (
        [
            GuidelineCitation(
                chunk_id="chk-concl-1",
                document_name="056_1-s2.0-S0012369221006863-main.pdf",
                key_point="马赛克衰减与气体陷闭支持 fHP。",
            )
        ]
        if include_guidelines
        else []
    )
    return MDDDecision(
        case_id="03",
        ablation_mode="A",
        final_stage=2,
        stage_rationale="现有证据支持纤维化性间质性肺疾病方向，但需明确是否存在抗原暴露与自身免疫累及。",
        stage_cited_guidelines=cites_stage,
        conclusions=[
            DiagnosticConclusion(
                diagnosis="纤维化性过敏性肺炎（fHP）",
                priority="primary",
                support_strength="moderate",
                rationale="上中肺马赛克衰减及气体陷闭倾向。",
                supporting_fact_ids=["CT1", "P1"],
                supporting_specialties=["radiology", "pulmonology"],
                limiting_points=["外源性抗原暴露史待进一步核实"],
                cited_guidelines=cites_concl,
            ),
            DiagnosticConclusion(
                diagnosis="特发性肺纤维化（IPF）",
                priority="secondary",
                support_strength="weak",
                rationale="若排除外源性暴露与 CTD，则列为重要备选。",
                supporting_fact_ids=["CT1"],
                supporting_specialties=["pulmonology"],
            ),
        ],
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
            RecommendedWorkup(
                item="完整肺功能（DLCO）",
                priority="optional",
                category="auxiliary_followup",
                purpose="量化弥散障碍严重度",
                expected_impact="建立随访基线",
                feasibility_note="待氧合改善后安排",
            ),
        ],
        cited_guideline_ids=["chk-stage-1", "chk-concl-1"] if include_guidelines else [],
        narrative_report_md="",
    )


def test_generate_narrative_report_orders_sections_and_avoids_duplicate_feasibility() -> None:
    decision_core = _decision_core()
    rad_op = SpecialistOpinion(case_id="03", specialty="radiology", clinical_summary="上中肺马赛克衰减。")
    pulm_op = SpecialistOpinion(
        case_id="03",
        specialty="pulmonology",
        clinical_summary="慢性气促伴弥散下降。",
        cited_guidelines=[
            GuidelineCitation(
                chunk_id="chk-concl-1",
                document_name="056_1-s2.0-S0012369221006863-main.pdf",
                key_point="马赛克衰减与气体陷闭支持 fHP。",
            )
        ],
    )

    md = generate_narrative_report(
        decision_core,
        latest_opinions={"radiology": rad_op, "pulmonology": pulm_op},
    )
    assert f"**病例编号**：{decision_core.case_id}" in md
    assert "**会诊决策深度**：Stage 2（初步判断与下一步检查）" in md
    assert "消融模式" not in md

    idx_concl = md.index("### 一、 会诊结论")
    idx_workup = md.index("### 二、 下一步检查安排")
    idx_spec = md.index("### 三、 各专科会诊意见")
    idx_guide = md.index("### 四、 参考指南")
    assert idx_concl < idx_workup < idx_spec < idx_guide

    assert "1. **纤维化性过敏性肺炎（fHP）**（主要结论 · 中等支持｜支持专科：影像科、呼吸科）" in md
    assert "待核实与局限" in md
    assert "2. **特发性肺纤维化（IPF）**（次要观点 · 弱支持｜支持专科：呼吸科）" in md

    assert "#### 诊断鉴别与分流" in md
    assert "#### 安全基线与合并症评估" in md
    assert "#### 辅助评估与暂缓项" in md
    assert md.index("#### 诊断鉴别与分流") < md.index("#### 安全基线与合并症评估") < md.index("#### 辅助评估与暂缓项")

    # 可行性说明只出现一次，无旧版重复括号追加
    assert md.count("评估耐受后进行") == 1
    assert md.count("床旁采血可行") == 1
    assert "（可行性评估：" not in md

    # 去重指南标题与要点
    assert md.count("《1-s2.0-S0012369221006863-main》") == 1
    assert "- **《纤维化性间质性肺疾病急性加重：国际工作组报告》**：急性呼吸恶化与急性加重的界定标准。" in md
    assert "- **影像科**：上中肺马赛克衰减。" in md
    assert "- **呼吸科**：慢性气促伴弥散下降。" in md


def test_generate_narrative_report_stage1_empty_conclusions_and_no_guidelines() -> None:
    op = SpecialistOpinion(case_id="03", specialty="pulmonology", clinical_summary="核心基线缺失")
    stage1_core = MDDDecision(
        case_id="03",
        ablation_mode="A",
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

    md = generate_narrative_report(stage1_core, latest_opinions={"pulmonology": op})
    assert "Stage 1" in md
    assert "暂不下达诊断结论" in md
    assert "1. **薄层胸部 HRCT**（最小必要）" in md
    assert "本次会诊未引用特定检索指南片段。" in md
    assert "治疗方案与用药指导" not in md


def test_generate_narrative_report_stage3_renders_treatment_verbatim() -> None:
    op = SpecialistOpinion(case_id="03", specialty="pulmonology", clinical_summary="支持抗合成酶综合征相关ILD。")
    stage3_core = MDDDecision(
        case_id="03",
        ablation_mode="A+C",
        final_stage=3,
        stage_rationale="主诊断锚定稳固，无未解核心分歧。",
        conclusions=[
            DiagnosticConclusion(
                diagnosis="抗合成酶综合征相关ILD",
                priority="primary",
                support_strength="strong",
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

    md = generate_narrative_report(stage3_core, latest_opinions={"pulmonology": op})
    assert "### 三、 治疗方案与用药指导" in md
    assert "### 四、 各专科会诊意见" in md
    assert "### 五、 参考指南" in md
    assert "【参考方案，暂不可直接执行】泼尼松　0.5 mg/kg/d，口服，每日 1 次，4 周后评估减量" in md
    assert "当前多学科证据链已满足诊断收敛条件，暂无需追加新的诊断性检查。" in md
    assert "消融模式" not in md


def test_save_mdd_outputs_uses_real_case_id_end_to_end(tmp_path: Path) -> None:
    views = build_case_views(make_case_input("10128866"))
    op = SpecialistOpinion(case_id="10128866", specialty="pulmonology", clinical_summary="摘要")
    decision = _decision_core().model_copy(
        update={
            "case_id": "10128866",
            "ablation_mode": "A+B",
            "narrative_report_md": "# 间质性肺疾病多学科会诊纪要\n\n**病例编号**：10128866\n\n摘要。",
        }
    )
    trace = MDDTrace(
        run_id="run99",
        timestamp="20261222_152058",
        case_id="10128866",
        ablation_mode="A+B",
        case_views=views,
        initial_opinions={"pulmonology": op},
        latest_opinions={"pulmonology": op},
        merged_evidence=MergedEvidenceSummary(),
        decision=decision,
        metrics=MDDRunMetrics(
            ablation_mode="A+B",
            active_specialties=["pulmonology"],
            has_hrct=False,
            arbitration_rounds_used=0,
        ),
    )

    stem = format_run_stem(trace)
    assert stem == "10128866_20261222_152058_A_B_run99"

    out_dir = save_mdd_outputs(trace, output_root=tmp_path)
    assert out_dir == tmp_path / "A+B" / stem
    html_text = (out_dir / f"{stem}.html").read_text(encoding="utf-8")
    md_text = (out_dir / f"{stem}.md").read_text(encoding="utf-8")
    decision_text = (out_dir / f"{stem}_decision.json").read_text(encoding="utf-8")
    trace_text = (out_dir / f"{stem}_trace.json").read_text(encoding="utf-8")

    assert "<title>ILD-MDD 会诊产物报告 · 10128866</title>" in html_text
    assert "<strong>病例编号：</strong>10128866" in html_text
    assert "研究标识：" not in html_text
    assert "**病例编号**：10128866" in md_text
    assert '"case_id": "10128866"' in decision_text
    assert '"case_id": "10128866"' in trace_text
