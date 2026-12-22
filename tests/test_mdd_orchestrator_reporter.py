"""mdd_orchestrator/reporter.py：reporter 锁定经典骨架、无重复可行性、折叠参考指南与落盘测试。"""

from __future__ import annotations

from pathlib import Path

from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from configs.llm_config import LLMParams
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


def _stub_reporter_model(
    *,
    opening: str = "患者因慢性气促就诊，呼吸科与影像科围绕纤维化性间质性肺疾病开展多学科讨论，本轮给出初步判断与分层检查方案。",
    synthesis: str = "综合多学科实证，当前优先围绕纤维化性过敏性肺炎与特发性肺纤维化推进鉴别分流。",
    conclusions: list[str] | None = None,
    specialties: dict[str, str] | None = None,
    workups: list[str] | None = None,
) -> FunctionModel:
    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del messages, info
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="final_result",
                    args={
                        "opening_overview": opening,
                        "synthesis_lead": synthesis,
                        "conclusion_narratives": conclusions or [],
                        "specialty_narratives": specialties or {},
                        "workup_narratives": workups or [],
                    },
                )
            ]
        )

    return FunctionModel(respond)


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
        ],
        cited_guideline_ids=["chk-stage-1", "chk-concl-1"] if include_guidelines else [],
        narrative_report_md="",
    )


def test_generate_narrative_report_restores_classic_skeleton_and_collapsible_guidelines() -> None:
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
        initial_opinions={"radiology": rad_op, "pulmonology": pulm_op},
        latest_opinions={"radiology": rad_op, "pulmonology": pulm_op},
        merged_evidence=MergedEvidenceSummary(confirmed_key_findings=["上中肺马赛克衰减"]),
        valid_chunk_ids={"chk-stage-1", "chk-concl-1"},
        model=_stub_reporter_model(
            conclusions=[
                "上中肺马赛克衰减与气体陷闭倾向支持该方向，外源性抗原暴露史待核实。",
                "若后续排除外源性暴露与结缔组织病，可列为重要备选。",
            ],
            specialties={
                "radiology": "双肺上中叶见马赛克衰减。",
                "pulmonology": "慢性气促伴弥散功能下降。",
            },
            workups=[
                "用于评估淋巴细胞比例以区分过敏性肺炎与特发性肺纤维化，须评估患者耐受后实施。",
                "床旁采血定量低氧血症与通气状态，为氧疗及后续操作建立安全基线。",
            ],
        ),
        config=LLMParams(max_steps=4),
    )
    assert f"**病例编号**：{decision_core.case_id}" in md
    assert "**会诊决策深度**：Stage 2（初步判断与下一步检查）" in md
    assert "消融模式" not in md

    idx_overview = md.index("患者因慢性气促就诊")
    idx_concl = md.index("### 一、 综合会诊意见")
    idx_spec = md.index("### 二、 各专科会诊意见")
    idx_workup = md.index("### 三、 下一步检查安排")
    idx_guide = md.index("### 四、 参考指南")
    assert idx_overview < idx_concl < idx_spec < idx_workup < idx_guide

    assert "1. **纤维化性过敏性肺炎（fHP）**（主要结论）：" in md
    assert "2. **特发性肺纤维化（IPF）**（次要观点）：" in md
    assert "* **影像科**：双肺上中叶见马赛克衰减。" in md
    assert "* **呼吸科**：慢性气促伴弥散功能下降。" in md
    assert "（可行性评估：" not in md

    # 折叠指南块去重保序且突出书名
    assert md.count("《1-s2.0-S0012369221006863-main》") == 1
    assert "<details>\n<summary><strong>《纤维化性间质性肺疾病急性加重：国际工作组报告》</strong>（引用 1 条要点）</summary>" in md
    assert "- 急性呼吸恶化与急性加重的界定标准。" in md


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

    md = generate_narrative_report(
        stage1_core,
        initial_opinions={"pulmonology": op},
        latest_opinions={"pulmonology": op},
        model=_stub_reporter_model(
            specialties={"pulmonology": "核心基线资料缺失，建议优先补查。"},
            workups=["明确间质病变基本形态，评估患者耐受后实施。"],
        ),
        config=LLMParams(max_steps=4),
    )
    assert "Stage 1" in md
    assert "暂不下达诊断结论" in md
    assert "1. **薄层胸部 HRCT**（最小必要）：" in md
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

    md = generate_narrative_report(
        stage3_core,
        initial_opinions={"pulmonology": op},
        latest_opinions={"pulmonology": op},
        valid_chunk_ids={"chk-tx-1"},
        model=_stub_reporter_model(
            conclusions=["抗 PL-7 强阳性伴典型皮损，支持该诊断确立。"],
            specialties={"pulmonology": "临床与血清学支持抗合成酶综合征相关 ILD。"},
        ),
        config=LLMParams(max_steps=4),
    )
    assert "### 一、 综合会诊意见" in md
    assert "### 二、 各专科会诊意见" in md
    assert "### 三、 下一步检查安排" in md
    assert "### 四、 治疗方案与用药指导" in md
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
