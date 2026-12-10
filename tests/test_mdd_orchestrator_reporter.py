"""mdd_orchestrator/reporter.py：防漂移校验（Stage、结论覆盖、防治疗越界）与落盘测试。"""

from __future__ import annotations

from pathlib import Path

from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from configs.llm_config import LLMParams
from intake.project import build_case_views
from mdd_orchestrator.reporter import (
    _clean_wrapped_markdown,
    generate_narrative_report,
    save_mdd_outputs,
)
from schemas.case_views import CaseInput
from schemas.mdd_decision import MDDDecision, MDDRunMetrics, MDDTrace
from schemas.mdd_state import (
    DiagnosticConclusion,
    MergedEvidenceSummary,
    RecommendedWorkup,
)
from schemas.specialist_opinion import GuidelineCitation, SpecialistOpinion
from tests.factories import make_intake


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
                purpose="评估淋巴细胞比例",
                expected_impact="辅助区分 fHP 与 IPF",
            )
        ],
        cited_guideline_ids=["chk-stage-1", "chk-concl-1"] if include_guidelines else [],
        narrative_report_md="",
    )


def _draft_args(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "opening_overview": "本次会诊围绕患者纤维化性间质性肺病方向展开多学科评估。",
        "synthesis_lead": "多学科专家就当前初步诊断方向与下一步检查计划形成一致意见。",
        "conclusion_narratives": [
            "胸部 CT 提示上中肺马赛克衰减及气体陷闭倾向，当前临床与影像线索支持纤维化性过敏性肺炎（fHP），但尚不能排除外源性抗原未查明的情况。",
            "若后续完善检查排除了外源性致敏暴露与结缔组织病相关因素，特发性肺纤维化（IPF）仍为重要待鉴别方向。",
        ],
        "specialty_narratives": {
            "pulmonology": "呼吸科结合慢性气促与肺功能弥散减低，建议重点排查抗原暴露。",
        },
        "workup_narratives": [
            "完善支气管肺泡灌洗液细胞分类以评估淋巴细胞比例，从而协助区分纤维化性过敏性肺炎与特发性肺纤维化。",
        ],
        "guideline_summaries": [
            "界定了急性呼吸恶化与急性加重的临床及影像判定标准。",
            "指出马赛克衰减与气体陷闭等影像特征对过敏性肺炎的提示意义。",
        ],
    }
    base.update(overrides)
    return base


def test_reporter_locked_skeleton_catches_slot_mismatch_polarity_flip_and_treatment() -> None:
    attempts = 0
    decision_core = _decision_core()
    op = SpecialistOpinion(case_id="03", specialty="pulmonology", clinical_summary="慢性气促")

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal attempts
        attempts += 1
        assert info.function_tools == []
        if attempts == 1:
            # 遗漏第二条结论且缺参考指南
            args = _draft_args(conclusion_narratives=["仅一条结论"], guideline_summaries=[])
        elif attempts == 2:
            # 把 primary 结论反转改写为“已排除”
            args = _draft_args(
                conclusion_narratives=[
                    "结合现有资料，已排除纤维化性过敏性肺炎，不予考虑。",
                    "需与特发性肺纤维化鉴别。",
                ]
            )
        elif attempts == 3:
            # 越界给出药物治疗方案
            args = _draft_args(
                workup_narratives=["建议完善支气管肺泡灌洗液细胞分类，并建议给予口服泼尼松抗炎治疗。"]
            )
        else:
            args = _draft_args()
        return ModelResponse(parts=[ToolCallPart(tool_name="final_result", args=args)])

    md = generate_narrative_report(
        decision_core,
        initial_opinions={"pulmonology": op},
        latest_opinions={"pulmonology": op},
        arbitration_rounds=[],
        merged_evidence=MergedEvidenceSummary(confirmed_key_findings=["慢性起病"]),
        valid_chunk_ids={"chk-stage-1", "chk-concl-1"},
        model=FunctionModel(respond),
        config=LLMParams(temperature=0.2, max_retries=3),
    )
    assert attempts == 4
    assert "**会诊决策深度**：Stage 2（初步鉴别与下一步检查）" in md
    assert "1. **纤维化性过敏性肺炎（fHP）**（主要结论）：" in md
    assert "2. **特发性肺纤维化（IPF）**（次要观点）：" in md
    assert "* **呼吸科**：" in md
    assert "1. **支气管肺泡灌洗液细胞分类**（针对性鉴别）：" in md
    assert "* **《纤维化性间质性肺疾病急性加重：国际工作组报告》**：" in md
    assert "* **《1-s2.0-S0012369221006863-main》**：" in md


def test_reporter_allows_non_exclusion_phrases_and_handles_stage1_empty_conclusions() -> None:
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
            )
        ],
        cited_guideline_ids=[],
        narrative_report_md="",
    )

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del messages, info
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="final_result",
                    args=_draft_args(
                        conclusion_narratives=[],
                        workup_narratives=["当前无法排除间质性肺病变基础，尚不能排除急性肺部感染，需先完成薄层胸部 HRCT。"],
                        guideline_summaries=[],
                    ),
                )
            ]
        )

    md = generate_narrative_report(
        stage1_core,
        initial_opinions={"pulmonology": op},
        latest_opinions={"pulmonology": op},
        arbitration_rounds=[],
        merged_evidence=MergedEvidenceSummary(),
        valid_chunk_ids=set(),
        model=FunctionModel(respond),
        config=LLMParams(temperature=0.35),
    )
    assert "Stage 1" in md
    assert "暂不下达诊断结论" in md
    assert "1. **薄层胸部 HRCT**（最小必要）：" in md


def test_clean_wrapped_markdown_repairs_broken_headings_words_and_tables() -> None:
    broken = (
        "#\n 间质性肺疾病多学科会诊纪要\n\n"
        "### 二、 各专科会\n诊意见\n\n"
        "### 四\n、 参考指南\n\n"
        "1.  **重度纤维化性 IL\nD 背景下的急性呼吸恶化**：患者既往因 COVID\n-19 肺炎遗留重度肺间质改变，"
        "本次鼻导管流量从 4 L/\nmin 上调至 5 L/min。\n\n"
        "| 优先级 | 检查项目 |\n"
        "| :--- |\n :--- |\n"
        "| **必需** | 补测指脉氧及\n血气分析 |\n\n"
        "* **《指南一》**：说明一。\n"
        "*\n**《指南二》**：说明二。\n"
    )
    cleaned = _clean_wrapped_markdown(broken)
    assert "# 间质性肺疾病多学科会诊纪要" in cleaned
    assert "### 二、 各专科会诊意见" in cleaned
    assert "### 四、 参考指南" in cleaned
    assert "重度纤维化性 ILD 背景下的急性呼吸恶化" in cleaned
    assert "COVID-19" in cleaned
    assert "4 L/min" in cleaned
    assert "| :--- | :--- |" in cleaned
    assert "| **必需** | 补测指脉氧及血气分析 |" in cleaned
    assert "* **《指南一》**：说明一。\n* **《指南二》**：说明二。" in cleaned


def test_reporter_rejects_placeholder_date_via_retry() -> None:
    op = SpecialistOpinion(case_id="03", specialty="pulmonology", clinical_summary="慢性气促")
    core = _decision_core(include_guidelines=False)
    attempts = 0

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal attempts
        attempts += 1
        del messages, info
        if attempts == 1:
            args = _draft_args(
                opening_overview="**会诊日期**：202X年X月X日，开展多学科会诊。",
                guideline_summaries=[],
            )
        else:
            args = _draft_args(guideline_summaries=[])
        return ModelResponse(parts=[ToolCallPart(tool_name="final_result", args=args)])

    md = generate_narrative_report(
        core,
        initial_opinions={"pulmonology": op},
        latest_opinions={"pulmonology": op},
        arbitration_rounds=[],
        merged_evidence=MergedEvidenceSummary(confirmed_key_findings=["慢性气促"]),
        valid_chunk_ids=set(),
        model=FunctionModel(respond),
        config=LLMParams(temperature=0.35),
    )
    assert attempts == 2
    assert "202X" not in md
    assert "纤维化性过敏性肺炎（fHP）" in md
    assert "特发性肺纤维化（IPF）" in md


def test_save_mdd_outputs_writes_all_four_artifacts(tmp_path: Path) -> None:
    intake = make_intake("03")
    views = build_case_views(CaseInput(case_id="03", raw_text="text"), intake)
    op = SpecialistOpinion(case_id="03", specialty="pulmonology", clinical_summary="摘要")
    decision = _decision_core().model_copy(
        update={"narrative_report_md": "# 会诊纪要\n\nStage 2 纤维化性过敏性肺炎、特发性肺纤维化。"}
    )
    trace = MDDTrace(
        run_id="run01",
        timestamp="20261209_120000",
        case_id="03",
        ablation_mode="A",
        case_views=views,
        initial_opinions={"pulmonology": op},
        latest_opinions={"pulmonology": op},
        merged_evidence=MergedEvidenceSummary(),
        decision=decision,
        metrics=MDDRunMetrics(
            ablation_mode="A",
            active_specialties=["pulmonology"],
            has_hrct=False,
            arbitration_rounds_used=0,
        ),
    )

    out_dir = save_mdd_outputs(trace, output_root=tmp_path)
    assert (out_dir / "decision.json").is_file()
    assert (out_dir / "report.md").is_file()
    assert (out_dir / "trace.json").is_file()
    assert (out_dir / "report.html").is_file()
