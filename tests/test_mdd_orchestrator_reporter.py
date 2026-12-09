"""mdd_orchestrator/reporter.py：防漂移校验（Stage、结论覆盖、防治疗越界）与落盘测试。"""

from __future__ import annotations

from pathlib import Path

from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart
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
from schemas.specialist_opinion import SpecialistOpinion
from tests.factories import make_intake


def _decision_core() -> MDDDecision:
    return MDDDecision(
        case_id="03",
        ablation_mode="A",
        final_stage=2,
        stage_rationale="现有证据支持纤维化性间质性肺疾病方向，但需明确是否存在抗原暴露与自身免疫累及。",
        conclusions=[
            DiagnosticConclusion(
                diagnosis="纤维化性过敏性肺炎（fHP）",
                priority="primary",
                support_strength="moderate",
                rationale="上中肺马赛克衰减及气体陷闭倾向。",
                supporting_specialties=["radiology", "pulmonology"],
            ),
            DiagnosticConclusion(
                diagnosis="特发性肺纤维化（IPF）",
                priority="secondary",
                support_strength="weak",
                rationale="若排除外源性暴露与 CTD，则列为重要备选。",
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
        cited_guideline_ids=[],
        narrative_report_md="",
    )


def test_reporter_anti_drift_validator_catches_stage_missing_diagnosis_and_treatment() -> None:
    attempts = 0
    decision_core = _decision_core()
    op = SpecialistOpinion(case_id="03", specialty="pulmonology", clinical_summary="慢性气促")

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal attempts
        attempts += 1
        assert info.function_tools == []
        if attempts == 1:
            # 缺少 Stage 2 标示且遗漏次要观点
            return ModelResponse(
                parts=[
                    TextPart(
                        "### 会诊纪要\n\n本例主要考虑纤维化性过敏性肺炎，建议完善支气管肺泡灌洗液细胞分类检查以协助鉴别，其余各科观点已汇总。"
                    )
                ]
            )
        if attempts == 2:
            # 包含了 Stage 2 与全部诊断名，但越界给出药物治疗方案
            return ModelResponse(
                parts=[
                    TextPart(
                        "### 会诊纪要\n\n本次决策深度为 Stage 2。主要结论为纤维化性过敏性肺炎，次要观点待排特发性肺纤维化。建议完善支气管肺泡灌洗液细胞分类，并建议给予口服泼尼松抗炎治疗。"
                    )
                ]
            )
        return ModelResponse(
            parts=[
                TextPart(
                    "### ILD-MDD 会诊纪要\n\n"
                    "**决策深度**：Stage 2（初步鉴别与下一步检查）。\n\n"
                    "**主要结论**：纤维化性过敏性肺炎；**次要观点**：特发性肺纤维化。\n\n"
                    "**下一步检查建议**：行支气管肺泡灌洗液细胞分类检查。"
                )
            ]
        )

    md = generate_narrative_report(
        decision_core,
        initial_opinions={"pulmonology": op},
        latest_opinions={"pulmonology": op},
        arbitration_rounds=[],
        merged_evidence=MergedEvidenceSummary(confirmed_key_findings=["慢性起病"]),
        valid_chunk_ids=set(),
        model=FunctionModel(respond),
        config=LLMParams(temperature=0.2),
    )
    assert attempts == 3
    assert "Stage 2" in md
    assert "纤维化性过敏性肺炎" in md
    assert "特发性肺纤维化" in md


def test_reporter_accepts_paraphrased_lung_disease_and_acronym() -> None:
    op = SpecialistOpinion(case_id="03", specialty="pulmonology", clinical_summary="慢性气促")
    core = _decision_core().model_copy(
        update={
            "conclusions": [
                DiagnosticConclusion(
                    diagnosis="纤维化性间质性肺病急性加重（AE-fILD），未证实亦未排除",
                    priority="primary",
                    support_strength="moderate",
                    rationale="需排查感染或急性加重。",
                    supporting_specialties=["pulmonology"],
                )
            ]
        }
    )

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del messages, info
        return ModelResponse(
            parts=[
                TextPart(
                    "### ILD-MDD 会诊纪要\n\n"
                    "**决策深度**：Stage 2（初步鉴别与下一步检查）。\n\n"
                    "**主要待排观点**：纤维化性间质性肺疾病急性加重（AE-fILD）目前未证实亦未排除。"
                )
            ]
        )

    md = generate_narrative_report(
        core,
        initial_opinions={"pulmonology": op},
        latest_opinions={"pulmonology": op},
        arbitration_rounds=[],
        merged_evidence=MergedEvidenceSummary(confirmed_key_findings=["急性气促"]),
        valid_chunk_ids=set(),
        model=FunctionModel(respond),
        config=LLMParams(temperature=0.35),
    )
    assert "AE-fILD" in md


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
    core = _decision_core()
    attempts = 0

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal attempts
        attempts += 1
        del messages, info
        if attempts == 1:
            return ModelResponse(
                parts=[
                    TextPart(
                        "### ILD-MDD 会诊纪要\n\n"
                        "**会诊日期**：202X年X月X日\n"
                        "本次决策深度为 Stage 2，考虑纤维化性过敏性肺炎及特发性肺纤维化。"
                    )
                ]
            )
        return ModelResponse(
            parts=[
                TextPart(
                    "### 间质性肺疾病多学科会诊纪要\n\n"
                    "经多学科团队综合讨论，本次决策深度定位为 Stage 2，目前重点考虑纤维化性过敏性肺炎，同时需注意与特发性肺纤维化相鉴别，建议按计划完善支气管肺泡灌洗细胞分类检查。"
                )
            ]
        )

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
