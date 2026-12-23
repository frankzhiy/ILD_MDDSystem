"""会诊纪要的临床内容、输入隔离与落盘测试。"""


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


def _stub_reporter_model(text: str) -> FunctionModel:
    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        request = str(messages)
        for hidden in ("final_stage", "initial_summary", "arbitration", "chk-", "stage_rationale", "ablation_mode", "CT1"):
            assert hidden not in request
        assert "feasibility_note" not in request and "recommended_workups" not in request
        return ModelResponse(parts=[ToolCallPart("final_result", {"assessment": text})])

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


def test_reporter_receives_only_records_cited_by_the_leading_diagnosis():
    def respond(messages, info):
        request = str(messages)
        assert "原始抗原暴露记录" in request
        assert "无关病史" not in request
        assert "P1" not in request
        assert "待核实事项" not in request and "支气管肺泡灌洗液细胞分类" not in request
        assert "key_limitation" not in info.output_tools[0].parameters_json_schema["properties"]
        return ModelResponse(parts=[ToolCallPart("final_result", {"assessment": "考虑过敏性肺炎。"})])

    generate_narrative_report(
        _decision_core(),
        latest_opinions={},
        source_facts={"P1": "原始抗原暴露记录", "P2": "无关病史"},
        model=FunctionModel(respond),
        config=LLMParams(max_steps=4),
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
    md = generate_narrative_report(decision, latest_opinions=opinions,
        model=_stub_reporter_model("目前倾向纤维化性过敏性肺炎。"), config=LLMParams(max_steps=4))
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
    md = generate_narrative_report(
        decision, latest_opinions={}, model=_stub_reporter_model("上中肺马赛克衰减。"),
        config=LLMParams(max_steps=4),
    )
    assert md.index("**优先处理**") < md.index("**处置与用药安全**")
    assert md.count("支气管肺泡灌洗液细胞分类") == 1
    assert "**病因核查**" not in md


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
        latest_opinions={"pulmonology": op},
        model=_stub_reporter_model("现有资料不足以确定病因。"),
        config=LLMParams(max_steps=4),
    )
    assert "薄层胸部 HRCT" in md
    assert "Stage" not in md and "治疗与随访" not in md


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
        latest_opinions={"pulmonology": op},
        model=_stub_reporter_model("目前支持抗合成酶综合征相关 ILD。"),
        config=LLMParams(max_steps=4),
    )
    assert "【参考方案，暂不可直接执行】泼尼松　0.5 mg/kg/d，口服，每日 1 次，4 周后评估减量" in md
    assert "先排除活动性感染并核实体重。" in md
    assert "chk-tx-1" not in md and "Stage" not in md and "0.5–1" not in md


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

    clinical = (out_dir / "clinical.html").read_text(encoding="utf-8")
    assert "摘要。" in clinical and "10128866" not in clinical
    assert "检查与复核明细" in clinical
    for workup in trace.decision.recommended_workups:
        assert workup.item in clinical and workup.feasibility_note in clinical
        assert workup.purpose not in clinical
    assert all(t not in clinical for t in ("<script", "Stage", "run99", "A+B", "科研审计"))
    assert "<title>ILD-MDD 会诊产物报告 · 10128866</title>" in html_text
    assert "<strong>病例编号：</strong>10128866" in html_text
    assert "研究标识：" not in html_text
    assert "**病例编号**：10128866" in md_text
    assert '"case_id": "10128866"' in decision_text
    assert '"case_id": "10128866"' in trace_text


def test_unselected_pending_results_are_visible_without_duplicate_actions():
    from schemas.mdd_state import GlobalEvidenceGap
    decision = _decision_core()
    decision.pending_gaps = [
        GlobalEvidenceGap(item=text, is_pending=True, reason_needed="追踪结果")
        for text in ("病原学培养", "追加染色")
    ]
    decision.recommended_workups[0].item = "追踪已送检结果：病原学培养"
    md = generate_narrative_report(decision, latest_opinions={}, model=_stub_reporter_model("尚待核实。"),
                                   config=LLMParams(max_steps=3))
    assert md.count("病原学培养") == md.count("追加染色") == 1
    assert "## 待回报项目" in md


def test_secondary_only_stage_two_keeps_cause_open_and_checks_sex_before_publication():
    from schemas.case_views import BaseAnchors

    decision = _decision_core()
    decision.conclusions[0].priority = "secondary"
    attempts = []

    def respond(messages, info):
        request = str(messages)
        assert "尚无首选病因" in request and "倾向该病因" not in request
        assert "待鉴别的病因" in request and "基本资料" in request
        attempts.append(1)
        sentence = "患者为男性，病因未定。" if len(attempts) == 1 else "已明确肺纤维化，病因尚待鉴别。"
        return ModelResponse(parts=[ToolCallPart("final_result", {"assessment": sentence})])

    md = generate_narrative_report(
        decision, latest_opinions={}, base_anchors=BaseAnchors(sex="女"),
        model=FunctionModel(respond), config=LLMParams(max_steps=4),
    )
    assert len(attempts) == 2
    assert "病因尚待鉴别" in md and "男性" not in md
    assert all(c.priority == "secondary" for c in decision.conclusions)


def test_reporter_checks_only_new_explicit_readings_of_cited_neutral_labs():
    from schemas.case_views import ClinicalFact, Measurement

    decision = _decision_core()
    item = ClinicalFact(
        fact_id="P1", content="示例指标(ZZ)：3.7 mg/L", source_field="lab.example",
        polarity="neutral", measurement=Measurement(value=3.7),
    )
    hidden = item.model_copy(update={"fact_id": "P2", "content": "未引用检查：2 ng/L"})
    responses = iter(["ZZ 3.7 mg/L偏高，病因待鉴别。", "ZZ 3.7 mg/L，病因待鉴别。"])

    def respond(messages, info):
        assert "未引用检查" not in str(messages)
        return ModelResponse(parts=[ToolCallPart("final_result", {"assessment": next(responses)})])

    md = generate_narrative_report(
        decision, latest_opinions={}, clinical_facts=[item, hidden],
        source_facts={f.fact_id: f.content for f in (item, hidden)},
        model=FunctionModel(respond), config=LLMParams(max_steps=4),
    )
    assert "偏高" not in md and "3.7 mg/L" in md


def test_lab_check_honors_existing_interpretation_and_distinguishes_other_names():
    import pytest
    from pydantic_ai import ModelRetry
    from mdd_orchestrator.reporter import _check_lab_interpretations
    from schemas.case_views import ClinicalFact, Measurement

    item = ClinicalFact(
        fact_id="L1", content="示例值(QX)：1.5 mg/L", source_field="lab.example",
        polarity="neutral", measurement=Measurement(value=1.5),
    )
    evidence = [item.content, "示例值 1.5 mg/L 升高"]
    for allowed in ("QX升高", "AQX偏低", "示例值1.5 mg/L", "尚不能确定QX是否正常"):
        _check_lab_interpretations([item], evidence, allowed)
    for invented in ("QX偏低", "示例值：1.5 mg/L正常", "示例值(QX)：1.5 mg/L正常", "QX 临界"):
        with pytest.raises(ModelRetry):
            _check_lab_interpretations([item], evidence, invented)
