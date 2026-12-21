"""schemas/mdd_state.py：Stage 1–3 门控一致性校验与共享板契约测试。"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from schemas.mdd_state import (
    ConflictRecord,
    DiagnosticConclusion,
    GatingDecision,
    MedicationPlan,
    MergedEvidenceSummary,
    RecommendedWorkup,
    SharedMDDState,
    TreatmentGuidance,
    dose_amounts,
)


def _workup(priority: str = "essential") -> RecommendedWorkup:
    return RecommendedWorkup(
        item="薄层胸部 HRCT",
        priority=priority,  # type: ignore[arg-type]
        purpose="评估肺间质病变形态学分布",
        expected_impact="区分 UIP 与 NSIP 等模式",
        feasibility_note="患者静息氧合尚可，可耐受常规薄层吸气扫描。",
    )


def _treatment() -> TreatmentGuidance:
    return TreatmentGuidance(
        withholding_reason="暂缺剂量依据。",
        core_strategy="明确诊断后启动抗纤维化策略方向评估。",
        pre_treatment_safety="启动前核查肝肾功能及血常规，排除活动性感染。",
        supportive_and_comorbidity_care="按需氧疗评估与合并症管理。",
        monitoring_and_followup="定期复查肝功能、症状负荷及肺功能演变。",
    )


def _conclusion(priority: str = "primary") -> DiagnosticConclusion:
    return DiagnosticConclusion(
        diagnosis="特发性肺纤维化",
        priority=priority,  # type: ignore[arg-type]
        support_strength="strong" if priority == "primary" else "weak",
        rationale="多学科证据支持",
        supporting_fact_ids=["CT1", "P1"],
        supporting_specialties=["radiology", "pulmonology"],
    )


def test_gating_decision_stage_1_rules() -> None:
    # Stage 1 允许空结论 + 至少 1 项最小必要补查
    valid_empty = GatingDecision(
        final_stage=1,
        stage_rationale="核心 HRCT 缺失，无法确立可靠候选方向。",
        conclusions=[],
        recommended_workups=[_workup()],
    )
    assert valid_empty.final_stage == 1

    # Stage 1 允许仅保留 secondary 弱待排方向
    valid_secondary = GatingDecision(
        final_stage=1,
        stage_rationale="核心基线缺失，仅保留初步待排线索。",
        conclusions=[_conclusion("secondary")],
        recommended_workups=[_workup()],
    )
    assert valid_secondary.conclusions[0].priority == "secondary"

    # Stage 1 禁止无补查、仅有 optional/targeted（无 essential）或出现 primary 结论
    with pytest.raises(ValidationError, match="essential"):
        GatingDecision(
            final_stage=1,
            stage_rationale="缺证据",
            conclusions=[],
            recommended_workups=[],
        )

    with pytest.raises(ValidationError, match="essential"):
        GatingDecision(
            final_stage=1,
            stage_rationale="仅给出补充参考检查",
            conclusions=[],
            recommended_workups=[_workup("optional")],
        )

    with pytest.raises(ValidationError, match="essential"):
        GatingDecision(
            final_stage=1,
            stage_rationale="仅给出针对性鉴别检查",
            conclusions=[],
            recommended_workups=[_workup("targeted")],
        )

    with pytest.raises(ValidationError, match="primary"):
        GatingDecision(
            final_stage=1,
            stage_rationale="拒诊",
            conclusions=[_conclusion("primary")],
            recommended_workups=[_workup()],
        )

    with pytest.raises(ValidationError, match="treatment_guidance"):
        GatingDecision(
            final_stage=1,
            stage_rationale="材料不足",
            conclusions=[],
            recommended_workups=[_workup()],
            treatment_guidance=_treatment(),
        )


def test_gating_decision_stage_2_and_3_rules() -> None:
    with pytest.raises(ValidationError, match="候选诊断"):
        GatingDecision(
            final_stage=2,
            stage_rationale="缺候选",
            conclusions=[],
            recommended_workups=[_workup()],
        )

    with pytest.raises(ValidationError, match="下一步检查"):
        GatingDecision(
            final_stage=2,
            stage_rationale="缺检查",
            conclusions=[_conclusion("primary")],
            recommended_workups=[],
        )

    with pytest.raises(ValidationError, match="treatment_guidance"):
        GatingDecision(
            final_stage=2,
            stage_rationale="初步判断",
            conclusions=[_conclusion("primary")],
            recommended_workups=[_workup()],
            treatment_guidance=_treatment(),
        )

    stage_2 = GatingDecision(
        final_stage=2,
        stage_rationale="需进一步补查",
        conclusions=[_conclusion("primary"), _conclusion("secondary")],
        recommended_workups=[_workup()],
    )
    assert len(stage_2.conclusions) == 2

    with pytest.raises(ValidationError, match="primary"):
        GatingDecision(
            final_stage=3,
            stage_rationale="无主要结论",
            conclusions=[_conclusion("secondary")],
            recommended_workups=[],
            treatment_guidance=_treatment(),
        )

    with pytest.raises(ValidationError, match="treatment_guidance"):
        GatingDecision(
            final_stage=3,
            stage_rationale="缺少用药指导",
            conclusions=[_conclusion("primary")],
            recommended_workups=[],
        )

    stage_3 = GatingDecision(
        final_stage=3,
        stage_rationale="多学科证据闭环",
        conclusions=[_conclusion("primary")],
        recommended_workups=[],
        treatment_guidance=_treatment(),
    )
    assert stage_3.final_stage == 3
    assert stage_3.treatment_guidance is not None


def test_shared_mdd_state_defaults() -> None:
    state = SharedMDDState(case_id="03", active_specialties=["radiology", "pulmonology"])
    assert state.ablation_mode == "A"
    assert state.current_round == 0
    assert state.max_rounds == 2

    merged = MergedEvidenceSummary(
        updated_conflicts=[
            ConflictRecord(
                conflict_id="D1",
                is_core=True,
                topic="影像征象",
                involved_specialties=["radiology", "pulmonology"],
                summary="已复核澄清",
                resolved=True,
                resolution_note="CT2 排除",
            )
        ]
    )
    assert merged.updated_conflicts[0].resolved is True
    assert _conclusion().supporting_fact_ids == ["CT1", "P1"]


@pytest.mark.parametrize("override", [
    {"supporting_fact_ids": []}, {"supporting_specialties": []}, {"support_strength": "weak"},
])
def test_stage3_requires_supported_main_conclusion(override: dict) -> None:
    with pytest.raises(ValidationError):
        GatingDecision(final_stage=3, stage_rationale="已评估",
                       conclusions=[_conclusion().model_dump() | override], treatment_guidance=_treatment())


def test_stage1_workup_cannot_hide_medication_or_omit_feasibility() -> None:
    for changes in ({"feasibility_note": "  "}, {"purpose": "加用模拟药5毫克"}):
        with pytest.raises(ValidationError):
            GatingDecision(final_stage=1, stage_rationale="缺乏依据",
                           recommended_workups=[_workup().model_dump() | changes])


def test_individualized_dose_requires_patient_evidence_and_no_unknown_inputs() -> None:
    plan = dict(drug="模拟药", scope="individualized", route="口服", dose="5 mg",
                frequency="每日一次", duration="一周复评", adjustment="不耐受时暂停",
                rationale="基线已核实", safety_assessment="已核查禁忌及相互作用", chunk_id="guide", dose_excerpt="模拟药 5 mg",
                supporting_fact_ids=["L1"], missing_inputs=[])
    assert MedicationPlan(**plan).dose == "5 mg"
    assert MedicationPlan(**(plan | dict(drug="模拟药（Example）", dose_excerpt="Example 5 mg once daily"))).dose == "5 mg"
    for invalid in (dict(missing_inputs=["感染"]), dict(supporting_fact_ids=[]),
                    dict(dose_excerpt="模拟药 15 mg"), dict(dose="酌情"), dict(scope="reference"),
                    dict(safety_assessment=None), dict(adjustment="改为20毫克"), dict(dose_excerpt="模拟药 5 mg/kg"), dict(dose_excerpt="另一种药 5 mg")):
        with pytest.raises(ValidationError):
            MedicationPlan(**(plan | invalid))


def test_dose_validation_supports_ranges_and_normalization() -> None:
    base = dict(
        drug="泼尼松",
        scope="individualized",
        route="口服",
        frequency="每日一次",
        duration="定期复评",
        adjustment="稳定后维持 5 mg/d",
        rationale="结合指南维持剂量",
        safety_assessment="已核查基线及禁忌",
        chunk_id="guide",
        dose_excerpt="泼尼松5~10 mg/d。",
        supporting_fact_ids=["L1"],
        missing_inputs=[],
    )
    for dose in ("5~10 mg/d", "5 mg/d", "7.5 mg/d", "10 mg/d"):
        assert MedicationPlan(**(base | dict(dose=dose))).dose == dose

    multi_range = base | dict(
        dose_excerpt="泼尼松 0.5~1.0 mg/kg/d，逐渐减至 5~10 mg/d",
        dose="0.5 mg/kg/d",
        adjustment="4~8周后减至 10 mg/d，必要时按 1 mg/kg/d 复评",
    )
    assert MedicationPlan(**multi_range).dose == "0.5 mg/kg/d"

    both_units = base | dict(dose_excerpt="泼尼松 5 mg ~ 10 mg", dose="7.5 mg", adjustment="维持")
    assert MedicationPlan(**both_units).dose == "7.5 mg"

    norm_plain = base | dict(drug="模拟药", dose_excerpt="模拟药 5.0 mg", dose="5毫克", adjustment="不耐受时暂停")
    assert MedicationPlan(**norm_plain).dose == "5毫克"

    norm_weight = base | dict(
        drug="模拟药", dose_excerpt="模拟药 1.0 mg/kg", dose="1 毫克/公斤", adjustment="不耐受时暂停"
    )
    assert MedicationPlan(**norm_weight).dose == "1 毫克/公斤"


def test_dose_validation_skips_narrative_fields_and_reports_unmatched() -> None:
    base = dict(
        drug="泼尼松",
        scope="individualized",
        route="口服",
        dose="5 mg/d",
        frequency="每日一次",
        duration="定期复评",
        adjustment="不耐受时暂停",
        rationale="避开既往 20 mg/d 引起的血糖波动",
        safety_assessment="患者既往口服泼尼松 20 mg/d，现空腹血糖偏高",
        chunk_id="guide",
        dose_excerpt="泼尼松5~10 mg/d。",
        supporting_fact_ids=["L1"],
        missing_inputs=[],
    )
    assert MedicationPlan(**base).dose == "5 mg/d"

    ref_plan = base | dict(
        scope="reference",
        safety_assessment=None,
        supporting_fact_ids=[],
        missing_inputs=["核实近 1 年激素累计剂量是否超 1 g"],
    )
    assert MedicationPlan(**ref_plan).scope == "reference"

    with pytest.raises(ValidationError, match=r"adjustment=20mg"):
        MedicationPlan(**(base | dict(adjustment="增至 20 mg/d")))

    with pytest.raises(ValidationError, match=r"dose=5mg/kg"):
        MedicationPlan(**(base | dict(dose="5 mg/kg")))

    mixed_unit = base | dict(
        drug="模拟药",
        dose_excerpt="模拟药 5 mg/kg - 10 mg",
        dose="7.5 mg",
        adjustment="维持",
    )
    with pytest.raises(ValidationError, match=r"dose=7\.5mg"):
        MedicationPlan(**mixed_unit)


def test_dose_amounts_expands_ranges_and_prevents_truncation() -> None:
    assert dose_amounts("泼尼松5~10 mg/d") == {"5mg", "10mg"}
    assert dose_amounts("0.5~1.0 mg/kg/d") == {"0.5mg/kg", "1mg/kg"}
    assert dose_amounts("5毫克") == {"5mg"}
    assert dose_amounts("模拟药 5 mg").issubset(dose_amounts("模拟药 15 mg")) is False


def test_unscoped_prescription_allows_sampling_volume_and_history() -> None:
    decision = GatingDecision(
        final_stage=2,
        stage_rationale="患者既往口服泼尼松 20 mg 反应不佳，仍需进一步鉴别。",
        conclusions=[
            _conclusion().model_dump()
            | {"rationale": "患者既往口服泼尼松 20 mg 反应不佳。"}
        ],
        recommended_workups=[
            _workup().model_dump() | {"item": "支气管肺泡灌洗 100 mL"}
        ],
    )
    assert decision.final_stage == 2

    with pytest.raises(ValidationError):
        GatingDecision(
            final_stage=2,
            stage_rationale="既往用过泼尼松 20 mg，现建议加用泼尼松 30 mg。",
            conclusions=[_conclusion()],
            recommended_workups=[_workup()],
        )
