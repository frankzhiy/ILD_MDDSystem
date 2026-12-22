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


def test_stage1_workup_requires_nonblank_feasibility() -> None:
    with pytest.raises(ValidationError):
        GatingDecision(final_stage=1, stage_rationale="缺乏依据",
                       recommended_workups=[_workup().model_dump() | {"feasibility_note": "  "}])


def test_ablation_audit_contracts_default_none_on_shared_state() -> None:
    from schemas.mdd_state import (
        ArbitrationRoundRecord,
        DiagnosticAxisState,
        FalsificationResult,
        GatingAuditResult,
        ObservedEvidenceItem,
    )

    state = SharedMDDState(case_id="03", active_specialties=["pulmonology"])
    assert state.falsification_result is None
    assert state.gating_audit is None
    rnd = ArbitrationRoundRecord(round_index=1)
    assert rnd.round_source == "chair"

    # 权威 HRCTPattern 闭集覆盖全部 14 项模式，拒绝任意自由文本
    for valid_pat in ("NSIP型", "结节病模式", "LAM模式", "无法归类"):
        assert DiagnosticAxisState(imaging_pattern=valid_pat, primary_etiology="结节病").imaging_pattern == valid_pat
    with pytest.raises(ValidationError):
        DiagnosticAxisState(imaging_pattern="典型UIP模式", primary_etiology="未知")  # type: ignore[arg-type]

    # 权威 HRCTSignKey 闭集校验
    for valid_key in ("cysts", "mosaic_attenuation", "pulmonary_artery"):
        item = ObservedEvidenceItem(
            evidence_id="E1",
            source_specialty="radiology",
            modality="radiology_sign",
            sign_key=valid_key,  # type: ignore[arg-type]
            statement="客观影像发现",
        )
        assert item.sign_key == valid_key
    with pytest.raises(ValidationError):
        ObservedEvidenceItem(
            evidence_id="E1",
            source_specialty="radiology",
            modality="radiology_sign",
            sign_key="invalid_sign",  # type: ignore[arg-type]
            statement="非法键名",
        )

    fr = FalsificationResult(
        triggered=False,
        baseline_state=DiagnosticAxisState(imaging_pattern="NSIP型", primary_etiology="结节病"),
    )
    ga = GatingAuditResult(
        baseline_state=DiagnosticAxisState(imaging_pattern="NSIP型", primary_etiology="结节病"),
        locked_stage=3,
        locking_rationale="无翻转项",
    )
    assert fr.probes_used == 0
    assert ga.locked_stage == 3


def test_individualized_dose_requires_patient_evidence_and_no_unknown_inputs() -> None:
    plan = dict(drug="模拟药", scope="individualized", route="口服", dose="5 mg",
                frequency="每日一次", duration="一周复评", adjustment="不耐受时暂停",
                rationale="基线已核实", safety_assessment="已核查禁忌及相互作用", chunk_id="guide",
                dose_excerpt="模拟药 5 mg", supporting_fact_ids=["L1"], missing_inputs=[])
    assert MedicationPlan(**plan).dose == "5 mg"
    assert MedicationPlan(**(plan | dict(dose_excerpt=None))).dose_excerpt is None
    # 等效换算、简称或非逐字摘录不再触发死板字面/数值拦截
    assert MedicationPlan(**(plan | dict(drug="甲泼尼龙", dose="40 mg", dose_excerpt="糖皮质激素按泼尼松等效剂量 0.5~1.0 mg/kg/d"))).dose == "40 mg"
    for invalid in (
        dict(missing_inputs=["感染"]),
        dict(supporting_fact_ids=[]),
        dict(scope="reference"),
        dict(safety_assessment=None),
    ):
        with pytest.raises(ValidationError):
            MedicationPlan(**(plan | invalid))


def test_treatment_guidance_mutual_exclusion_errors_are_explicit() -> None:
    base = dict(
        core_strategy="明确诊断后评估治疗方向。",
        pre_treatment_safety="用药前核查肝肾功及血常规。",
        supportive_and_comorbidity_care="对症支持治疗。",
        monitoring_and_followup="定期复评。",
    )
    with pytest.raises(ValidationError, match="不能同时为空"):
        TreatmentGuidance(**base)

    with pytest.raises(ValidationError, match="互斥，不能同时填写"):
        TreatmentGuidance(
            **base,
            withholding_reason="暂缺依据",
            medications=[dict(
                drug="模拟药", scope="reference", dose="5 mg", route="口服",
                frequency="每日一次", duration="一周复评", adjustment="不耐受时暂停",
                rationale="参考方案", missing_inputs=["肝功能"], chunk_id="guide",
            )],
        )


def test_gating_decision_allows_clinical_treatment_discussion_and_doses_in_rationale() -> None:
    decision = GatingDecision(
        final_stage=2,
        stage_rationale="患者既往口服泼尼松 20 mg 反应不佳，暂不建议启动糖皮质激素，待排查后再决定调整治疗方案。",
        conclusions=[
            _conclusion().model_dump()
            | {"rationale": "血清抗体 15 IU/mL 升高，尚不能排除感染，暂不启动免疫抑制剂。"}
        ],
        recommended_workups=[
            _workup().model_dump()
            | {
                "item": "支气管肺泡灌洗 100 mL",
                "expected_impact": "结果将直接决定后续调整治疗方案。",
            }
        ],
    )
    assert decision.final_stage == 2

    with pytest.raises(ValidationError):
        GatingDecision(
            final_stage=2,
            stage_rationale="关键鉴别未完成。",
            conclusions=[_conclusion()],
            recommended_workups=[_workup()],
            treatment_guidance=_treatment(),
        )
