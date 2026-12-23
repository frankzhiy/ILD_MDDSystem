"""schemas/mdd_decision.py：双层输出、统一指标与 Trace 契约序列化测试。"""

from __future__ import annotations

from intake.project import build_case_views
from schemas.case_views import CaseInput
from schemas.mdd_decision import MDDDecision, MDDRunMetrics, MDDTrace
from schemas.mdd_state import (
    ConflictRecord,
    DiagnosticConclusion,
    MergedEvidenceSummary,
    RecommendedWorkup,
    ResolvedFalseGap,
)
from schemas.specialist_opinion import GuidelineCitation, SpecialistOpinion
from tests.factories import make_case_input, make_sample_intake


def test_mdd_decision_and_trace_round_trip() -> None:
    record = make_sample_intake("03")
    views = build_case_views(make_case_input("03"), record)
    op_rad = SpecialistOpinion(case_id="03", specialty="radiology", clinical_summary="NSIP 模式")
    op_pul = SpecialistOpinion(case_id="03", specialty="pulmonology", clinical_summary="弥散减低")
    op_rheu = SpecialistOpinion(case_id="03", specialty="rheumatology", clinical_summary="抗合成酶线索")

    decision = MDDDecision(
        case_id="03",
        ablation_mode="A",
        final_stage=2,
        stage_rationale="核心肌炎相关临床与抗体线索明确，尚待肌酶及肌电图进一步补全。",
        conclusions=[
            DiagnosticConclusion(
                diagnosis="抗合成酶综合征相关 ILD",
                priority="primary",
                support_strength="strong",
                rationale="抗 EJ 阳性伴雷诺现象及 NSIP 影像模式。",
                supporting_fact_ids=["CT1"],
                supporting_specialties=["rheumatology", "radiology"],
                cited_guidelines=[
                    GuidelineCitation(
                        chunk_id="chk-1",
                        document_name="guideline.pdf",
                        key_point="抗合成酶抗体阳性伴 ILD 支持 ASS-ILD。",
                    )
                ],
            )
        ],
        recommended_workups=[
            RecommendedWorkup(
                item="肌酶谱与肌炎特异性查体",
                priority="targeted",
                purpose="明确亚临床肌肉受累",
                expected_impact="确立 CTD-ILD 分类归属",
                feasibility_note="评估耐受后进行",
            )
        ],
        resolved_conflicts=[
            ConflictRecord(
                conflict_id="D1",
                is_core=True,
                topic="暴露与风湿线索优先级",
                involved_specialties=["pulmonology", "rheumatology"],
                summary="均支持免疫相关性大于外源性暴露",
                resolved=True,
                resolution_note="已核对抗体阳性结果",
            )
        ],
        resolved_false_gaps=[
            ResolvedFalseGap(
                original_specialty="pulmonology",
                item="自身抗体谱",
                resolved_by_specialty="rheumatology",
                evidence_summary="抗 EJ 阳性、抗 SSA/Ro52kD 阳性",
            )
        ],
        cited_guideline_ids=["chk-1"],
        narrative_report_md="# ILD-MDD 会诊纪要\n\nStage 2：抗合成酶综合征相关 ILD。",
    )
    metrics = MDDRunMetrics(
        ablation_mode="A",
        active_specialties=["radiology", "pulmonology", "rheumatology"],
        has_hrct=False,
        arbitration_rounds_used=1,
        recheck_calls_by_specialty={"pulmonology": 1},
        rag_calls_by_role={"chair": 1},
        unique_guidelines_cited=1,
        conflicts_identified=1,
        conflicts_resolved=1,
        false_gaps_resolved=1,
        elapsed_seconds_by_node={"intake": 0.1},
        total_elapsed_seconds=1.2,
    )
    trace = MDDTrace(
        run_id="abc123",
        timestamp="20261209_120000",
        case_id="03",
        ablation_mode="A",
        case_views=views,
        initial_opinions={"radiology": op_rad, "pulmonology": op_pul, "rheumatology": op_rheu},
        latest_opinions={"radiology": op_rad, "pulmonology": op_pul, "rheumatology": op_rheu},
        merged_evidence=MergedEvidenceSummary(
            resolved_false_gaps=decision.resolved_false_gaps,
            confirmed_key_findings=["抗 EJ 阳性"],
        ),
        decision=decision,
        metrics=metrics,
    )

    restored = MDDTrace.model_validate_json(trace.model_dump_json())
    assert restored.decision.conclusions[0].diagnosis == "抗合成酶综合征相关 ILD"
    assert restored.metrics.false_gaps_resolved == 1
    assert restored.metrics.falsification_rounds_used == 0
    assert restored.metrics.boundary_probes_used == 0
    assert restored.falsification_result is None
    assert restored.gating_audit is None


def test_mdd_decision_requires_medication_chunk_in_cited_guidelines() -> None:
    import pytest
    from pydantic import ValidationError
    from schemas.mdd_state import MedicationPlan, TreatmentGuidance

    tg = TreatmentGuidance(
        medications=[
            MedicationPlan(
                drug="模拟药",
                scope="reference",
                dose="5 mg",
                route="口服",
                frequency="每日一次",
                duration="一周复评",
                adjustment="不耐受时暂停",
                rationale="参考方案",
                missing_inputs=["肝功能"],
                chunk_id="chk-tx-missing",
            )
        ],
        core_strategy="明确诊断后评估治疗方向。",
        pre_treatment_safety="核查肝肾功能及血常规。",
        supportive_and_comorbidity_care="对症支持治疗。",
        monitoring_and_followup="定期复评。",
        cited_guidelines=[],
    )
    with pytest.raises(ValidationError, match="每项药物方案都须绑定已引用的用药指南"):
        MDDDecision(
            case_id="03",
            ablation_mode="A",
            final_stage=3,
            stage_rationale="明确诊断。",
            conclusions=[
                DiagnosticConclusion(
                    diagnosis="抗合成酶综合征相关 ILD",
                    priority="primary",
                    support_strength="strong",
                    rationale="抗体阳性。",
                    supporting_fact_ids=["P1"],
                    supporting_specialties=["rheumatology"],
                )
            ],
            treatment_guidance=tg,
            narrative_report_md="# 报告",
        )


def test_phenotype_alone_cannot_promote_etiology_or_enable_treatment():
    import pytest
    from pydantic import ValidationError
    from schemas.mdd_state import EstablishedPhenotype

    phenotype = EstablishedPhenotype(
        diagnosis="间质性肺疾病",
        support_strength="strong",
        rationale="已有形态学证据。",
        supporting_fact_ids=["CT1"],
        supporting_specialties=["radiology"],
    )
    payload = dict(
        case_id="03",
        ablation_mode="A+C",
        stage_rationale="尚无明确病因。",
        conclusions=[phenotype],
        recommended_workups=[
            RecommendedWorkup(
                item="复核暴露史",
                priority="essential",
                purpose="补充依据。",
                expected_impact="明确病因。",
                feasibility_note="床旁核实。",
            )
        ],
        narrative_report_md="",
    )
    assert MDDDecision(final_stage=1, **payload).conclusions == [phenotype]
    for stage in (2, 3):
        with pytest.raises(ValidationError, match=f"Stage {stage}"):
            MDDDecision(final_stage=stage, **payload)
