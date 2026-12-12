"""mdd_orchestrator/html_renderer.py：离线交互报告、盲评切换、指南展开与 XSS 转义测试。"""

from __future__ import annotations

from intake.project import build_case_views
from mdd_orchestrator.html_renderer import render_mdd_html
from schemas.case_views import CaseInput
from schemas.mdd_decision import MDDDecision, MDDRunMetrics, MDDTrace
from schemas.mdd_state import (
    ArbitrationRoundRecord,
    ConflictRecord,
    DiagnosticConclusion,
    GlobalEvidenceGap,
    MergedEvidenceSummary,
    QueryResponse,
    RecommendedWorkup,
    ResolvedFalseGap,
    TargetedQuery,
)
from schemas.specialist_opinion import GuidelineCitation, SpecialistOpinion
from tests.factories import make_intake
from tools.ct_quant import (
    CTQuantRecord,
    EsophagusMetrics,
    EsophagusSegmentMetrics,
    LungLobeMetrics,
    LungMetrics,
    VesselMetrics,
)
from tools.ct_reader.cache import CTObservationRecord
from tools.ragflow.retrieve import DocumentMeta, RetrievalResult, RetrievedChunk


def test_render_mdd_html_contains_required_sections_and_escapes_html() -> None:
    intake = make_intake("03")
    views = build_case_views(CaseInput(case_id="03", raw_text="text"), intake)
    op_init = SpecialistOpinion(case_id="03", specialty="pulmonology", clinical_summary="初评摘要")
    op_final = SpecialistOpinion(case_id="03", specialty="pulmonology", clinical_summary="复核后摘要")

    meta = DocumentMeta(
        document_id="doc-01",
        document_name="001_ATS_ERS_2022.pdf",
        doc_role="临床诊疗证据",
        clinical_stages=("诊断与鉴别",),
        disease_domains=("过敏性肺炎",),
        special_scenarios=("常规",),
        population="成人",
        region_scope="国际",
        evidence_level="循证临床指南",
        publication_year=2022,
    )
    rag_res = RetrievalResult(
        query="HP criteria",
        chunks=[
            RetrievedChunk(
                chunk_id="chk-html-1",
                document_id="doc-01",
                document_name="001_ATS_ERS_2022.pdf",
                content="Guideline raw chunk content for HP.",
                similarity=0.91,
                meta=meta,
            )
        ],
        applied_stage="strict",
        matched_document_count=1,
    )

    decision = MDDDecision(
        case_id="03",
        ablation_mode="A",
        final_stage=2,
        stage_rationale="需核实 <script>alert(1)</script> 暴露细节。",
        conclusions=[
            DiagnosticConclusion(
                diagnosis="过敏性肺炎",
                priority="primary",
                support_strength="moderate",
                rationale="主观点说明",
                supporting_fact_ids=["P1", "CT1"],
                supporting_specialties=["pulmonology"],
                cited_guidelines=[
                    GuidelineCitation(
                        chunk_id="chk-html-1",
                        document_name="001_ATS_ERS_2022.pdf",
                        key_point="马赛克衰减支持 HP",
                    )
                ],
            ),
            DiagnosticConclusion(
                diagnosis="特发性肺纤维化",
                priority="secondary",
                support_strength="weak",
                rationale="次要观点说明",
                supporting_specialties=["pulmonology"],
            ),
        ],
        recommended_workups=[
            RecommendedWorkup(
                item="呼气相 HRCT",
                priority="targeted",
                purpose="明确气体陷闭",
                expected_impact="区分 HP 与 IPF",
            )
        ],
        resolved_false_gaps=[
            ResolvedFalseGap(
                original_specialty="pulmonology",
                item="自身抗体",
                resolved_by_specialty="rheumatology",
                evidence_summary="抗 EJ 阳性",
            )
        ],
        true_gaps=[
            GlobalEvidenceGap(
                item="环境暴露史",
                source_specialties=["pulmonology"],
                is_pending=False,
                reason_needed="明确致敏抗原",
            )
        ],
        unresolved_conflicts=[
            ConflictRecord(
                topic="主要模式判读",
                involved_specialties=["radiology", "pulmonology"],
                summary="UIP 与 fHP 存在重叠",
                resolved=False,
                resolution_note="待呼气相补充",
            )
        ],
        cited_guideline_ids=["chk-html-1"],
        narrative_report_md="# \n纪要\n\n---\n\n##### 五级标题\n\n#tag 段落\n\n**Stage 2**：主要考虑过敏性肺炎。",
    )

    trace = MDDTrace(
        run_id="r123",
        timestamp="20261209_120000",
        case_id="03",
        ablation_mode="A",
        llm_metadata={"chair": {"model": "gpt-6.2-sol", "reasoning_effort": "high"}},
        case_views=views,
        initial_opinions={"pulmonology": op_init},
        latest_opinions={"pulmonology": op_final},
        arbitration_rounds=[
            ArbitrationRoundRecord(
                round_index=1,
                consensus_points=["慢性病程"],
                dispatched_queries=[
                    TargetedQuery(
                        query_id="Q1",
                        target_specialty="pulmonology",
                        question="是否养鸽？",
                        source_specialties=["radiology"],
                    )
                ],
                responses=[
                    QueryResponse(
                        query_id="Q1",
                        target_specialty="pulmonology",
                        status="not_recorded",
                        answer="病历未记录",
                    )
                ],
            )
        ],
        conflicts=decision.unresolved_conflicts,
        merged_evidence=MergedEvidenceSummary(
            resolved_false_gaps=decision.resolved_false_gaps,
            true_gaps=decision.true_gaps,
            confirmed_key_findings=["抗 EJ 阳性"],
        ),
        raw_ct_observations=[
            CTObservationRecord(
                obs_id="CT1",
                kind="overview",
                prompt="overview",
                text="Subpleural reticulation",
                cached=False,
            )
        ],
        ct_quant=CTQuantRecord(
            obs_id="Q1",
            spacing_mm=(0.88, 0.88, 1.0),
            shape_xyz=(512, 512, 329),
            lung=LungMetrics(
                total_volume_ml=4066.0,
                right_volume_ml=2182.6,
                left_volume_ml=1883.4,
                lower_lobes_volume_ml=994.7,
                lower_lobes_ratio_pct=24.5,
                lobes=[
                    LungLobeMetrics(
                        lobe="lung_upper_lobe_right",
                        lobe_zh="右上叶",
                        volume_ml=1380.9,
                        mean_hu=-811.3,
                        emphysema_pct=0.13,
                        high_attenuation_pct=10.99,
                    )
                ],
            ),
            vessels=VesselMetrics(
                mpa_diameter_3d_mm=31.8,
                mpa_diameter_2d_mm=33.0,
                aao_diameter_3d_mm=34.7,
                aao_diameter_2d_mm=34.7,
                pa_ao_ratio_3d=0.92,
                pa_ao_ratio_2d=0.95,
                slice_z=197,
                mpa_center_xy=(223.0, 238.0),
                aao_center_xy=(240.0, 290.0),
            ),
            esophagus=EsophagusMetrics(
                upper_mid=EsophagusSegmentMetrics(
                    inscribed_median_mm=9.5,
                    inscribed_p90_mm=12.0,
                    inscribed_max_mm=15.2,
                    equiv_max_mm=18.8,
                    max_slice_z=210,
                    max_center_xy=(250.0, 210.0),
                ),
                lower_third=EsophagusSegmentMetrics(
                    inscribed_median_mm=15.2,
                    inscribed_p90_mm=20.1,
                    inscribed_max_mm=23.0,
                    equiv_max_mm=29.0,
                    max_slice_z=75,
                    max_center_xy=(252.0, 205.0),
                ),
            ),
        ),
        retrieval_traces_by_role={"pulmonology": [rag_res]},
        decision=decision,
        metrics=MDDRunMetrics(
            ablation_mode="A",
            active_specialties=["pulmonology"],
            has_hrct=True,
            arbitration_rounds_used=1,
            recheck_calls_by_specialty={"pulmonology": 1},
            rag_calls_by_role={"pulmonology": 1},
            unique_guidelines_cited=1,
            conflicts_identified=1,
            conflicts_unresolved=1,
            false_gaps_resolved=1,
            true_gaps_count=1,
            total_elapsed_seconds=3.4,
        ),
    )

    html_out = render_mdd_html(trace)
    assert "<!DOCTYPE html>" in html_out
    assert "http://" not in html_out
    assert "https://" not in html_out
    assert "<script>alert(1)</script>" not in html_out
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html_out
    assert "切换至临床盲评视图" in html_out
    assert "主要结论" in html_out
    assert "次要观点" in html_out
    assert "Guideline raw chunk content for HP." in html_out
    assert "初评意见" in html_out
    assert "复核更新后意见" in html_out
    assert "Round 1 仲裁记录" in html_out
    assert "抗 EJ 阳性" in html_out
    assert "支撑客观事实与影像编号" in html_out
    assert "Subpleural reticulation" in html_out
    assert "3D CT 全分辨率定量测量清单" in html_out
    assert "31.8 mm" in html_out
    assert "DLCO占预计值33.8%" in html_out
    assert html_out.index("一、临床会诊纪要") < html_out.index("二、结构化主次结论、检查建议与指南原文溯源")
