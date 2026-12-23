"""mdd_orchestrator/html_renderer.py：离线交互报告、盲评切换、指南展开与 XSS 转义测试。"""

from __future__ import annotations

from pathlib import Path

from agents.radiology_agent.reading_sheet import finalize_reading_record
from intake.project import build_case_views
from mdd_orchestrator.html_renderer import render_mdd_html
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
from schemas.radiology_reading import HRCTReadingAssessment
from schemas.specialist_opinion import GuidelineCitation, SpecialistOpinion
from tests.factories import make_case_input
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
    views = build_case_views(make_case_input("03"))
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
                supporting_fact_ids=["S1", "CT1"],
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
                supporting_fact_ids=["CT1"],
                supporting_specialties=["pulmonology"],
            ),
        ],
        recommended_workups=[
            RecommendedWorkup(
                item="呼气相 HRCT",
                priority="targeted",
                purpose="明确气体陷闭",
                expected_impact="区分 HP 与 IPF",
                feasibility_note="患者呼吸困难较轻，可配合呼气相扫描。",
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
                conflict_id="D1",
                is_core=True,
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

    quant = CTQuantRecord(
        obs_id="Q1",
        spacing_mm=(0.88, 0.88, 1.0),
        shape_xyz=(512, 512, 329),
        lung=LungMetrics(
            total_volume_ml=4066.0,
            right_volume_ml=2182.6,
            left_volume_ml=1883.4,
            lower_lobes_volume_ml=994.7,
            lower_lobes_ratio_pct=24.5,
            hu_hist_edges_hu=list(range(-1050, 200, 50)),
            lobes=[
                LungLobeMetrics(
                    lobe="lung_upper_lobe_right",
                    lobe_zh="右上叶",
                    volume_ml=1380.9,
                    mean_hu=-811.3,
                    low_attenuation_pct=0.13,
                    high_attenuation_pct=10.99,
                    very_high_attenuation_pct=1.1,
                    hu_hist_pct=[0.0] * 4 + [20.0, 40.0, 25.0, 10.0, 5.0] + [0.0] * 15,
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
    )
    reading_init = finalize_reading_record(
        HRCTReadingAssessment.model_validate(
            {
                "inspiratory_quality": "good",
                "distribution": {
                    "craniocaudal": "lower_predominant",
                    "symmetry": "symmetric",
                    "axial": "subpleural_predominant",
                    "subpleural_sparing": "no",
                    "supporting_fact_ids": ["CT1"],
                },
                "fibrosis": {
                    "reticulation": {
                        "status": "present",
                        "reticulation_type": "coarse",
                        "distribution": ["subpleural"],
                        "supporting_fact_ids": ["CT1"],
                    },
                    "traction_bronchiectasis": {"status": "absent"},
                    "honeycombing": {"status": "absent"},
                    "architectural_distortion": {"status": "not_reported"},
                    "lobar_volume_loss": {"status": "absent"},
                },
                "infiltrative_active": {
                    "ggo": {"status": "absent"},
                    "consolidation": {"status": "absent"},
                    "nodules": {"status": "absent"},
                },
                "small_airway": {
                    "mosaic_attenuation": {"status": "not_reported"},
                    "air_trapping": {
                        "status": "unassessable",
                        "unassessable_reason": "未提供呼气相序列，无法直接确认空气潴留。",
                    },
                    "three_density_sign": {"status": "not_reported"},
                },
                "cystic_emphysema": {
                    "cysts": {"status": "absent"},
                    "emphysema_bullae": {"status": "absent"},
                },
                "other_findings": {
                    "lymphadenopathy": {"status": "not_reported"},
                    "pleural_effusion": {"status": "absent"},
                    "pleural_thickening": {"status": "absent"},
                    "pleural_calcification": {"status": "absent"},
                    "pulmonary_artery": {
                        "mpa_enlarged": "unassessable",
                        "pa_ao_ratio_enlarged": "unassessable",
                        "unassessable_reason": "未提供纵隔窗大血管径线测量。",
                    },
                    "esophagus": {"status": "not_reported"},
                },
                "pattern_synthesis": {
                    "primary_pattern": "可能UIP型",
                    "primary_differentials": ["特发性肺纤维化"],
                    "supporting_fact_ids": ["CT1"],
                },
            }
        ),
        case_id="03",
        view=views.radiology_view,
        series=None,
        quant_record=quant,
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
        radiology_reading_initial=reading_init,
        radiology_reading_latest=reading_init,
        arbitration_rounds=[
            ArbitrationRoundRecord(
                round_index=1,
                consensus_points=["慢性病程"],
                dispatched_queries=[
                    TargetedQuery(
                        query_id="Q1",
                        target_specialty="pulmonology",
                        intent="consult",
                        question="是否养鸽？",
                        source_specialties=["radiology"],
                    ),
                    TargetedQuery(
                        query_id="Q2",
                        target_specialty="radiology",
                        intent="verify_conflict",
                        question="请复核是否存在小叶中心结节。",
                        source_specialties=["pulmonology"],
                    ),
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
        ct_quant=quant,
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
    assert "<strong>核心临床判断：</strong>过敏性肺炎" in html_out
    assert '<div class="audit-only">\n      <p style="margin: 10px 0 8px 0;"><strong>决策深度依据：</strong>' in html_out
    assert "<strong>深度裁决参考指南：</strong>" in html_out
    assert html_out.index("<strong>决策深度依据：</strong>") < html_out.index("<strong>深度裁决参考指南：</strong>")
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
    assert "<h2>三维定量影像分析</h2>" in html_out
    assert "肺叶 CT 密度分布直方图" in html_out
    assert "极高衰减区" in html_out
    assert html_out.index("<h2>三维定量影像分析</h2>") < html_out.index('class="section audit-only"')
    assert "胸闷气短伴发烧1周" in html_out
    assert "患者呼吸困难较轻，可配合呼气相扫描。" in html_out
    assert "常规咨询" in html_out
    assert "冲突复核" in html_out
    assert "影像科完整 HRCT 结构化阅片记录（医生审阅回填表单）" in html_out
    assert "初评完整阅片记录（Pass 1）" in html_out
    assert html_out.index("间质性肺疾病多学科会诊纪要") < html_out.index("二、结构化主次结论、检查建议与指南原文溯源")


def _trace_with_qc_images(tmp_path: Path) -> MDDTrace:
    png_bytes = b"\x89PNG\r\n\x1a\nfake"
    vessels_png = tmp_path / "qc_vessels.png"
    esoph_png = tmp_path / "qc_esophagus.png"
    lobes_png = tmp_path / "qc_lobes.png"
    for p in (vessels_png, esoph_png, lobes_png):
        p.write_bytes(png_bytes)

    from tools.ct_quant.schema import CTQuantQCImages

    views = build_case_views(make_case_input("03"))
    opinion = SpecialistOpinion(case_id="03", specialty="pulmonology", clinical_summary="初评摘要")
    decision = MDDDecision(
        case_id="03",
        ablation_mode="A",
        final_stage=1,
        stage_rationale="补查基础材料。",
        recommended_workups=[
            RecommendedWorkup(
                item="呼气相 HRCT",
                priority="essential",
                purpose="明确气体陷闭",
                expected_impact="区分 HP 与 IPF",
                feasibility_note="患者耐受可配合。",
            )
        ],
        narrative_report_md="纪要",
    )
    quant = CTQuantRecord(
        obs_id="Q1",
        spacing_mm=(0.88, 0.88, 1.0),
        shape_xyz=(512, 512, 329),
        lung=LungMetrics(
            total_volume_ml=4066.0,
            right_volume_ml=2182.6,
            left_volume_ml=1883.4,
            lower_lobes_volume_ml=994.7,
            lower_lobes_ratio_pct=24.5,
            hu_hist_edges_hu=list(range(-1050, 200, 50)),
            lobes=[
                LungLobeMetrics(
                    lobe="lung_upper_lobe_right",
                    lobe_zh="右上叶",
                    volume_ml=1380.9,
                    mean_hu=-811.3,
                    low_attenuation_pct=0.13,
                    high_attenuation_pct=10.99,
                    very_high_attenuation_pct=1.1,
                    hu_hist_pct=[0.0] * 4 + [20.0, 40.0, 25.0, 10.0, 5.0] + [0.0] * 15,
                )
            ],
        ),
        vessels=VesselMetrics(
            mpa_diameter_3d_mm=23.2,
            mpa_diameter_2d_mm=28.1,
            aao_diameter_3d_mm=34.7,
            aao_diameter_2d_mm=34.7,
            pa_ao_ratio_3d=0.67,
            pa_ao_ratio_2d=0.81,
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
        qc_images=CTQuantQCImages(
            vessels_png=str(vessels_png),
            esophagus_png=str(esoph_png),
            lobes_png=str(lobes_png),
        ),
    )
    trace = MDDTrace(
        run_id="qcembed123",
        timestamp="20261221_010000",
        case_id="03",
        ablation_mode="A",
        tool_metadata={
            "ragflow": {"dataset_id": "ds-test", "page_size": 5},
            "ct_reader": {"anatomy_region": "chest", "note": "<script>x</script>"},
        },
        case_views=views,
        initial_opinions={"pulmonology": opinion},
        latest_opinions={"pulmonology": opinion},
        merged_evidence=MergedEvidenceSummary(
            resolved_false_gaps=decision.resolved_false_gaps,
            pending_gaps=decision.pending_gaps,
            true_gaps=decision.true_gaps,
        ),
        ct_quant=quant,
        decision=decision,
        metrics=MDDRunMetrics(
            ablation_mode="A",
            active_specialties=["pulmonology"],
            has_hrct=True,
            arbitration_rounds_used=0,
        ),
    )
    return trace


def test_render_mdd_html_embeds_qc_images_base64_without_path_leak(tmp_path: Path) -> None:
    trace = _trace_with_qc_images(tmp_path)
    html_out = render_mdd_html(trace)
    assert html_out.count("data:image/png;base64,") == 3
    assert str(tmp_path) not in html_out
    assert "血管径线测量提示" in html_out
    assert "<svg " in html_out
    assert "外部工具运行配置" in html_out
    assert "ds-test" in html_out
    assert "&lt;script&gt;x&lt;/script&gt;" in html_out
    assert "<script>x</script>" not in html_out


def test_render_mdd_html_renders_mechanism_b_and_c_audit_only() -> None:
    from schemas.mdd_state import (
        DiagnosticAxisState,
        ContrastivePivotRecord,
        ObservedEvidenceItem,
        FalsificationResult,
        GatingAuditResult,
        PartitionedGapItem,
    )

    views = build_case_views(make_case_input("03"))
    opinion = SpecialistOpinion(case_id="03", specialty="pulmonology", clinical_summary="摘要")
    decision = MDDDecision(
        case_id="03",
        ablation_mode="A+B+C",
        final_stage=2,
        stage_rationale="待核实核心鉴别",
        conclusions=[
            DiagnosticConclusion(
                diagnosis="抗合成酶综合征相关ILD",
                priority="primary",
                support_strength="moderate",
                rationale="依据临床抗体线索",
                supporting_fact_ids=["P1"],
                supporting_specialties=["pulmonology"],
            )
        ],
        recommended_workups=[
            RecommendedWorkup(
                item="抗Scl-70抗体",
                priority="essential",
                purpose="明确病因",
                expected_impact="区分主诊断",
                feasibility_note="抽血可行",
            )
        ],
        narrative_report_md="# Stage 2",
    )
    trace = MDDTrace(
        run_id="abc01", pair_id="paired-audit",
        timestamp="20261222_110000",
        case_id="03",
        ablation_mode="A+B+C",
        case_views=views,
        initial_opinions={"pulmonology": opinion},
        latest_opinions={"pulmonology": opinion},
        merged_evidence=MergedEvidenceSummary(),
        falsification_result=FalsificationResult(
            triggered=True,
            baseline_state=DiagnosticAxisState(imaging_pattern="UIP型", primary_etiology="ASS"),
            pivots=[ContrastivePivotRecord(
                evidence=ObservedEvidenceItem(evidence_id="P1", statement="关键依据",
                    supporting_fact_ids=["P1"], sources=["pulmonology"]),
                removed_ids=["P1"], flipped_axes=["primary_etiology"], perturbed_state=DiagnosticAxisState(),
                concerns=["依据尚待核实"],
            )],
            dispatched_queries=[], responses=[],
            probes_used=2,
        ),
        gating_audit=GatingAuditResult(
            baseline_state=DiagnosticAxisState(imaging_pattern="NSIP型", primary_etiology="ASS"),
            partitioned_gaps=[
                PartitionedGapItem(
                    gap_id="G1",
                    item="抗Scl-70抗体",
                    bucket="diagnostic",
                    source_items=["抗Scl-70抗体"],
                    rationale="鉴别主病因", delay_consequence="复核可等候<报告>",
                    finding="抗Scl-70抗体", result="阳性", feasibility="可行",
                )
            ],
            minimal_flipping_set=["抗Scl-70抗体"],
            locked_stage=2,
            locking_rationale="决定性缺口尚待核实",
            probes_used=2,
        ),
        decision=decision,
        metrics=MDDRunMetrics(
            ablation_mode="A+B+C",
            active_specialties=["pulmonology"],
            has_hrct=False,
            arbitration_rounds_used=1,
            falsification_rounds_used=1,
            boundary_probes_used=4,
        ),
    )
    html_out = render_mdd_html(trace)
    assert "机制 B 证据移除与复核" in html_out
    assert "机制 C 诊断与安全解耦门控审计" in html_out
    assert "依据尚待核实" in html_out
    assert "决定性缺口尚待核实" in html_out
    # 确认均位于 audit-only 区块内，盲评模式隐藏
    audit_idx = html_out.index("六、科研评测指标与全链路审计留痕")
    assert html_out.index("机制 B 证据移除与复核") > audit_idx
    assert html_out.index("机制 C 诊断与安全解耦门控审计") > audit_idx
    assert html_out.index("非紧急　复核可等候&lt;报告&gt;") > audit_idx
    assert "复核可等候<报告>" not in html_out
    assert html_out.index("配对编号 paired-audit") > audit_idx
    assert html_out.index("独立评估　ASS") > audit_idx
    trace.falsification_result = FalsificationResult(
        triggered=False, skip_reason="未选择观察<script>", baseline_state=None,
        pre_review_opinions={"pulmonology": opinion.model_copy(update={"clinical_summary": "提议<复核>"})},
        pivots=[], dispatched_queries=[], responses=[], probes_used=0,
    )
    report = render_mdd_html(trace)
    assert "未选择观察&lt;script&gt;" in report and "提议&lt;复核&gt;" in report
    assert "未选择观察<script>" not in report
    assert report.index("常规讨论结束时的专科意见") > report.index("六、科研评测指标与全链路审计留痕")


def test_render_mdd_html_renders_real_case_id() -> None:
    views = build_case_views(make_case_input("10128866"))
    opinion = SpecialistOpinion(case_id="10128866", specialty="pulmonology", clinical_summary="摘要")
    decision = MDDDecision(
        case_id="10128866",
        ablation_mode="A",
        final_stage=1,
        stage_rationale="材料不足",
        recommended_workups=[
            RecommendedWorkup(
                item="基线病史",
                priority="essential",
                purpose="明确方向",
                expected_impact="决定初判",
                feasibility_note="床旁问诊可行",
            )
        ],
        narrative_report_md="# 纪要\n\n**病例编号**：10128866\n\n正文。",
    )
    trace = MDDTrace(
        run_id="r1",
        timestamp="20261222_152058",
        case_id="10128866",
        ablation_mode="A",
        case_views=views,
        initial_opinions={"pulmonology": opinion},
        latest_opinions={"pulmonology": opinion},
        merged_evidence=MergedEvidenceSummary(),
        decision=decision,
        metrics=MDDRunMetrics(
            ablation_mode="A",
            active_specialties=["pulmonology"],
            has_hrct=False,
            arbitration_rounds_used=0,
        ),
    )

    shown_html = render_mdd_html(trace)
    assert "<title>ILD-MDD 会诊产物报告 · 10128866</title>" in shown_html
    assert "<span><strong>病例编号：</strong>10128866</span>" in shown_html
    assert "<strong>病例编号</strong>：10128866" in shown_html
    assert "研究标识：" not in shown_html


def test_render_mdd_html_groups_workups_by_category() -> None:
    views = build_case_views(make_case_input("03"))
    opinion = SpecialistOpinion(case_id="03", specialty="pulmonology", clinical_summary="摘要")
    decision = MDDDecision(
        case_id="03",
        ablation_mode="A+C",
        final_stage=2,
        stage_rationale="待补诊断鉴别项",
        conclusions=[
            DiagnosticConclusion(
                diagnosis="抗合成酶综合征相关ILD",
                priority="primary",
                support_strength="strong",
                rationale="抗体阳性",
                supporting_fact_ids=["S1"],
                supporting_specialties=["pulmonology"],
            )
        ],
        recommended_workups=[
            RecommendedWorkup(
                item="抗Scl-70抗体",
                priority="essential",
                category="diagnostic",
                purpose="排查重叠",
                expected_impact="决定归属",
                feasibility_note="抽血可行",
            ),
            RecommendedWorkup(
                item="静息动脉血气",
                priority="essential",
                category="safety_baseline",
                purpose="评估低氧",
                expected_impact="安全底座",
                feasibility_note="床旁可行",
            ),
            RecommendedWorkup(
                item="完整肺功能",
                priority="optional",
                category="auxiliary_followup",
                purpose="定量严重度",
                expected_impact="建立基线",
                feasibility_note="稳定后补查",
            ),
        ],
        narrative_report_md="# 纪要\n\n正文。",
    )
    trace = MDDTrace(
        run_id="r2",
        timestamp="20261222_160000",
        case_id="03",
        ablation_mode="A+C",
        case_views=views,
        initial_opinions={"pulmonology": opinion},
        latest_opinions={"pulmonology": opinion},
        merged_evidence=MergedEvidenceSummary(),
        decision=decision,
        metrics=MDDRunMetrics(
            ablation_mode="A+C",
            active_specialties=["pulmonology"],
            has_hrct=False,
            arbitration_rounds_used=0,
        ),
    )

    shown_html = render_mdd_html(trace)
    idx_diag = shown_html.index('<h4 style="margin: 14px 0 8px 0;">诊断鉴别与分流</h4>')
    idx_safe = shown_html.index('<h4 style="margin: 14px 0 8px 0;">安全基线与合并症评估</h4>')
    idx_aux = shown_html.index('<h4 style="margin: 14px 0 8px 0;">辅助评估与暂缓项</h4>')
    assert idx_diag < idx_safe < idx_aux
    assert "pill-indigo" in shown_html
    assert "pill-amber" in shown_html


def test_markdown_to_html_handles_multiline_ol_and_safe_details_guidelines() -> None:
    from mdd_orchestrator.html_renderer import _markdown_to_html

    md = (
        "1. **结论一**\n"
        "   说明文字一\n"
        "   - 子项 A\n"
        "2. **结论二**\n"
        "   说明文字二\n\n"
        "<details>\n"
        "<summary><strong>《测试指南》</strong>（引用 2 条要点）</summary>\n\n"
        "- 要点一 <script>alert(1)</script>\n"
        "- 要点二\n\n"
        "</details>"
    )
    out = _markdown_to_html(md)
    # 单个 <ol> 包裹两条 <li>，不重置为多个 <ol>
    assert out.count("<ol>") == 1
    assert out.count("</ol>") == 1
    assert "说明文字一" in out and "<ul><li>子项 A</li></ul>" in out
    assert '<details class="cite-item"><summary><strong>《测试指南》</strong>（引用 2 条要点）</summary>' in out
    assert "<script>" not in out
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in out


def test_published_qc_images_survive_a_move_but_not_tampering(tmp_path):
    import pytest
    from mdd_orchestrator.reporter import save_mdd_outputs, read_published_trace

    trace = _trace_with_qc_images(tmp_path)
    folder = save_mdd_outputs(trace, tmp_path / "run")
    moved = folder.rename(tmp_path / folder.name)
    for png in tmp_path.glob("qc_*.png"):
        png.unlink()
    saved = read_published_trace(moved, trace.case_id, "A")
    assert len(saved.qc_uri_sha256) == 3
    assert not trace.qc_uri_sha256
    assert str(tmp_path) not in saved.model_dump_json()
    html = moved / f"{moved.name}.html"
    original = html.read_text()
    for corrupted in (
        original.replace("data:image/png;base64,", "data:image/png;base64,A", 1),
        original.replace("大血管测量图", "被更改的标题"),
        original.replace("qc-card", "extra", 1),
    ):
        html.write_text(corrupted)
        with pytest.raises(ValueError):
            read_published_trace(moved, trace.case_id, "A")


def test_legacy_qc_requires_the_matching_task_and_measurements(tmp_path):
    import pytest
    from mdd_orchestrator.reporter import save_mdd_outputs, read_published_trace

    trace = _trace_with_qc_images(tmp_path)
    trace.pair_id = trace.decision.pair_id = "a" * 32
    folder = save_mdd_outputs(trace, tmp_path)
    audit = folder / f"{folder.name}_trace.json"
    audit.write_text(trace.model_dump_json(exclude={"qc_uri_sha256"}))
    path = tmp_path / ".imaging" / ("b" * 32) / "quant" / "cache"
    path.mkdir(parents=True)
    (path / "quant.json").write_text(trace.ct_quant.model_dump_json())
    for png in tmp_path.glob("qc_*.png"):
        png.rename(path / png.name)
    with pytest.raises(ValueError, match="同一任务"):
        read_published_trace(folder, trace.case_id, "A")
    actual = path.parents[1].rename(tmp_path / ".imaging" / trace.pair_id) / "quant" / "cache"
    assert read_published_trace(folder, trace.case_id, "A").run_id == trace.run_id
    (actual / "quant.json").write_text("{}")
    with pytest.raises(ValueError, match="同一任务"):
        read_published_trace(folder, trace.case_id, "A")
