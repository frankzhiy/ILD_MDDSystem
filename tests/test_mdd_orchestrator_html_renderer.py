"""用合成会诊核查离线交互、指南展开、定量影像与 HTML 转义。"""

from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic_ai.messages import ModelResponse, ToolCallPart
from pydantic_ai.models.function import FunctionModel

from mdd_orchestrator.html_renderer import render_mdd_html
from mdd_orchestrator.meta_report import _admission, _pattern_history
from mdd_orchestrator.reporter import read_published_trace, save_mdd_outputs
from schemas.mdd_decision import MDDTrace
from schemas.mdd_state import MergedEvidenceSummary
from tests.admission_fixtures import assessment
from tests.meta_fixtures import models
from tests.test_mdd_orchestrator_workflow import _StubCTSession
from tests.test_meta_minutes import _radiology_opinion
from tests.test_metacognition import run
from tools.ct_quant import (
    CTQuantRecord,
    EsophagusMetrics,
    EsophagusSegmentMetrics,
    LungLobeMetrics,
    LungMetrics,
    VesselMetrics,
)
from tools.ct_quant.schema import CTQuantQCImages


def _quant(images: CTQuantQCImages | None = None) -> CTQuantRecord:
    return CTQuantRecord(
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
        qc_images=images or CTQuantQCImages(),
    )


def test_render_mdd_html_contains_required_sections_and_escapes_html() -> None:
    conflict = dict(
        conflict_id="D1", is_core=True, topic="主要模式判读", involved_specialties=["radiology", "pulmonology"],
        summary="多种疾病的影像表现可能重叠。", resolved=False, current_impact="暂不能确定病因。",
    )

    def hook(result, data, messages, info):
        if "dispatched_queries" in result:
            result["conflicts"] = [conflict]
            if data["next_round"] == 1:
                result["dispatched_queries"] = [
                    dict(query_id="nodule", target_specialty="radiology", intent="verify_conflict",
                         question="请复核是否存在小叶中心结节。", source_specialties=["pulmonology"]),
                    dict(query_id="Q2", target_specialty="pulmonology", question="有无养鸽史？"),
                ]
        elif "established_phenotype" in result:
            result.update(
                updated_conflicts=[conflict], confirmed_key_findings=["抗 EJ 阳性"],
                resolved_false_gaps=[dict(original_specialty="pulmonology", item="自身抗体",
                                          resolved_by_specialty="rheumatology", evidence_summary="抗 EJ 阳性")],
                true_gaps=[dict(item="环境暴露史", source_specialties=["pulmonology"], reason_needed="明确致敏抗原")],
            )
        elif "final_stage" in result:
            result.update(
                final_stage=2, stage_rationale="需核实 <script>alert(1)</script> 暴露细节。",
                conclusions=[
                    dict(diagnosis="过敏性肺炎", priority="primary", rationale="主观点说明",
                         supporting_fact_ids=["S1", "CT11"], supporting_specialties=["pulmonology", "radiology"],
                         cited_guidelines=[dict(chunk_id="chk-wf-01", key_point="合成指南原文")]),
                    dict(diagnosis="特发性肺纤维化", priority="secondary", rationale="次要观点说明",
                         supporting_fact_ids=["CT11"], supporting_specialties=["radiology"]),
                ],
                comparisons=[dict(left="过敏性肺炎", right="特发性肺纤维化", preferred="过敏性肺炎",
                                  common_ids=["CT11"], left_ids=["S1"], rationale="临床事实用于鉴别",
                                  reconsider_if="核实环境暴露史后再评估")],
                recommended_workups=[dict(item="呼气相 HRCT", priority="targeted", purpose="明确气体陷闭",
                                          expected_impact="区分病因", feasibility_note="患者呼吸困难较轻，可配合呼气相扫描。")],
            )
        return result

    base = models(hook, has_hrct=True)

    def chair(messages, info):
        if "final_stage" in info.output_tools[0].parameters_json_schema["properties"] and len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart("search_guidelines", dict(
                query="核实诊断标准", disease_domains=["通用ILD"],
            ))])
        return base["chair"].function(messages, info)

    def radiology(messages, info):
        answer = base["radiology"].function(messages, info)
        part = answer.parts[0]
        if part.tool_name == "final_result" and "responses" in part.args:
            part.args["responses"][0]["query_id"] = "nodule"
        return answer

    def pulmonology(messages, info):
        answer = base["pulmonology"].function(messages, info)
        if "updated_opinion" in info.output_tools[0].parameters_json_schema["properties"]:
            answer.parts[0].args["responses"][0].update(query_id="Q2", status="not_recorded",
                                                       answer="病历未记录。", supporting_fact_ids=[])
        return answer

    trace = run("usual", ct=_StubCTSession(), ct_quant_record=_quant(),
                overrides={"chair": FunctionModel(chair), "pulmonology": FunctionModel(pulmonology),
                           "radiology": FunctionModel(radiology)})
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
    assert "ATS/ERS ILD diagnosis guideline excerpt." in html_out
    assert "初评意见" in html_out
    assert "复核更新后意见" in html_out
    assert "第 1 轮仲裁记录" in html_out
    assert "抗 EJ 阳性" in html_out
    assert "支撑客观事实与影像编号" in html_out
    assert "Subpleural and basal reticulation" in html_out
    assert "3D CT 全分辨率定量测量清单" in html_out
    assert "23.2 mm" in html_out
    assert "<h2>三维定量影像分析</h2>" in html_out
    assert "肺叶 CT 密度分布直方图" in html_out
    assert "极高衰减区" in html_out
    assert html_out.index("<h2>三维定量影像分析</h2>") < html_out.index('class="section audit-only"')
    assert "胸闷气短伴发烧1周" in html_out
    assert "患者呼吸困难较轻，可配合呼气相扫描。" in html_out
    assert "常规咨询" in html_out
    assert "冲突复核" in html_out
    assert "影像科完整 HRCT 结构化阅片记录（医生审阅回填表单）" in html_out
    assert "初评完整阅片记录" not in html_out and "末次复核阅片记录" not in html_out
    assert html_out.count("会诊定稿后的阅片记录") == 1
    assert "影像初评候选与团队取舍" in html_out and "团队终判" in html_out
    assert "临床事实用于鉴别" in html_out and "核实环境暴露史后再评估" in html_out
    assert all(text not in html_out for text in ("强支持", "中等支持", "弱支持", "支持强度"))
    assert html_out.index("间质性肺疾病多学科会诊纪要") < html_out.index("二、结构化主次结论、检查建议与指南原文溯源")


def test_imaging_history_preserves_original_order_and_each_team_selection():
    opinion = _radiology_opinion()
    first = MergedEvidenceSummary(
        pattern_choice="P1", pattern_order=["P1", "P2"], pattern_fact_ids=["CT1"],
        pattern_reason="暂按初评保留。", pattern_comparisons=opinion.pattern_comparisons,
    )
    updated = MergedEvidenceSummary(
        pattern_choice="P2", pattern_order=["P2", "P1"], pattern_fact_ids=["CT2", "CT11"],
        pattern_reason="复核实变分布 <检查>。",
        pattern_comparisons=[dict(left="P2", right="P1", preferred="P2", left_ids=["CT11"],
                                  rationale="复核后更支持并存。", reconsider_if="实变被排除。")],
    )
    trace = SimpleNamespace(
        ablation_mode="full", metrics=SimpleNamespace(has_hrct=True), initial_opinions={"radiology": opinion},
        metacognition=SimpleNamespace(states=[SimpleNamespace(version=1, synthesis=first),
                                             SimpleNamespace(version=2, synthesis=updated)]),
        merged_evidence=updated, decision=updated,
    )
    text = _pattern_history(trace)
    assert text.index("初评 P1") < text.index("初评 P2") < text.index("第 1 版 · 维持") < text.index("第 2 版 · 变更")
    assert "P1 → P2" in text and "P2 → P1" in text and "CT11" in text
    assert "&lt;检查&gt;" in text and "<检查>" not in text
    assert opinion.pattern_map["P2"].label in text.partition("团队终判")[2]
    assert "UIP型" not in text.partition("团队终判")[2]


def test_research_page_distinguishes_admission_conditions_and_unavailable_evidence():
    record = assessment("合成病因<甲>", "R2", pending=["L1"], gaps=["暴露时长"])
    text = _admission(SimpleNamespace(decision=SimpleNamespace(admission=record)))
    assert "第三阶段诊断准入依据" in text and "合成病因&lt;甲&gt;" in text
    assert "要求存在，实际存在" in text and "R2" in text
    assert "待回报</strong>　L1" in text and "缺失</strong>　暴露时长" in text
    assert "不影响主诊断" in text


def _trace_with_qc_images(tmp_path: Path) -> MDDTrace:
    png_bytes = b"\x89PNG\r\n\x1a\nfake"
    vessels_png = tmp_path / "qc_vessels.png"
    esoph_png = tmp_path / "qc_esophagus.png"
    lobes_png = tmp_path / "qc_lobes.png"
    for p in (vessels_png, esoph_png, lobes_png):
        p.write_bytes(png_bytes)

    images = CTQuantQCImages(
        vessels_png=str(vessels_png), esophagus_png=str(esoph_png), lobes_png=str(lobes_png),
    )
    trace = run("full", ct=_StubCTSession(), ct_quant_record=_quant(images))
    trace.tool_metadata["ragflow"].update(dataset_id="ds-test")
    trace.tool_metadata["ct_reader"].update(note="<script>x</script>")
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
    assert "末次复核阅片记录" not in html_out and "复核后完整结构化阅片记录" not in html_out
    assert html_out.count("会诊定稿后的阅片记录") == 1
    assert "影像初评候选与团队取舍" in html_out and "第 1 版 · " in html_out
    assert "&lt;script&gt;x&lt;/script&gt;" in html_out
    assert "<script>x</script>" not in html_out


def test_render_mdd_html_groups_workups_by_category() -> None:
    def hook(result, data, messages, info):
        if "final_stage" in result:
            result["recommended_workups"] = [
                dict(
                    item="抗Scl-70抗体",
                    priority="essential",
                    category="diagnostic",
                    purpose="排查重叠",
                    expected_impact="决定归属",
                    feasibility_note="抽血可行",
                ),
                dict(
                    item="静息动脉血气",
                    priority="essential",
                    category="safety_baseline",
                    purpose="评估低氧",
                    expected_impact="安全底座",
                    feasibility_note="床旁可行",
                ),
                dict(
                    item="完整肺功能",
                    priority="optional",
                    category="auxiliary_followup",
                    purpose="定量严重度",
                    expected_impact="建立基线",
                    feasibility_note="稳定后补查",
                ),
            ]
        return result

    trace = run("usual", hook)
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
    trace = _trace_with_qc_images(tmp_path)
    folder = save_mdd_outputs(trace, tmp_path / "run")
    moved = folder.rename(tmp_path / folder.name)
    for png in tmp_path.glob("qc_*.png"):
        png.unlink()
    saved = read_published_trace(moved, trace.case_id, trace.ablation_mode)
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
            read_published_trace(moved, trace.case_id, trace.ablation_mode)


def test_embedded_images_require_their_published_checksums(tmp_path):
    trace = _trace_with_qc_images(tmp_path)
    folder = save_mdd_outputs(trace, tmp_path)
    audit = folder / f"{folder.name}_trace.json"
    audit.write_text(trace.model_dump_json(exclude={"qc_uri_sha256"}))
    with pytest.raises(ValueError, match="质控图"):
        read_published_trace(folder, trace.case_id, trace.ablation_mode)
