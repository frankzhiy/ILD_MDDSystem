"""schemas/radiology_reading.py 与 agents/radiology_agent/reading_sheet.py 契约、渲染与元信息脱敏测试。"""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from agents.radiology_agent.reading_sheet import (
    build_scan_info,
    finalize_reading_record,
    format_reading_markdown,
)
from schemas.case_views import BaseAnchors, RadiologyView
from schemas.ct_observation import VisualObservation
from schemas.radiology_reading import (
    HRCTPatternSynthesis,
    PatternCandidate,
    validate_pattern_candidates,
    HRCTReadingAssessment,
    collect_reading_fact_ids,
)
from tools.ct_input import DicomSeriesInfo, SeriesParameters
from tools.ct_metadata import format_scan_metadata_for_agent
from tools.ct_quant import (
    CTQuantRecord,
    EsophagusMetrics,
    EsophagusSegmentMetrics,
    LungLobeMetrics,
    LungMetrics,
    VesselMetrics,
)


def _assessment_payload(
    *,
    fact_ids: list[str] | None = None,
) -> dict[str, Any]:
    refs = ["CT1"] if fact_ids is None else fact_ids
    return {
        "inspiratory_quality": "good",
        "inspiratory_quality_note": "吸气尚可，肺野显示清晰。",
        "distribution": {
            "craniocaudal": "lower_predominant",
            "craniocaudal_other": None,
            "symmetry": "symmetric",
            "axial": "subpleural_predominant",
            "axial_other": None,
            "subpleural_sparing": "no",
            "supporting_fact_ids": refs,
        },
        "fibrosis": {
            "reticulation": {
                "status": "present",
                "reticulation_type": "coarse",
                "distribution": ["subpleural"],
                "supporting_fact_ids": refs,
            },
            "traction_bronchiectasis": {
                "status": "present",
                "severity": "moderate",
                "distribution": ["peripheral"],
                "supporting_fact_ids": refs,
            },
            "honeycombing": {
                "status": "present",
                "morphology": None,
                "wall": None,
                "distribution": ["basal"],
                "size": None,
                "supporting_fact_ids": refs,
            },
            "architectural_distortion": {
                "status": "not_reported",
                "manifestations": [],
                "severity": None,
                "supporting_fact_ids": [],
            },
            "lobar_volume_loss": {
                "status": "absent",
                "laterality": None,
                "supporting_fact_ids": refs,
            },
        },
        "infiltrative_active": {
            "ggo": {
                "status": "present",
                "density": "faint",
                "margin": "not_specified",
                "distribution": ["diffuse"],
                "with_fine_reticulation": "not_specified",
                "supporting_fact_ids": refs,
            },
            "consolidation": {
                "status": "absent",
                "morphology": [],
                "distribution": [],
                "air_bronchogram": None,
                "supporting_fact_ids": refs,
            },
            "nodules": {
                "status": "absent",
                "distribution": [],
                "morphology": [],
                "supporting_fact_ids": refs,
            },
        },
        "small_airway": {
            "mosaic_attenuation": {
                "status": "not_reported",
                "mosaic_type": None,
                "distribution": [],
                "supporting_fact_ids": [],
            },
            "air_trapping": {
                "status": "unassessable",
                "expiratory_confirmed": None,
                "severity": None,
                "unassessable_reason": "现有观察无法直接确认空气潴留。",
                "supporting_fact_ids": [],
            },
            "three_density_sign": {
                "status": "not_reported",
                "supporting_fact_ids": [],
            },
        },
        "cystic_emphysema": {
            "cysts": {
                "status": "absent",
                "shape": None,
                "wall": None,
                "distribution": [],
                "size": None,
                "supporting_fact_ids": refs,
            },
            "emphysema_bullae": {
                "status": "absent",
                "emphysema_types": [],
                "distribution": [],
                "supporting_fact_ids": refs,
            },
        },
        "other_findings": {
            "lymphadenopathy": {
                "status": "not_reported",
                "locations": [],
                "supporting_fact_ids": [],
            },
            "pleural_effusion": {
                "status": "absent",
                "amount": None,
                "supporting_fact_ids": refs,
            },
            "pleural_thickening": {
                "status": "absent",
                "extent": None,
                "supporting_fact_ids": refs,
            },
            "pleural_calcification": {
                "status": "absent",
                "supporting_fact_ids": refs,
            },
            "pulmonary_artery": {
                "mpa_enlarged": "unassessable",
                "mpa_measured_note": None,
                "pa_ao_ratio_enlarged": "unassessable",
                "pa_ao_measured_note": None,
                "unassessable_reason": "待定量测量或纵隔窗核实大血管径线。",
                "supporting_fact_ids": [],
            },
            "esophagus": {
                "status": "not_reported",
                "note": None,
                "supporting_fact_ids": [],
            },
        },
    }


def _sample_quant() -> CTQuantRecord:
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
            lobes=[
                LungLobeMetrics(
                    lobe="lung_upper_lobe_right",
                    lobe_zh="右上叶",
                    volume_ml=1380.9,
                    mean_hu=-811.3,
                    low_attenuation_pct=0.13,
                    high_attenuation_pct=10.99,
                    very_high_attenuation_pct=0.85,
                )
            ],
        ),
        vessels=VesselMetrics(
            mpa_diameter_3d_mm=31.8,
            mpa_diameter_2d_mm=33.0,
            aao_diameter_3d_mm=30.0,
            aao_diameter_2d_mm=30.5,
            pa_ao_ratio_3d=1.06,
            pa_ao_ratio_2d=1.08,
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


def test_assessment_validates_four_state_reasons_subfields_other() -> None:
    model = HRCTReadingAssessment.model_validate(_assessment_payload())
    assert "CT1" in collect_reading_fact_ids(model)
    assert model.infiltrative_active.ggo.margin == "not_specified"

    # status != 'present' 时多余子属性自动清空归一化
    extra_sub = _assessment_payload()
    extra_sub["fibrosis"]["lobar_volume_loss"]["laterality"] = "bilateral"
    extra_sub["fibrosis"]["reticulation"]["status"] = "absent"
    extra_sub["fibrosis"]["reticulation"]["distribution"] = ["subpleural"]
    parsed_sub = HRCTReadingAssessment.model_validate(extra_sub)
    assert parsed_sub.fibrosis.lobar_volume_loss.laterality is None
    assert parsed_sub.fibrosis.reticulation.distribution == []

    # status == 'unassessable' 必须填写 unassessable_reason；非 'unassessable' 多余原因自动清空
    bad_missing_reason = _assessment_payload()
    bad_missing_reason["small_airway"]["air_trapping"]["unassessable_reason"] = None
    with pytest.raises(ValidationError, match="unassessable_reason"):
        HRCTReadingAssessment.model_validate(bad_missing_reason)

    extra_reason = _assessment_payload()
    extra_reason["small_airway"]["mosaic_attenuation"]["unassessable_reason"] = "多余原因"
    assert (
        HRCTReadingAssessment.model_validate(extra_reason)
        .small_airway.mosaic_attenuation.unassessable_reason
        is None
    )

    # 分布四项含 unassessable 时必填原因，吸气质量为 unassessable 时必填说明
    bad_dist_reason = _assessment_payload()
    bad_dist_reason["distribution"]["symmetry"] = "unassessable"
    with pytest.raises(ValidationError, match="病变分布与定位"):
        HRCTReadingAssessment.model_validate(bad_dist_reason)

    bad_qual_note = _assessment_payload()
    bad_qual_note["inspiratory_quality"] = "unassessable"
    bad_qual_note["inspiratory_quality_note"] = ""
    with pytest.raises(ValidationError, match="inspiratory_quality_note"):
        HRCTReadingAssessment.model_validate(bad_qual_note)

    # craniocaudal == 'other' 须带说明；不为 'other' 时多余说明自动清空
    bad_other = _assessment_payload()
    bad_other["distribution"]["craniocaudal"] = "other"
    with pytest.raises(ValidationError, match="craniocaudal_other"):
        HRCTReadingAssessment.model_validate(bad_other)

    other_extra = _assessment_payload()
    other_extra["distribution"]["axial_other"] = "不应填写"
    assert HRCTReadingAssessment.model_validate(other_extra).distribution.axial_other is None

    assert "pattern_synthesis" not in HRCTReadingAssessment.model_fields
    with pytest.raises(ValidationError, match="pattern_synthesis"):
        HRCTReadingAssessment.model_validate({**_assessment_payload(), "pattern_synthesis": {}})


def _candidate(**values):
    data = dict(pattern="混合型", components=["NSIP型", "OP型"], supporting_fact_ids=["CT1"],
                rationale="不同肺区存在独立表现。", reconsider_if="复核后不支持独立分布。")
    return PatternCandidate.model_validate({**data, **values})


@pytest.mark.parametrize("bad", [
    dict(pattern="无法归类", components=[]), dict(pattern="UIP型"), dict(components=["UIP型"]),
    dict(components=["NSIP型", "NSIP型"]), dict(components=["NSIP型", "无法归类"]),
    dict(components=["混合型", "OP型"]), dict(supporting_fact_ids=["Q1"]),
    dict(supporting_fact_ids=["CT1", "CT1"]), dict(rationale=" "), dict(reconsider_if=""),
    dict(support_strength="strong"),
])
def test_pattern_candidate_is_an_explicit_complete_visual_interpretation(bad):
    with pytest.raises(ValidationError):
        _candidate(**bad)


def test_ranked_patterns_are_distinct_and_traceable():
    c = _candidate()
    assert c.label == "混合型（NSIP型 + OP型）"
    assert HRCTPatternSynthesis.from_candidate(None).primary_pattern is None
    assert HRCTPatternSynthesis.from_candidate(c).primary_mixed_components == c.components
    validate_pattern_candidates([c], {"CT1"})
    validate_pattern_candidates([])
    with pytest.raises(ValueError, match="重复"):
        validate_pattern_candidates([c, _candidate(components=["OP型", "NSIP型"])])
    with pytest.raises(ValueError, match="三个"):
        validate_pattern_candidates([_candidate(pattern=a, components=[]) for a in ("UIP型", "OP型", "NSIP型", "BIP型")])
    with pytest.raises(ValueError, match="CT3"):
        validate_pattern_candidates([_candidate(opposing_fact_ids=["CT3"])], {"CT1"})


@pytest.fixture
def dicom_series() -> DicomSeriesInfo:
    insp_params = SeriesParameters(
        uid="1.2.3",
        number="2",
        manufacturer="SIEMENS",
        model="SOMATOM Force",
        plane="轴位",
        frames=320,
        thickness_mm=1.0,
        pixel_spacing_mm=(0.7, 0.7),
        spacing_tag_mm=1.0,
        spacing_mm=1.0,
        spacing_source="位置",
        kernel="BL57",
        kernel_type="肺核",
        window_center=-600.0,
        window_width=1500.0,
        acquisition="时相未标注",
        detector_rows="128排（准直 128×0.625 mm）",
    )
    series = DicomSeriesInfo(
        label="轴位 · 肺窗",
        thickness="1.0",
        patient_key=("P03", ""),
        patient_name="ANON",
        study_uid="1.2.3",
        study_date="20250929",
        kernel="BL57",
        frames=320,
        source_path="/anon",
        selection_basis="层厚更薄",
        parameters=insp_params,
        alternatives=[],
    )
    return series


def test_build_scan_info_finalize_quant_and_render_sheet(dicom_series) -> None:
    series = dicom_series
    view = RadiologyView(base_anchors=BaseAnchors(age="65岁", sex="男"))
    scan_info = build_scan_info("case_03", view, series)
    assert scan_info.expiratory_phase == "not_annotated"
    assert scan_info.prone_scan == "not_annotated"
    assert scan_info.device == "SIEMENS SOMATOM Force"
    assert scan_info.detector_rows == "128排（准直 128×0.625 mm）"

    agent_meta = format_scan_metadata_for_agent(series, _sample_quant())
    assert "SIEMENS SOMATOM Force" in agent_meta
    assert "视觉预处理" not in agent_meta
    assert "192×192×192" not in agent_meta
    assert "未识别到明确标注的" not in agent_meta

    assessment = HRCTReadingAssessment.model_validate(_assessment_payload())
    record = finalize_reading_record(
        assessment,
        case_id="case_03",
        view=view,
        series=series,
        quant_record=_sample_quant(),
        final_candidate=_candidate(),
    )
    pa = record.other_findings.pulmonary_artery
    assert pa.mpa_enlarged == "unassessable"
    assert pa.pa_ao_ratio_enlarged == "unassessable"
    assert pa.unassessable_reason is not None
    assert "31.8 mm" in (pa.mpa_measured_note or "")
    assert "1.06" in (pa.pa_ao_measured_note or "")
    assert "Q1" in pa.supporting_fact_ids

    md = format_reading_markdown(record)
    assert "间质性肺疾病高分辨率 CT 影像结构化报告" in md
    assert "128排（准直 128×0.625 mm）" in md
    assert "[ ] 明确无  [ ] 未见报告  [ ] 有  [ ] 受限无法评估" in md or "[x] 受限无法评估" in md
    assert md.count("未明确标注，无法确认是否提供") == 4
    assert "（受限原因：现有观察无法直接确认空气潴留。）" in md
    assert "诊断信心" not in md
    assert "[依据:" not in md
    # 主项为 present 且子项为 None 时自动勾选 [x] 未细化
    assert "[x] 未细化" in md
    assert "混合型（NSIP型 + OP型）" in md
    assert "UIP型" not in md and "主要鉴别诊断" not in md and "次要考虑模式" not in md
    assert "CT1" in collect_reading_fact_ids(record)


@pytest.mark.parametrize(("label", "ref", "expected"), [
    ("吸气、仰卧", "CT1", "not_specified"),
    ("呼气、俯卧", "CT2", "not_specified"),
    ("呼气、俯卧", "CT1", "yes"),
    ("疑似呼气（物理判定）", "CT1", "not_specified"),
])
def test_phase_confirmation_requires_a_matching_observation(dicom_series, label, ref, expected):
    params = dicom_series.parameters.model_copy(update={"acquisition": label})
    series = dicom_series.model_copy(update={"parameters": params})
    view = RadiologyView(base_anchors=BaseAnchors(age="65岁", sex="男"))
    data = _assessment_payload()
    data["small_airway"]["air_trapping"].update(
        status="present", expiratory_confirmed="yes", supporting_fact_ids=[ref],
    )
    record = finalize_reading_record(
        HRCTReadingAssessment.model_validate(data), case_id="case_03", view=view, series=series,
        quant_record=None, final_candidate=None, ct_trace=[VisualObservation(obs_id="CT1", kind="overview",
            prompt="overview", text="Air trapping.", series_ref=params.reference)],
    )
    assert record.small_airway.air_trapping.expiratory_confirmed == expected
    if label == "吸气、仰卧":
        md = format_reading_markdown(record)
        assert "**呼气相**：本次未提供" in md and "**俯卧位扫描**：本次未提供" in md
        assert "主导模式**　未定" in md
    elif label == "呼气、俯卧":
        assert record.inspiratory_quality == "unassessable"
        assert record.inspiratory_quality_note == "本次未提供吸气相序列。"


def test_unknown_attributes_include_only_unspecified_details_of_present_findings():
    data = _assessment_payload()
    data["cystic_emphysema"]["cysts"].update(
        status="present", wall="not_specified", shape="round", size="not_specified",
    )
    reading = HRCTReadingAssessment.model_validate(data)
    assert reading.unreported_attributes["cysts"] == ["wall", "size"]
    assert "emphysema_bullae" not in reading.unreported_attributes
    assert "pattern_synthesis" not in reading.unreported_attributes
