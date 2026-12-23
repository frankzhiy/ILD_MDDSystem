"""验证视觉处理参数的来源及缺失信息边界。"""

from tools.ct_input import DicomSeriesInfo, SeriesParameters
from tools.ct_metadata import (
    format_scan_metadata,
    format_scan_metadata_for_agent,
    record_visual_geometry,
    visual_review_scope,
)
from tools.ct_reader.cache import CTObservationRecord


def test_geometry_separates_source_and_model_spacing() -> None:
    record = CTObservationRecord(
        obs_id="CT1",
        kind="overview",
        prompt="test",
        text="test",
        ct_geometry={
            "source_affine_ras_mm": [[0, -0.8, 0, 5], [0.7, 0, 0, 6], [0, 0, 1, 7], [0, 0, 0, 1]],
            "resampled_affine_ras_mm": [[-2, 0, 0, 0], [0, -2, 0, 0], [0, 0, 2, 0], [0, 0, 0, 1]],
            "crop_start_padded_xyz": [3, 4, 0],
        },
    )
    overview = record_visual_geometry(record)
    text = format_scan_metadata(None, [overview], None)
    assert "0.7×0.8×1 mm" in text
    assert "2×2×2 mm" in text
    assert "192×192×192" in text
    assert "[3, 4, 0]" in text
    assert "[-1000, 1000]" in text

    missing = record.model_copy(update={"ct_geometry": None})
    assert "未提供处理参数" in format_scan_metadata(None, [record_visual_geometry(missing)], None)

    series = DicomSeriesInfo(
        label="轴位 · 肺窗",
        thickness="1.25",
        patient_key=("P1", ""),
        patient_name="ANON",
        study_uid="1.2.3",
        study_date="20250808",
        kernel="LUNG",
        frames=513,
        source_path="/anon",
        selection_basis="肺核优选",
        parameters=SeriesParameters(
            uid="1.2.3",
            number="301",
            manufacturer="GE",
            model="BrightSpeed",
            plane="轴位",
            frames=513,
            thickness_mm=1.25,
            pixel_spacing_mm=(0.72, 0.72),
            spacing_tag_mm=10.0,
            spacing_mm=0.625,
            spacing_source="位置",
            kernel="LUNG",
            kernel_type="肺核",
            window_center=-700.0,
            window_width=1500.0,
            acquisition="时相未标注",
        ),
        alternatives=[],
    )
    agent_text = format_scan_metadata_for_agent(series, None)
    assert "GE BrightSpeed" in agent_text
    assert "初阅与复核仅可查看同一套图像" in agent_text
    assert "未载入既往图像" in agent_text
    second = series.parameters.model_copy(update={"number": "404", "acquisition": "呼气"})
    with_expiration = series.model_copy(update={"alternatives": [second]})
    scope = visual_review_scope(with_expiration)
    assert "序列 301" in scope and "404" not in scope and "呼气" not in scope
    assert "1.2.3" not in scope and "ANON" not in scope and "/anon" not in scope
    assert "404" in format_scan_metadata_for_agent(with_expiration, None)
    assert "层厚 1.25 mm" in agent_text
    assert "重采样" not in agent_text
    assert "192×192×192" not in agent_text
    assert "未识别到明确标注的" not in agent_text

    audit_text = format_scan_metadata(series, [overview], None)
    assert "本次可用序列中未识别到明确标注的呼气、俯卧序列" in audit_text
