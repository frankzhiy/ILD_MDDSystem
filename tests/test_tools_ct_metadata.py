"""验证视觉处理参数的来源及缺失信息边界。"""

from tools.ct_metadata import format_scan_metadata, record_visual_geometry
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
