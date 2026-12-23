"""tools/ct_quant：合成体模几何与 HU 测量、双核选片、缓存与子进程异常透传测试。"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from types import SimpleNamespace

import nibabel as nib
import numpy as np
import pytest

from configs.ct_quant_config import CTQuantConfig
from tools.ct_quant import (
    CTQuantRecord,
    build_quant_cache_key,
    format_quant_for_prompt,
    format_quant_markdown,
    run_ct_quant,
    select_quant_series,
    vessel_discrepancy_warning,
)
from tools.ct_quant.schema import VesselMetrics
from tools.ct_quant.measure import (
    measure_great_vessels,
    measure_lung_lobes,
    measure_thoracic_esophagus,
)
from tools.ct_reader.dicom import CTSeriesInfo, CTSeriesStack


def _make_stack(
    *,
    label: str = "轴位 · 软组织窗",
    thickness: str = "1",
    kernel: str = "B",
    frames: int = 329,
) -> CTSeriesStack:
    return CTSeriesStack(
        info=CTSeriesInfo(
            label=label,
            thickness=thickness,
            patient_key=("001", ""),
            patient_name="TEST PATIENT",
            study_uid="1.2.3",
            study_date="2025-09-29",
            kernel=kernel,
            frames=frames,
            source_path="/fake/dicom",
        ),
        paths=[Path("/fake/dicom/001.dcm")],
    )


def test_select_quant_series_prefers_soft_kernel_and_reuses_single_series() -> None:
    sharp = _make_stack(label="轴位 · 肺窗", thickness="1", kernel="LUNG", frames=329)
    soft = _make_stack(label="轴位 · 软组织窗", thickness="1", kernel="B", frames=329)
    coronal = _make_stack(label="冠状位重建 · 肺窗", thickness="2", kernel="LUNG", frames=50)

    selected = select_quant_series([coronal, sharp, soft])
    assert selected is soft

    # 仅有肺核薄层轴位时仍自动选用
    assert select_quant_series([coronal, sharp]) is sharp


def test_measure_synthetic_phantom_volumes_hu_vessels_and_esophagus() -> None:
    spacing = (1.0, 1.0, 1.0)
    shape = (80, 80, 90)
    ct = np.full(shape, -820.0, dtype=np.float32)

    # 1) 构造 5 个不重叠肺叶块
    lobe_masks: dict[str, np.ndarray] = {}
    boxes = {
        "lung_upper_lobe_right": (slice(10, 30), slice(20, 40), slice(55, 80)),
        "lung_middle_lobe_right": (slice(10, 30), slice(40, 60), slice(35, 55)),
        "lung_lower_lobe_right": (slice(10, 30), slice(20, 40), slice(10, 30)),
        "lung_upper_lobe_left": (slice(50, 70), slice(20, 40), slice(55, 80)),
        "lung_lower_lobe_left": (slice(50, 70), slice(20, 40), slice(10, 30)),
    }
    for name, (xs, ys, zs) in boxes.items():
        m = np.zeros(shape, dtype=bool)
        m[xs, ys, zs] = True
        lobe_masks[name] = m

    # 给右下叶注入 50% 高衰减区间 [-500 HU] 与 25% 极高衰减区 [50 HU]，左上叶注入 25% 低衰减区 [-980 HU]
    ct[10:20, 20:40, 10:30] = -500.0
    ct[20:25, 20:40, 10:30] = 50.0
    ct[50:55, 20:40, 55:80] = -980.0

    lung_res, z_bounds = measure_lung_lobes(ct, lobe_masks, spacing)
    assert z_bounds == (10, 79)
    # 上叶各 20*20*25=10.0 mL；中叶 20*20*20=8.0 mL；下叶各 20*20*20=8.0 mL -> 总计 44.0 mL
    assert lung_res["total_volume_ml"] == pytest.approx(44.0, abs=0.1)
    assert lung_res["lower_lobes_volume_ml"] == pytest.approx(16.0, abs=0.1)
    assert lung_res["lower_lobes_ratio_pct"] == pytest.approx(36.4, abs=0.2)
    assert len(lung_res["hu_hist_edges_hu"]) == 25

    by_lobe = {item["lobe"]: item for item in lung_res["lobes"]}
    assert by_lobe["lung_lower_lobe_right"]["high_attenuation_pct"] == pytest.approx(50.0, abs=0.1)
    assert by_lobe["lung_lower_lobe_right"]["very_high_attenuation_pct"] == pytest.approx(25.0, abs=0.1)
    assert by_lobe["lung_upper_lobe_left"]["low_attenuation_pct"] == pytest.approx(25.0, abs=0.1)
    assert len(by_lobe["lung_lower_lobe_right"]["hu_hist_pct"]) == 24
    assert sum(by_lobe["lung_lower_lobe_right"]["hu_hist_pct"]) == pytest.approx(100.0, abs=0.5)

    # 2) 构造大血管圆柱：升主动脉（前方 y=55, r=14 => 直径28mm），降主动脉（后方 y=20, r=10），主肺动脉（y=48, r=12 => 直径24mm）
    xx, yy, zz = np.ogrid[:80, :80, :90]
    ao_mask = np.zeros(shape, dtype=bool)
    aao_cyl = ((xx - 30) ** 2 + (yy - 55) ** 2 <= 14.0 ** 2) & (zz >= 20) & (zz <= 70)
    dao_cyl = ((xx - 30) ** 2 + (yy - 20) ** 2 <= 10.0 ** 2) & (zz >= 20) & (zz <= 70)
    ao_mask = aao_cyl | dao_cyl

    pa_mask = ((xx - 55) ** 2 + (yy - 48) ** 2 <= 12.0 ** 2) & (zz >= 30) & (zz <= 60)
    vessels = measure_great_vessels(pa_mask, ao_mask, spacing)
    assert vessels["mpa_diameter_3d_mm"] == pytest.approx(24.0, abs=1.5)
    assert vessels["aao_diameter_3d_mm"] == pytest.approx(28.0, abs=1.5)
    assert vessels["pa_ao_ratio_3d"] == pytest.approx(24.0 / 28.0, abs=0.06)

    # 3) 构造胸段食管：上中段半径 4mm（直径 ~8mm），下 1/3 局部扩张至半径 9mm（直径 ~18mm）
    esoph_mask = np.zeros(shape, dtype=bool)
    esoph_upper = ((xx - 40) ** 2 + (yy - 30) ** 2 <= 4.0 ** 2) & (zz >= 33) & (zz <= 75)
    esoph_lower = ((xx - 40) ** 2 + (yy - 30) ** 2 <= 9.0 ** 2) & (zz >= 12) & (zz < 33)
    esoph_mask = esoph_upper | esoph_lower
    esoph = measure_thoracic_esophagus(esoph_mask, spacing, z_bounds)
    assert esoph["upper_mid"]["inscribed_max_mm"] == pytest.approx(8.0, abs=1.5)
    assert esoph["lower_third"]["inscribed_max_mm"] == pytest.approx(18.0, abs=1.5)


def test_measure_empty_mask_raises_without_fallback() -> None:
    empty = np.zeros((20, 20, 20), dtype=bool)
    non_empty = np.ones((20, 20, 20), dtype=bool)
    with pytest.raises(ValueError, match="主肺动脉"):
        measure_great_vessels(empty, non_empty, (1.0, 1.0, 1.0))
    with pytest.raises(ValueError, match="食管"):
        measure_thoracic_esophagus(empty, (1.0, 1.0, 1.0), (0, 19))


def test_run_ct_quant_cache_hit_and_subprocess_failure_propagation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    nifti_path = tmp_path / "scan.nii.gz"
    nib.save(nib.Nifti1Image(np.zeros((16, 16, 16), dtype=np.float32), np.eye(4)), str(nifti_path))

    fake_python = tmp_path / "fake_totalseg_py"
    fake_python.write_text("#!/bin/sh\n", encoding="utf-8")
    cfg = CTQuantConfig(
        totalseg_python=fake_python,
        device="cpu",
        cache_dir=tmp_path / "quant_cache",
    )

    sample_payload = {
        "spacing_mm": [0.88, 0.88, 1.0],
        "shape_xyz": [512, 512, 329],
        "lung": {
            "total_volume_ml": 4066.0,
            "right_volume_ml": 2182.6,
            "left_volume_ml": 1883.4,
            "lower_lobes_volume_ml": 994.7,
            "lower_lobes_ratio_pct": 24.5,
            "hu_hist_edges_hu": list(range(-1050, 200, 50)),
            "lobes": [
                {
                    "lobe": "lung_upper_lobe_right",
                    "lobe_zh": "右上叶",
                    "volume_ml": 1380.9,
                    "mean_hu": -811.3,
                    "low_attenuation_pct": 0.13,
                    "high_attenuation_pct": 10.99,
                    "very_high_attenuation_pct": 1.25,
                    "hu_hist_pct": [0.0] * 4 + [20.0, 40.0, 25.0, 10.0, 5.0] + [0.0] * 15,
                }
            ],
        },
        "vessels": {
            "mpa_diameter_3d_mm": 31.8,
            "mpa_diameter_2d_mm": 33.0,
            "aao_diameter_3d_mm": 34.7,
            "aao_diameter_2d_mm": 34.7,
            "pa_ao_ratio_3d": 0.92,
            "pa_ao_ratio_2d": 0.95,
            "slice_z": 197,
            "mpa_center_xy": [223.0, 238.0],
            "aao_center_xy": [240.0, 290.0],
        },
        "esophagus": {
            "upper_mid": {
                "inscribed_median_mm": 9.5,
                "inscribed_p90_mm": 12.0,
                "inscribed_max_mm": 15.2,
                "equiv_max_mm": 18.8,
                "max_slice_z": 210,
                "max_center_xy": [250.0, 210.0],
            },
            "lower_third": {
                "inscribed_median_mm": 15.2,
                "inscribed_p90_mm": 20.1,
                "inscribed_max_mm": 23.0,
                "equiv_max_mm": 29.0,
                "max_slice_z": 75,
                "max_center_xy": [252.0, 205.0],
            },
        },
    }

    calls = 0

    def fake_subprocess_run(cmd: list[str], **kwargs: object) -> SimpleNamespace:
        nonlocal calls
        calls += 1
        out_json = Path(cmd[cmd.index("--out-json") + 1])
        qc_dir = Path(cmd[cmd.index("--qc-dir") + 1])
        qc_dir.mkdir(parents=True, exist_ok=True)
        (qc_dir / "qc_vessels.png").write_bytes(b"PNG_VESSELS")
        (qc_dir / "qc_esophagus.png").write_bytes(b"PNG_ESOPH")
        (qc_dir / "qc_lobes.png").write_bytes(b"PNG_LOBES")
        out_json.write_text(json.dumps(sample_payload), encoding="utf-8")
        return SimpleNamespace(returncode=0, stdout="ok", stderr="")

    monkeypatch.setattr("tools.ct_quant.runner.subprocess.run", fake_subprocess_run)

    rec1 = run_ct_quant(nifti_path, config=cfg, use_cache=True)
    assert isinstance(rec1, CTQuantRecord)
    assert calls == 1
    assert rec1.obs_id == "Q1"
    assert rec1.cached is False
    assert str(tmp_path) not in rec1.model_dump_json()
    entries = list(cfg.cache_dir.rglob("*.json"))
    assert len(entries) == 1 and str(tmp_path) not in entries[0].read_text()
    assert rec1.qc_images.vessels_png is not None and Path(rec1.qc_images.vessels_png).is_file()
    assert rec1.qc_images.lobes_png is not None and Path(rec1.qc_images.lobes_png).is_file()
    prompt_txt = format_quant_for_prompt(rec1)
    assert "31.8 mm" in prompt_txt
    assert "极高衰减区(>-200HU) 1.25%" in prompt_txt
    assert "hu_hist_pct" not in prompt_txt
    thick = rec1.model_copy(update={"spacing_mm": (0.8, 0.8, 5.0)})
    thick_md = format_quant_markdown(thick)
    assert "0.80×0.80×5.00 mm" in thick_md and "薄层" not in thick_md
    md_txt = format_quant_markdown(rec1, qc_image_relpaths={"vessels": "qc_vessels.png", "lobes": "qc_lobes.png"})
    assert "PA/Ao" in md_txt
    assert "qc_lobes.png" in md_txt

    # 二次调用命中缓存，不再执行子进程
    rec2 = run_ct_quant(nifti_path, config=cfg, use_cache=True)
    assert calls == 1
    assert rec2.cached is True
    assert rec2.vessels.mpa_diameter_3d_mm == 31.8

    # 子进程非零退出码必须透传异常
    def fail_subprocess_run(cmd: list[str], **kwargs: object) -> SimpleNamespace:
        del cmd, kwargs
        return SimpleNamespace(returncode=1, stdout="", stderr="MPS out of memory")

    monkeypatch.setattr("tools.ct_quant.runner.subprocess.run", fail_subprocess_run)
    with pytest.raises(RuntimeError, match="MPS out of memory"):
        run_ct_quant(nifti_path, config=cfg, use_cache=False)

    assert build_quant_cache_key("fp", cfg) == build_quant_cache_key("fp", cfg)


def test_vessel_discrepancy_warning_thresholds() -> None:
    close = VesselMetrics(
        mpa_diameter_3d_mm=28.0,
        mpa_diameter_2d_mm=29.5,
        aao_diameter_3d_mm=34.0,
        aao_diameter_2d_mm=34.5,
        pa_ao_ratio_3d=0.82,
        pa_ao_ratio_2d=0.86,
        slice_z=180,
        mpa_center_xy=(220.0, 240.0),
        aao_center_xy=(240.0, 280.0),
    )
    assert vessel_discrepancy_warning(close) is None

    diff_mpa = close.model_copy(update={"mpa_diameter_3d_mm": 23.2, "mpa_diameter_2d_mm": 28.1})
    msg = vessel_discrepancy_warning(diff_mpa)
    assert msg is not None and "4.9 mm" in msg

    diff_ratio = close.model_copy(update={"pa_ao_ratio_3d": 0.65, "pa_ao_ratio_2d": 0.78})
    msg_r = vessel_discrepancy_warning(diff_ratio)
    assert msg_r is not None and "0.13" in msg_r
