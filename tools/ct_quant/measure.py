"""3D CT 分割掩膜纯数学几何与 HU 密度定量测量算法（可独立于模型运行单测）。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
from scipy.ndimage import distance_transform_edt, label

LOBE_SPECS: tuple[tuple[str, str], ...] = (
    ("lung_upper_lobe_right", "右上叶"),
    ("lung_middle_lobe_right", "右中叶"),
    ("lung_lower_lobe_right", "右下叶"),
    ("lung_upper_lobe_left", "左上叶"),
    ("lung_lower_lobe_left", "左下叶"),
)

# 25 个边界 → 24 个 50-HU 等宽区间，覆盖 [-1050, 150] HU
HU_HIST_EDGES: tuple[int, ...] = tuple(range(-1050, 200, 50))


def load_canonical_volume(path: Path) -> tuple[np.ndarray, tuple[float, float, float]]:
    """读取 NIfTI 体积并规范化至 RAS 坐标方向。"""
    img = nib.as_closest_canonical(nib.load(str(path)))
    zooms = tuple(float(z) for z in img.header.get_zooms()[:3])
    return np.asarray(img.dataobj), zooms


def measure_lung_lobes(
    ct_ras: np.ndarray,
    lobe_masks_ras: dict[str, np.ndarray],
    spacing_mm: tuple[float, float, float],
) -> tuple[dict[str, Any], tuple[int, int]]:
    """计算五个肺叶的容积、全肺占比以及 HU 衰减区间分布与直方图统计。"""
    dx, dy, dz = spacing_mm
    voxel_ml = (dx * dy * dz) / 1000.0
    lobes: list[dict[str, Any]] = []
    vols_by_name: dict[str, float] = {}
    z_min = ct_ras.shape[2]
    z_max = -1

    for lobe_key, lobe_zh in LOBE_SPECS:
        if lobe_key not in lobe_masks_ras:
            raise ValueError(f"缺少肺叶分割掩膜: {lobe_key}")
        mask = lobe_masks_ras[lobe_key] > 0
        count = int(mask.sum())
        if count == 0:
            raise ValueError(f"肺叶分割掩膜为空，无法定量计算: {lobe_key}")
        zs = np.where(mask.any(axis=(0, 1)))[0]
        z_min = min(z_min, int(zs.min()))
        z_max = max(z_max, int(zs.max()))

        vol_ml = round(count * voxel_ml, 1)
        vols_by_name[lobe_key] = vol_ml
        hu = ct_ras[mask]
        hu_clipped = np.clip(
            hu.astype(np.float32),
            float(HU_HIST_EDGES[0]),
            float(HU_HIST_EDGES[-1]) - 1e-3,
        )
        hist_counts, _ = np.histogram(hu_clipped, bins=HU_HIST_EDGES)
        hist_pct = [round(float(c / count * 100.0), 2) for c in hist_counts]
        lobes.append(
            {
                "lobe": lobe_key,
                "lobe_zh": lobe_zh,
                "volume_ml": vol_ml,
                "mean_hu": round(float(hu.mean()), 1),
                "low_attenuation_pct": round(float((hu < -950.0).mean() * 100.0), 2),
                "high_attenuation_pct": round(
                    float(((hu >= -700.0) & (hu <= -200.0)).mean() * 100.0), 2
                ),
                "very_high_attenuation_pct": round(float((hu > -200.0).mean() * 100.0), 2),
                "hu_hist_pct": hist_pct,
            }
        )

    total_vol = round(sum(vols_by_name.values()), 1)
    right_vol = round(
        vols_by_name["lung_upper_lobe_right"]
        + vols_by_name["lung_middle_lobe_right"]
        + vols_by_name["lung_lower_lobe_right"],
        1,
    )
    left_vol = round(
        vols_by_name["lung_upper_lobe_left"] + vols_by_name["lung_lower_lobe_left"],
        1,
    )
    lower_vol = round(
        vols_by_name["lung_lower_lobe_right"] + vols_by_name["lung_lower_lobe_left"],
        1,
    )
    lower_ratio = round((lower_vol / total_vol * 100.0) if total_vol > 0 else 0.0, 1)
    return (
        {
            "total_volume_ml": total_vol,
            "right_volume_ml": right_vol,
            "left_volume_ml": left_vol,
            "lower_lobes_volume_ml": lower_vol,
            "lower_lobes_ratio_pct": lower_ratio,
            "hu_hist_edges_hu": list(HU_HIST_EDGES),
            "lobes": lobes,
        },
        (z_min, z_max),
    )


def _max_inscribed_2d(mask_2d: np.ndarray, dx: float, dy: float) -> tuple[float, tuple[float, float]]:
    dist_2d = distance_transform_edt(mask_2d, sampling=(dx, dy))
    ix, iy = np.unravel_index(int(np.argmax(dist_2d)), dist_2d.shape)
    return float(2.0 * dist_2d[ix, iy]), (float(ix), float(iy))


def measure_great_vessels(
    pa_mask_ras: np.ndarray,
    ao_mask_ras: np.ndarray,
    spacing_mm: tuple[float, float, float],
) -> dict[str, Any]:
    """在 RAS 规范化掩膜上测量主肺动脉（MPA）与升主动脉（AAo）内切径及 PA/Ao 比值。"""
    dx, dy, dz = spacing_mm
    pa_mask = pa_mask_ras > 0
    ao_mask = ao_mask_ras > 0
    if not pa_mask.any():
        raise ValueError("主肺动脉分割掩膜为空，无法计算 PA/Ao 径线")
    if not ao_mask.any():
        raise ValueError("主动脉分割掩膜为空，无法计算 PA/Ao 径线")

    pa_edt_3d = distance_transform_edt(pa_mask, sampling=(dx, dy, dz))
    ao_edt_3d = distance_transform_edt(ao_mask, sampling=(dx, dy, dz))

    pa_zs = set(np.where(pa_mask.any(axis=(0, 1)))[0].tolist())
    ao_zs = set(np.where(ao_mask.any(axis=(0, 1)))[0].tolist())
    common_zs = sorted(pa_zs & ao_zs)
    if not common_zs:
        raise ValueError("主肺动脉与主动脉在轴位上无重叠层面，无法在同一层面计算 PA/Ao")

    candidates: list[dict[str, Any]] = []
    for z in common_zs:
        pa_lbl, pa_n = label(pa_mask[:, :, z])
        if pa_n == 0:
            continue
        pa_sizes = np.bincount(pa_lbl.ravel())[1:]
        pa_main = pa_lbl == (int(np.argmax(pa_sizes)) + 1)

        ao_lbl, ao_n = label(ao_mask[:, :, z])
        if ao_n == 0:
            continue
        ao_comps: list[tuple[np.ndarray, float]] = []
        for cid in range(1, ao_n + 1):
            comp = ao_lbl == cid
            if int(comp.sum()) < 20:
                continue
            ys = np.where(comp)[1]
            ao_comps.append((comp, float(ys.mean())))
        if not ao_comps:
            continue

        # 升主动脉位于主动脉前方（RAS y 质心最大）
        aao_comp, _ = max(ao_comps, key=lambda item: item[1])

        pa_2d, _ = _max_inscribed_2d(pa_main, dx, dy)
        pa_slice_3d = np.where(pa_main, pa_edt_3d[:, :, z], 0.0)
        pax, pay = np.unravel_index(int(np.argmax(pa_slice_3d)), pa_slice_3d.shape)
        pa_3d = float(2.0 * pa_slice_3d[pax, pay])

        aao_2d, _ = _max_inscribed_2d(aao_comp, dx, dy)
        aao_slice_3d = np.where(aao_comp, ao_edt_3d[:, :, z], 0.0)
        aox, aoy = np.unravel_index(int(np.argmax(aao_slice_3d)), aao_slice_3d.shape)
        aao_3d = float(2.0 * aao_slice_3d[aox, aoy])

        if pa_3d <= 0.0 or aao_3d <= 0.0:
            continue

        candidates.append(
            {
                "z": int(z),
                "pa_cc": int(pa_n),
                "ao_cc": len(ao_comps),
                "pa_3d": pa_3d,
                "pa_2d": pa_2d,
                "aao_3d": aao_3d,
                "aao_2d": aao_2d,
                "mpa_center_xy": (float(pax), float(pay)),
                "aao_center_xy": (float(aox), float(aoy)),
            }
        )

    if not candidates:
        raise ValueError("未能找到同时包含主肺动脉与升主动脉有效截面的轴位层面")

    preferred = [c for c in candidates if c["ao_cc"] >= 2 and c["pa_cc"] == 1]
    pool = preferred or [c for c in candidates if c["pa_cc"] == 1] or candidates
    best = max(pool, key=lambda item: item["pa_3d"])

    return {
        "mpa_diameter_3d_mm": round(best["pa_3d"], 1),
        "mpa_diameter_2d_mm": round(best["pa_2d"], 1),
        "aao_diameter_3d_mm": round(best["aao_3d"], 1),
        "aao_diameter_2d_mm": round(best["aao_2d"], 1),
        "pa_ao_ratio_3d": round(best["pa_3d"] / best["aao_3d"], 2),
        "pa_ao_ratio_2d": round(best["pa_2d"] / best["aao_2d"], 2),
        "slice_z": best["z"],
        "mpa_center_xy": best["mpa_center_xy"],
        "aao_center_xy": best["aao_center_xy"],
    }


def _summarize_esophagus_segment(rows: list[tuple[int, float, float, tuple[float, float]]]) -> dict[str, Any]:
    inscr_vals = [r[1] for r in rows]
    max_row = max(rows, key=lambda r: r[1])
    equiv_max = max(r[2] for r in rows)
    return {
        "inscribed_median_mm": round(float(np.median(inscr_vals)), 1),
        "inscribed_p90_mm": round(float(np.percentile(inscr_vals, 90)), 1),
        "inscribed_max_mm": round(float(max_row[1]), 1),
        "equiv_max_mm": round(float(equiv_max), 1),
        "max_slice_z": int(max_row[0]),
        "max_center_xy": max_row[3],
    }


def measure_thoracic_esophagus(
    esoph_mask_ras: np.ndarray,
    spacing_mm: tuple[float, float, float],
    lung_z_bounds: tuple[int, int],
) -> dict[str, Any]:
    """区分胸段食管上中 2/3 与近膈肌下 1/3 口径统计。"""
    dx, dy, _ = spacing_mm
    esoph_mask = esoph_mask_ras > 0
    if not esoph_mask.any():
        raise ValueError("食管分割掩膜为空，无法计算胸段食管口径")

    z_low, z_high = lung_z_bounds
    esoph_zs = [int(z) for z in np.where(esoph_mask.any(axis=(0, 1)))[0] if z_low <= z <= z_high]
    if len(esoph_zs) < 3:
        raise ValueError("胸段范围内食管切片过少，无法分段统计口径")

    z_min, z_max = min(esoph_zs), max(esoph_zs)
    span = max(z_max - z_min, 1)
    upper_mid_rows: list[tuple[int, float, float, tuple[float, float]]] = []
    lower_third_rows: list[tuple[int, float, float, tuple[float, float]]] = []

    for z in esoph_zs:
        sl = esoph_mask[:, :, z]
        area_mm2 = float(sl.sum()) * dx * dy
        if area_mm2 <= 0.0:
            continue
        lbl, n_comp = label(sl)
        if n_comp > 1:
            sizes = np.bincount(lbl.ravel())[1:]
            sl_main = lbl == (int(np.argmax(sizes)) + 1)
        else:
            sl_main = sl
        d_inscr, center_xy = _max_inscribed_2d(sl_main, dx, dy)
        d_equiv = float(2.0 * np.sqrt(area_mm2 / np.pi))
        row = (z, d_inscr, d_equiv, center_xy)
        frac = (z - z_min) / span
        if frac >= 0.33:
            upper_mid_rows.append(row)
        else:
            lower_third_rows.append(row)

    if not upper_mid_rows or not lower_third_rows:
        raise ValueError("胸段食管上中段或近膈肌下段切片缺失，无法完成分段统计")

    return {
        "upper_mid": _summarize_esophagus_segment(upper_mid_rows),
        "lower_third": _summarize_esophagus_segment(lower_third_rows),
    }


def measure_from_directories(
    ct_path: Path,
    total_dir: Path,
    heart_dir: Path,
) -> dict[str, Any]:
    """从 TotalSegmentator 输出目录读取掩膜并计算全部定量指标。"""
    ct_ras, spacing_mm = load_canonical_volume(ct_path)
    lobe_masks: dict[str, np.ndarray] = {}
    for lobe_key, _ in LOBE_SPECS:
        mask_path = total_dir / f"{lobe_key}.nii.gz"
        if not mask_path.is_file():
            raise FileNotFoundError(f"未找到肺叶分割输出文件: {mask_path}")
        lobe_masks[lobe_key], _ = load_canonical_volume(mask_path)

    esoph_path = total_dir / "esophagus.nii.gz"
    pa_path = heart_dir / "pulmonary_artery.nii.gz"
    ao_path = heart_dir / "aorta.nii.gz"
    for req in (esoph_path, pa_path, ao_path):
        if not req.is_file():
            raise FileNotFoundError(f"未找到分割输出文件: {req}")

    esoph_ras, _ = load_canonical_volume(esoph_path)
    pa_ras, _ = load_canonical_volume(pa_path)
    ao_ras, _ = load_canonical_volume(ao_path)

    lung_metrics, lung_z_bounds = measure_lung_lobes(ct_ras, lobe_masks, spacing_mm)
    vessel_metrics = measure_great_vessels(pa_ras, ao_ras, spacing_mm)
    esoph_metrics = measure_thoracic_esophagus(esoph_ras, spacing_mm, lung_z_bounds)

    return {
        "spacing_mm": [round(float(x), 4) for x in spacing_mm],
        "shape_xyz": [int(x) for x in ct_ras.shape[:3]],
        "lung": lung_metrics,
        "vessels": vessel_metrics,
        "esophagus": esoph_metrics,
    }
