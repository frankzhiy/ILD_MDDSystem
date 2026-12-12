"""运行在 totalseg 独立 conda 环境中的 TotalSegmentator 分割、几何测量与质控图渲染入口。"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
import numpy as np


def _load_measure_module() -> Any:
    """直接加载同目录 measure.py（单一算法真相），避免触发宿主环境包初始化。"""
    measure_path = Path(__file__).resolve().parent / "measure.py"
    spec = importlib.util.spec_from_file_location("ct_quant_measure", measure_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"无法加载定量测量模块: {measure_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_measure = _load_measure_module()
load_canonical_volume = _measure.load_canonical_volume
measure_from_directories = _measure.measure_from_directories


def _window_mediastinum(slice_2d: np.ndarray, level: float = 40.0, width: float = 400.0) -> np.ndarray:
    low = level - width / 2.0
    high = level + width / 2.0
    clipped = np.clip(slice_2d.astype(np.float32), low, high)
    return (clipped - low) / (high - low)


def _to_radiological_display(arr_2d: np.ndarray) -> np.ndarray:
    """将 RAS (X: L->R, Y: P->A) 切片转为放射学标准轴位显示（前方朝上、患者右侧在图左）。"""
    return arr_2d.T[::-1, ::-1]


def _voxel_to_display_xy(
    ix: float,
    iy: float,
    shape_xy: tuple[int, int],
) -> tuple[float, float]:
    nx, ny = shape_xy
    return float(nx - 1 - ix), float(ny - 1 - iy)


def _foreground_crop_bounds(
    ct_slice: np.ndarray,
    pad: int = 24,
) -> tuple[int, int, int, int]:
    """根据软组织/纵隔区域计算裁剪边界以突出胸廓内部细节。"""
    disp = _to_radiological_display(ct_slice)
    fg = disp > -500.0
    if not fg.any():
        return 0, disp.shape[1] - 1, 0, disp.shape[0] - 1
    rows, cols = np.where(fg)
    r0 = max(0, int(rows.min()) - pad)
    r1 = min(disp.shape[0] - 1, int(rows.max()) + pad)
    c0 = max(0, int(cols.min()) - pad)
    c1 = min(disp.shape[1] - 1, int(cols.max()) + pad)
    return c0, c1, r0, r1


def _render_qc_images(
    ct_path: Path,
    total_dir: Path,
    heart_dir: Path,
    metrics: dict[str, Any],
    qc_dir: Path,
) -> dict[str, str]:
    qc_dir.mkdir(parents=True, exist_ok=True)
    ct_ras, spacing = load_canonical_volume(ct_path)
    dx, dy, _ = spacing
    nx, ny = ct_ras.shape[0], ct_ras.shape[1]
    aspect = dy / dx

    pa_ras, _ = load_canonical_volume(heart_dir / "pulmonary_artery.nii.gz")
    ao_ras, _ = load_canonical_volume(heart_dir / "aorta.nii.gz")
    esoph_ras, _ = load_canonical_volume(total_dir / "esophagus.nii.gz")

    # 1. Great vessels QC figure
    v = metrics["vessels"]
    vz = int(v["slice_z"])
    ct_v = _window_mediastinum(ct_ras[:, :, vz])
    disp_v = _to_radiological_display(ct_v)
    pa_disp = _to_radiological_display((pa_ras[:, :, vz] > 0).astype(np.float32))
    ao_disp = _to_radiological_display((ao_ras[:, :, vz] > 0).astype(np.float32))

    fig, ax = plt.subplots(figsize=(6.5, 6.5), dpi=160)
    ax.imshow(disp_v, cmap="gray", origin="upper", aspect=aspect)
    ax.contour(pa_disp, levels=[0.5], colors=["#00E5FF"], linewidths=1.4)
    ax.contour(ao_disp, levels=[0.5], colors=["#FF9100"], linewidths=1.4)

    pa_col, pa_row = _voxel_to_display_xy(v["mpa_center_xy"][0], v["mpa_center_xy"][1], (nx, ny))
    ao_col, ao_row = _voxel_to_display_xy(v["aao_center_xy"][0], v["aao_center_xy"][1], (nx, ny))

    ax.add_patch(
        Ellipse(
            (pa_col, pa_row),
            width=v["mpa_diameter_3d_mm"] / dx,
            height=v["mpa_diameter_3d_mm"] / dy,
            fill=False,
            edgecolor="#00E5FF",
            linewidth=2.0,
            linestyle="--",
        )
    )
    ax.add_patch(
        Ellipse(
            (ao_col, ao_row),
            width=v["aao_diameter_3d_mm"] / dx,
            height=v["aao_diameter_3d_mm"] / dy,
            fill=False,
            edgecolor="#FF9100",
            linewidth=2.0,
            linestyle="--",
        )
    )
    c0, c1, r0, r1 = _foreground_crop_bounds(ct_ras[:, :, vz])
    ax.set_xlim(c0, c1)
    ax.set_ylim(r1, r0)
    ax.axis("off")
    ax.set_title(
        f"Great Vessels QC (Axial z={vz})\n"
        f"MPA {v['mpa_diameter_3d_mm']:.1f} mm (cyan) | "
        f"AAo {v['aao_diameter_3d_mm']:.1f} mm (orange) | "
        f"PA/Ao = {v['pa_ao_ratio_3d']:.2f}",
        fontsize=10.5,
        pad=10,
    )
    vessels_png = qc_dir / "qc_vessels.png"
    fig.savefig(vessels_png, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)

    # 2. Esophagus dual-panel QC figure (upper-mid vs lower-third max slice)
    e = metrics["esophagus"]
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 5.5), dpi=160)
    panel_specs = [
        ("Upper/Mid Esophagus", e["upper_mid"], "#76FF03"),
        ("Distal Esophagus (Hiatal Zone)", e["lower_third"], "#FF5252"),
    ]
    for ax, (title_prefix, seg, color) in zip(axes, panel_specs, strict=True):
        ez = int(seg["max_slice_z"])
        ct_e = _window_mediastinum(ct_ras[:, :, ez])
        disp_e = _to_radiological_display(ct_e)
        es_disp = _to_radiological_display((esoph_ras[:, :, ez] > 0).astype(np.float32))
        ax.imshow(disp_e, cmap="gray", origin="upper", aspect=aspect)
        ax.contour(es_disp, levels=[0.5], colors=[color], linewidths=1.5)
        ecol, erow = _voxel_to_display_xy(
            seg["max_center_xy"][0], seg["max_center_xy"][1], (nx, ny)
        )
        ax.add_patch(
            Ellipse(
                (ecol, erow),
                width=seg["inscribed_max_mm"] / dx,
                height=seg["inscribed_max_mm"] / dy,
                fill=False,
                edgecolor=color,
                linewidth=2.0,
                linestyle="--",
            )
        )
        c0, c1, r0, r1 = _foreground_crop_bounds(ct_ras[:, :, ez])
        ax.set_xlim(c0, c1)
        ax.set_ylim(r1, r0)
        ax.axis("off")
        ax.set_title(
            f"{title_prefix} (Axial z={ez})\n"
            f"Max Inscribed: {seg['inscribed_max_mm']:.1f} mm | "
            f"Median: {seg['inscribed_median_mm']:.1f} mm",
            fontsize=10.0,
            pad=8,
        )
    esophagus_png = qc_dir / "qc_esophagus.png"
    fig.savefig(esophagus_png, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)

    return {
        "vessels_png": str(vessels_png),
        "esophagus_png": str(esophagus_png),
    }


def _run_totalseg(cmd: list[str], *, env: dict[str, str], label: str) -> None:
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()[-1500:]
        raise RuntimeError(
            f"TotalSegmentator 任务 {label} 失败（退出码 {proc.returncode}）: {detail}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run TotalSegmentator + geometric quantification.")
    parser.add_argument("--input", type=Path, required=True, help="Input 3D CT NIfTI path.")
    parser.add_argument("--out-json", type=Path, required=True, help="Output metrics JSON path.")
    parser.add_argument("--qc-dir", type=Path, required=True, help="Directory to save QC PNG images.")
    parser.add_argument("--device", default="mps", help="TotalSegmentator device (mps/cpu/gpu).")
    parser.add_argument("--enable-mps-fallback", default="1", help="PYTORCH_ENABLE_MPS_FALLBACK value.")
    args = parser.parse_args()

    ts_bin = str(Path(sys.executable).resolve().parent / "TotalSegmentator")
    if not Path(ts_bin).exists():
        ts_bin = str(Path(sys.executable).parent / "TotalSegmentator")
    if not Path(ts_bin).exists():
        raise FileNotFoundError(f"未在当前环境找到 TotalSegmentator 可执行文件: {ts_bin}")

    env = dict(os.environ)
    env["PYTORCH_ENABLE_MPS_FALLBACK"] = str(args.enable_mps_fallback)

    with TemporaryDirectory(prefix="totalseg-work-") as tmp:
        tmp_path = Path(tmp)
        total_dir = tmp_path / "out_total"
        heart_dir = tmp_path / "out_heart"

        _run_totalseg(
            [
                ts_bin,
                "-i",
                str(args.input),
                "-o",
                str(total_dir),
                "--device",
                args.device,
                "--roi_subset",
                "lung_upper_lobe_left",
                "lung_lower_lobe_left",
                "lung_upper_lobe_right",
                "lung_middle_lobe_right",
                "lung_lower_lobe_right",
                "esophagus",
                "trachea",
            ],
            env=env,
            label="total(chest_roi)",
        )
        _run_totalseg(
            [
                ts_bin,
                "-i",
                str(args.input),
                "-o",
                str(heart_dir),
                "--device",
                args.device,
                "-ta",
                "heartchambers_highres",
            ],
            env=env,
            label="heartchambers_highres",
        )

        metrics = measure_from_directories(args.input, total_dir, heart_dir)
        qc_images = _render_qc_images(args.input, total_dir, heart_dir, metrics, args.qc_dir)
        metrics["qc_images"] = qc_images

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
