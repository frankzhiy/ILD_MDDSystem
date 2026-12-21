"""3D CT 定量分割测量执行入口：序列优选、跨环境子进程调度与指纹磁盘缓存。"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import time
from typing import Any

from configs.ct_quant_config import CTQuantConfig, load_ct_quant_config
from tools.ct_input import research_series, select_quant_series, single_study_series
from tools.ct_reader.dicom import (
    CTSeriesInfo,
    CTSeriesStack,
    compute_image_fingerprint,
    convert_series_to_nifti,
)
from tools.ct_quant.schema import CTQuantQCImages, CTQuantRecord

_WORKER_PATH = Path(__file__).resolve().parent / "worker.py"
_QUANT_SCHEMA_VERSION = "v2"


def _is_nifti_path(path: Path) -> bool:
    return path.name.endswith((".nii", ".nii.gz"))


def build_quant_cache_key(fingerprint: str, config: CTQuantConfig) -> str:
    """根据影像指纹与关键定量配置生成确定性缓存键。"""
    payload = {
        "schema_version": _QUANT_SCHEMA_VERSION,
        "fingerprint": fingerprint,
        "device": config.device,
    }
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _read_cached_quant(
    cache_dir: Path,
    key: str,
    *,
    series_info: CTSeriesInfo,
) -> CTQuantRecord | None:
    entry_dir = cache_dir / key
    json_path = entry_dir / "quant.json"
    vessels_png = entry_dir / "qc_vessels.png"
    esophagus_png = entry_dir / "qc_esophagus.png"
    lobes_png = entry_dir / "qc_lobes.png"
    if not (
        json_path.is_file()
        and vessels_png.is_file()
        and esophagus_png.is_file()
        and lobes_png.is_file()
    ):
        return None
    raw = json.loads(json_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"CT quant cache file is malformed: {json_path}")
    raw["series"] = series_info.model_dump()
    raw["qc_images"] = {
        "vessels_png": str(vessels_png),
        "esophagus_png": str(esophagus_png),
        "lobes_png": str(lobes_png),
    }
    raw["cached"] = True
    return CTQuantRecord.model_validate(raw)


def _copy_qc_images_to_dir(
    vessels_src: str | Path | None,
    esophagus_src: str | Path | None,
    lobes_src: str | Path | None,
    target_dir: Path,
) -> CTQuantQCImages:
    target_dir.mkdir(parents=True, exist_ok=True)
    vessels_dst: str | None = None
    esophagus_dst: str | None = None
    lobes_dst: str | None = None
    if vessels_src:
        dst = target_dir / "qc_vessels.png"
        shutil.copy2(vessels_src, dst)
        vessels_dst = str(dst)
    if esophagus_src:
        dst = target_dir / "qc_esophagus.png"
        shutil.copy2(esophagus_src, dst)
        esophagus_dst = str(dst)
    if lobes_src:
        dst = target_dir / "qc_lobes.png"
        shutil.copy2(lobes_src, dst)
        lobes_dst = str(dst)
    return CTQuantQCImages(
        vessels_png=vessels_dst,
        esophagus_png=esophagus_dst,
        lobes_png=lobes_dst,
    )


def _write_cached_quant(
    cache_dir: Path,
    key: str,
    record: CTQuantRecord,
    *,
    vessels_png: Path,
    esophagus_png: Path,
    lobes_png: Path,
) -> CTQuantRecord:
    entry_dir = cache_dir / key
    entry_dir.mkdir(parents=True, exist_ok=True)
    target_vessels = entry_dir / "qc_vessels.png"
    target_esophagus = entry_dir / "qc_esophagus.png"
    target_lobes = entry_dir / "qc_lobes.png"
    shutil.copy2(vessels_png, target_vessels)
    shutil.copy2(esophagus_png, target_esophagus)
    shutil.copy2(lobes_png, target_lobes)
    updated = record.model_copy(
        update={
            "qc_images": CTQuantQCImages(
                vessels_png=str(target_vessels),
                esophagus_png=str(target_esophagus),
                lobes_png=str(target_lobes),
            ),
        }
    )
    (entry_dir / "quant.json").write_text(
        updated.model_dump_json(indent=2) + "\n",
        encoding="utf-8",
    )
    return updated


def run_ct_quant(
    image_path: str | Path | None = None,
    *,
    series_stack: CTSeriesStack | None = None,
    config: CTQuantConfig | None = None,
    use_cache: bool = True,
    qc_output_dir: Path | None = None,
) -> CTQuantRecord:
    """在原始薄层 3D CT 上运行 TotalSegmentator 分割与几何测量，返回结构化定量记录 Q1。"""
    if (image_path is None) == (series_stack is None):
        raise ValueError("必须且只能提供 image_path 或 series_stack 之一")

    active_cfg = config if config is not None else load_ct_quant_config()
    stack: CTSeriesStack | None = None
    nifti_source: Path | None = None

    if series_stack is not None:
        stack = series_stack
        series_info = series_stack.info
        fingerprint = compute_image_fingerprint(
            Path(series_stack.info.source_path or "."),
            series_stack,
        )
    else:
        assert image_path is not None
        resolved = Path(image_path).expanduser().resolve()
        if not resolved.exists():
            raise FileNotFoundError(f"CT 影像路径不存在: {resolved}")
        if resolved.is_file():
            if not _is_nifti_path(resolved):
                raise ValueError(
                    f"不支持的影像文件格式（仅支持 DICOM 目录或 .nii/.nii.gz）: {resolved}"
                )
            nifti_source = resolved
            series_info = CTSeriesInfo(
                label="NIfTI 3D",
                thickness="",
                patient_key=("", str(resolved)),
                patient_name="",
                study_uid="",
                study_date="",
                source_path=str(resolved),
            )
            fingerprint = compute_image_fingerprint(resolved, None)
        else:
            stack = select_quant_series(single_study_series(resolved))
            series_info = stack.info
            fingerprint = compute_image_fingerprint(resolved, stack)

    series_info = research_series(series_info)
    cache_dir = active_cfg.cache_dir
    cache_key: str | None = None
    if use_cache and cache_dir is not None:
        cache_key = build_quant_cache_key(fingerprint, active_cfg)
        cached_record = _read_cached_quant(cache_dir, cache_key, series_info=series_info)
        if cached_record is not None:
            if qc_output_dir is not None:
                _copy_qc_images_to_dir(
                    cached_record.qc_images.vessels_png,
                    cached_record.qc_images.esophagus_png,
                    cached_record.qc_images.lobes_png,
                    qc_output_dir,
                )
            return cached_record

    if not active_cfg.totalseg_python.is_file():
        raise FileNotFoundError(
            f"未找到 totalseg Python 解释器: {active_cfg.totalseg_python}"
        )

    t0 = time.perf_counter()
    with TemporaryDirectory(prefix="ct-quant-") as tmp:
        tmp_path = Path(tmp)
        if nifti_source is not None:
            volume_path = nifti_source
        else:
            assert stack is not None
            volume_path = convert_series_to_nifti(stack, tmp_path / "nifti")

        out_json = tmp_path / "quant.json"
        qc_dir = tmp_path / "qc"
        cmd = [
            str(active_cfg.totalseg_python),
            str(_WORKER_PATH),
            "--input",
            str(volume_path),
            "--out-json",
            str(out_json),
            "--qc-dir",
            str(qc_dir),
            "--device",
            active_cfg.device,
            "--enable-mps-fallback",
            "1" if active_cfg.enable_mps_fallback else "0",
        ]
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=active_cfg.timeout_seconds,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise TimeoutError(
                f"CT 定量测量执行超时（>{active_cfg.timeout_seconds}s）"
            ) from exc

        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout or "").strip()[-1500:]
            raise RuntimeError(
                f"CT 定量测量子进程失败（退出码 {proc.returncode}）: {detail}"
            )
        if not out_json.is_file():
            raise RuntimeError("CT 定量测量未产出结果文件")

        payload: dict[str, Any] = json.loads(out_json.read_text(encoding="utf-8"))
        elapsed_s = round(time.perf_counter() - t0, 3)
        payload["obs_id"] = "Q1"
        payload["series"] = series_info.model_dump()
        payload["cached"] = False
        payload["elapsed_s"] = elapsed_s
        record = CTQuantRecord.model_validate(payload)

        if cache_key is not None and cache_dir is not None:
            saved = _write_cached_quant(
                cache_dir,
                cache_key,
                record,
                vessels_png=qc_dir / "qc_vessels.png",
                esophagus_png=qc_dir / "qc_esophagus.png",
                lobes_png=qc_dir / "qc_lobes.png",
            )
            if qc_output_dir is not None:
                _copy_qc_images_to_dir(
                    saved.qc_images.vessels_png,
                    saved.qc_images.esophagus_png,
                    saved.qc_images.lobes_png,
                    qc_output_dir,
                )
            return saved

        if qc_output_dir is not None:
            copied_qc = _copy_qc_images_to_dir(
                qc_dir / "qc_vessels.png",
                qc_dir / "qc_esophagus.png",
                qc_dir / "qc_lobes.png",
                qc_output_dir,
            )
            return record.model_copy(update={"qc_images": copied_qc})

        # 未启用磁盘缓存且未指定 qc_output_dir 时清空临时 PNG 路径，避免返回已销毁路径
        return record.model_copy(update={"qc_images": CTQuantQCImages()})
