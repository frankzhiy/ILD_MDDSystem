"""DICOM 实例去重、物理抽样校验、采集参数提取与视觉及定量序列优选。"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path
import re
import sys
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field, computed_field
from pydicom import dcmread
from scipy.ndimage import binary_fill_holes

from configs.ct_reader_config import CTReaderConfig, load_ct_reader_config
from tools.ct_reader import (
    CTReadSession,
    CTSeriesInfo,
    CTSeriesStack,
    group_studies,
    scan_series,
)


KernelType = Literal["肺核", "锐利核", "常规核", "未分类"]

_EXCLUDED_IMAGE_TYPES: frozenset[str] = frozenset(
    {
        "LOCALIZER",
        "SCOUT",
        "PROJECTION IMAGE",
        "SCREEN SAVE",
        "DOSE_INFO",
        "CT_SOM PROT",
        "MIP",
        "MINIP",
        "VR",
        "VRT",
        "IODINE",
        "VIRTUAL_NON_CONTRAST",
        "VNC",
        "CAD",
    }
)
_EXCLUDED_DESC_RE = re.compile(
    r"(?<![A-Z])(?:MIP|MINIP|VR|VRT|IODINE|VNC|TOPOGRAM|SCOUT|LOCALIZER)(?![A-Z])"
    r"|DOSE\s*(?:REPORT|INFO)|PATIENT\s*PROTOCOL",
    re.I,
)
_CHEST_DESC_RE = re.compile(
    r"(?<![A-Z])(?:CHEST|THORAX|THORACIC|LUNG|HRCT|PULM(?:ONARY)?)(?![A-Z])|胸|肺",
    re.I,
)
_NON_CHEST_DESC_RE = re.compile(
    r"(?<![A-Z])(?:HEAD|BRAIN|SKULL|CRANIAL|SINUS|NECK|CERVICAL|ABDOMEN|ABD|"
    r"PELVIS|PELVIC|LIVER|HEPATIC|RENAL|KIDNEY|LUMBAR|SPINE|KNEE|SHOULDER|EXTREMITY)(?![A-Z])"
    r"|头颅|颅脑|头部|脑部|颈部|颈椎|全腹|上腹|下腹|腹部|盆腔|腰椎|四肢|膝关节|肩关节",
    re.I,
)
_EXP_RE = re.compile(r"(?<![A-Z])(?:EXP(?:IRATION|IRATORY)?|EX)(?![A-Z])|呼气", re.I)
_INSP_RE = re.compile(
    r"(?<![A-Z])INSP(?:IRATION|IRATORY)?(?![A-Z])"
    r"|(?:LUNG|CHEST|THORAX|HD)[-_ ]IN(?![A-Z])"
    r"|(?<![A-Z])IN[-_ ](?:LUNG|CHEST|THORAX|\d)|吸气",
    re.I,
)
_PRONE_RE = re.compile(r"(?<![A-Z])PRONE(?![A-Z])|俯卧", re.I)
_SUPINE_RE = re.compile(r"(?<![A-Z])SUPINE(?![A-Z])|仰卧", re.I)
_CONTRAST_DESC_RE = re.compile(
    r"(?<![A-Z])(?:C\+|CE|CTA|CTPA|ANGIO|ARTERIAL|VENOUS|PORTAL|DELAY(?:ED)?|ENHANCED)(?![A-Z])"
    r"|\d+(?:\.\d+)?\s*CC(?:'?S)?(?:\s*/\s*|\s+)SEC|增强|动脉期|静脉期|造影",
    re.I,
)

_MIN_CHEST_LUNG_AIR_L = 0.25
_LOCAL_FOV_MM = 220.0
_LOCAL_Z_SPAN_MM = 140.0
_LOCAL_MIN_FRAMES = 10
_ACQ_GROUP_GAP_S = 5.0
_PHYSICS_MAX_SAMPLES = 10


class SeriesParameters(BaseModel):
    """单套序列的采集与重建参数，供选片和影像科核查。"""

    uid: str
    number: str
    manufacturer: str
    model: str
    plane: str
    frames: int
    thickness_mm: float | None
    pixel_spacing_mm: tuple[float, float] | None
    spacing_tag_mm: float | None
    spacing_mm: float | None
    spacing_source: str
    kernel: str
    kernel_type: KernelType
    window_center: float | None
    window_width: float | None
    acquisition: str
    detector_rows: str | None = None
    z_span_mm: float | None = None
    fov_mm: float | None = None
    lung_air_volume_l: float | None = None
    lung_mean_hu: float | None = None
    is_local_fov: bool = False

    @computed_field
    @property
    def reference(self) -> str:
        """检查内序列代号。区分同号序列，不将原始 UID 放进工具参数。"""
        uid = _research_uid(self.uid)
        return "D" + sha256(f"{uid}|{self.plane}|{self.number}".encode()).hexdigest()[:10]


class DicomSeriesInfo(CTSeriesInfo):
    """在只读阅片接口的元信息上补充选片依据及同次检查的其余序列。"""

    selection_basis: str = ""
    parameters: SeriesParameters
    alternatives: list[SeriesParameters] = Field(default_factory=list)


class ExcludedSeries(BaseModel):
    """被硬准入过滤排除的非诊断或非胸部序列记录。"""

    number: str
    uid: str
    plane: str
    frames: int
    description: str
    reason: str


class StudyAuditReport(BaseModel):
    """单目录 DICOM 扫描与选片的只读审计结果。"""

    root_path: str
    study_count: int
    study_dates: list[str] = Field(default_factory=list)
    kept_count: int
    excluded: list[ExcludedSeries] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    error: str | None = None
    visual_series: DicomSeriesInfo | None = None
    quant_series: DicomSeriesInfo | None = None


@dataclass
class _SeriesScanContext:
    """扫描与过滤阶段内部上下文，避免非脱敏辅助标签进入对外 DicomSeriesInfo。"""

    stack: CTSeriesStack
    description: str
    body_part: str
    image_type: tuple[str, ...]
    acquisition_time_s: float | None
    physics_warning: str | None = None


def classify_kernel(manufacturer: str, kernel: str) -> KernelType:
    """仅按明确的厂商核名分类，不从默认显示窗推断重建核。"""
    vendor = manufacturer.upper()
    name = kernel.strip().upper()
    if name in {"LUNG", "LUNG PLUS", "LUNGPLUS", "CHST"}:
        return "肺核"
    if name in {"STANDARD", "SOFT", "SOFT TISSUE", "STND", "STND#", "DETAIL"}:
        return "常规核"
    if name in {"BONE", "BONEPLUS", "BONE PLUS", "SHARP", "EDGE"}:
        return "锐利核"
    if "PHILIPS" in vendor:
        if name in {"A", "B", "C", "UB"}:
            return "常规核"
        if name == "L":
            return "肺核"
        if name in {"D", "YA", "YB", "YC"}:
            return "锐利核"
    if "SIEMENS" in vendor:
        if re.fullmatch(r"BL(?:5[0-9]|6[0-9]|7[0-9])[A-Z]?", name):
            return "肺核"
        if re.fullmatch(r"(?:B|I|BR|QR)(?:20|30|31|32|35|36|40|41|44)[A-Z]?", name):
            return "常规核"
        if re.fullmatch(r"(?:B|I|BR|QR)(?:50|60|65|70|75|80)[A-Z]?", name):
            return "锐利核"
    if "CANON" in vendor or "TOSHIBA" in vendor:
        if re.fullmatch(r"FC(?:5[0-6]|8[1-6])", name):
            return "肺核"
        if re.fullmatch(r"FC(?:0[1-9]|1[0-8])", name):
            return "常规核"
        if re.fullmatch(r"FC3[0-5]", name):
            return "锐利核"
    if "UNITED IMAGING" in vendor or "UIH" in vendor:
        if "LUNG" in name or name in {"B_VSHARP", "L_SHARP", "L_VSHARP"}:
            return "肺核"
        if name in {"B_SOFT", "B_STANDARD", "SOFT", "STANDARD"}:
            return "常规核"
        if name in {"B_SHARP", "BONE"}:
            return "锐利核"
    if "NEUSOFT" in vendor:
        if re.fullmatch(r"F(?:70|80)[A-Z0-9]*", name):
            return "肺核"
        if re.fullmatch(r"F(?:20|30|40)[A-Z0-9]*", name):
            return "常规核"
        if re.fullmatch(r"F(?:50|60)[A-Z0-9]*", name):
            return "锐利核"
    return "未分类"


def _parse_dicom_time_seconds(raw: object) -> float | None:
    if raw is None:
        return None
    text = str(raw).strip()
    match = re.match(r"^(\d{2})(\d{2})(\d{2}(?:\.\d+)?)$", text)
    if not match:
        return None
    hh, mm, ss = int(match.group(1)), int(match.group(2)), float(match.group(3))
    if hh > 23 or mm > 59 or ss >= 60:
        return None
    return hh * 3600.0 + mm * 60.0 + ss


def _derivative_exclusion_reason(image_type: Sequence[str], description: str) -> str | None:
    upper_types = {str(x).strip().upper() for x in image_type}
    hit_types = sorted(upper_types & _EXCLUDED_IMAGE_TYPES)
    if hit_types:
        return f"衍生/非容积影像类型（{'、'.join(hit_types)}）"
    match = _EXCLUDED_DESC_RE.search(description)
    if match:
        return f"衍生/非诊断序列描述（{match.group(0)}）"
    return None


def _compute_geometry_along_normal(
    orientation: Sequence[float] | None,
    positioned_paths: Sequence[tuple[Path, list[float]]],
    total_frames: int,
    spacing_tag: float | None,
) -> tuple[float | None, str, float | None, list[tuple[float, Path]]]:
    spacing = spacing_tag
    source = "标签" if spacing else "未提供"
    z_span_mm: float | None = None
    sorted_slices: list[tuple[float, Path]] = []

    if orientation and len(orientation) == 6 and len(positioned_paths) == total_frames:
        normal = np.cross(orientation[:3], orientation[3:])
        coords = np.asarray([pos for _, pos in positioned_paths], dtype=float) @ normal
        order = np.argsort(coords)
        sorted_coords = coords[order]
        sorted_slices = [(float(coords[i]), positioned_paths[i][0]) for i in order]
        if len(sorted_coords) >= 2:
            z_span_mm = round(float(sorted_coords[-1] - sorted_coords[0]), 2)
            intervals = np.diff(sorted_coords)
            if np.all(intervals > 0):
                spacing = round(float(np.median(intervals)), 5)
                source = (
                    "位置"
                    if np.allclose(intervals, spacing, atol=0.01)
                    else "位置中位数，间距不均"
                )
            else:
                spacing, source = None, "层面位置重复"
    return spacing, source, z_span_mm, sorted_slices


def _probe_series_physics(
    plane: str,
    first_tags: object,
    sorted_slices: Sequence[tuple[float, Path]],
    z_span_mm: float | None,
) -> tuple[float | None, float | None, float | None, str | None]:
    """极轻量物理抽样：从首帧算 FOV，轴位序列均匀抽样最多 10 层粗估体内含气容积与均 HU。"""
    fov_mm: float | None = None
    rows = first_tags.get("Rows") if hasattr(first_tags, "get") else None
    cols = first_tags.get("Columns") if hasattr(first_tags, "get") else None
    ps = first_tags.get("PixelSpacing") if hasattr(first_tags, "get") else None
    if rows and cols and ps and len(ps) == 2:
        dy, dx = float(ps[0]), float(ps[1])
        fov_mm = round(min(int(rows) * dy, int(cols) * dx), 2)

    if plane != "轴位" or len(sorted_slices) < 2 or not z_span_mm or z_span_mm <= 0:
        return fov_mm, None, None, None

    n_sample = min(_PHYSICS_MAX_SAMPLES, len(sorted_slices))
    indices = np.linspace(0, len(sorted_slices) - 1, n_sample, dtype=int)
    lung_ml = 0.0
    hu_sum = 0.0
    hu_cnt = 0
    valid_samples = 0

    for idx in indices:
        _, path = sorted_slices[int(idx)]
        try:
            ds = dcmread(path)
        except (NotImplementedError, RuntimeError, ValueError) as exc:
            return fov_mm, None, None, f"像素读取受限，已跳过物理抽样：{exc}"
        if "PixelData" not in ds:
            return fov_mm, None, None, None
        slice_ps = ds.get("PixelSpacing")
        if not slice_ps or len(slice_ps) != 2:
            return fov_mm, None, None, None
        try:
            arr = ds.pixel_array
        except (NotImplementedError, RuntimeError, ValueError) as exc:
            return fov_mm, None, None, f"像素解码受限，已跳过物理抽样：{exc}"
        if arr.ndim != 2:
            return fov_mm, None, None, None

        h, w = arr.shape
        dy, dx = float(slice_ps[0]), float(slice_ps[1])
        stride = max(1, min(h, w) // 128)
        sub = arr[::stride, ::stride].astype(np.float32)
        slope = float(ds.get("RescaleSlope", 1.0))
        intercept = float(ds.get("RescaleIntercept", 0.0))
        sub = sub * slope + intercept

        body = binary_fill_holes(sub > -350.0)
        lung = body & (sub >= -950.0) & (sub <= -250.0)
        cnt = int(lung.sum())
        valid_samples += 1
        if cnt > 0:
            lung_ml += cnt * (dy * stride) * (dx * stride)
            hu_sum += float(sub[lung].sum())
            hu_cnt += cnt

    if valid_samples == 0:
        return fov_mm, None, None, None
    step_mm = z_span_mm / valid_samples
    lung_air_volume_l = round((lung_ml * step_mm / 1000.0) / 1000.0, 3)
    lung_mean_hu = round(hu_sum / hu_cnt, 1) if hu_cnt > 0 else None
    return fov_mm, lung_air_volume_l, lung_mean_hu, None


def _parse_acquisition_labels(tags: object, description: str) -> str:
    acquisition: list[str] = []
    has_exp = bool(_EXP_RE.search(description))
    has_insp = bool(_INSP_RE.search(description))
    if has_exp and not has_insp:
        acquisition.append("呼气")
    elif has_insp and not has_exp:
        acquisition.append("吸气")

    position = str(tags.get("PatientPosition", "")).strip().upper()
    positions = set()
    if position in ("HFP", "FFP") or _PRONE_RE.search(description):
        positions.add("俯卧")
    if position in ("HFS", "FFS") or _SUPINE_RE.search(description):
        positions.add("仰卧")
    if position in ("HFDR", "HFDL", "FFDR", "FFDL"):
        positions.add("侧卧")
    if len(positions) == 1:
        acquisition.extend(positions)
    elif positions:
        acquisition.append("体位标注冲突")

    if tags.get("ContrastBolusAgent"):
        acquisition.append("有对比剂记录")
    elif _CONTRAST_DESC_RE.search(description):
        acquisition.append("疑似对比剂（描述）")

    return "、".join(acquisition) or "时相未标注"


def _parameters(
    stack: CTSeriesStack,
    positioned_paths: list[tuple[Path, list[float]]],
) -> tuple[SeriesParameters, _SeriesScanContext]:
    tags = dcmread(stack.paths[0], stop_before_pixels=True)
    info = stack.info
    orientation = tags.get("ImageOrientationPatient")
    spacing_tag = tags.get("SpacingBetweenSlices")
    spacing_tag_val = abs(float(spacing_tag)) if spacing_tag else None
    spacing, source, z_span_mm, sorted_slices = _compute_geometry_along_normal(
        orientation, positioned_paths, info.frames, spacing_tag_val
    )

    def first_value(name: str) -> float | None:
        element = tags.data_element(name) if name in tags else None
        if element is None or not element.VM:
            return None
        return float(element.value[0] if element.VM > 1 else element.value)

    vendor = str(tags.get("Manufacturer", ""))
    description = str(tags.get("SeriesDescription", ""))
    body_part = str(tags.get("BodyPartExamined", ""))
    image_type = tuple(str(x) for x in tags.get("ImageType", []))
    plane = info.label.split(" · ")[0]
    acquisition_time_s = _parse_dicom_time_seconds(tags.get("AcquisitionTime"))

    is_derivative = _derivative_exclusion_reason(image_type, description) is not None
    if is_derivative:
        fov_mm = lung_air_volume_l = lung_mean_hu = physics_warning = None
    else:
        fov_mm, lung_air_volume_l, lung_mean_hu, physics_warning = _probe_series_physics(
            plane, tags, sorted_slices, z_span_mm
        )

    is_local_fov = False
    if plane == "轴位":
        if fov_mm is not None and fov_mm < _LOCAL_FOV_MM:
            is_local_fov = True
        if (
            info.frames >= _LOCAL_MIN_FRAMES
            and z_span_mm is not None
            and z_span_mm < _LOCAL_Z_SPAN_MM
        ):
            is_local_fov = True

    single_collimation = first_value("SingleCollimationWidth")
    total_collimation = first_value("TotalCollimationWidth")
    detector_rows: str | None = None
    if single_collimation and single_collimation > 0 and total_collimation and total_collimation > 0:
        ratio = total_collimation / single_collimation
        rounded = round(ratio)
        if rounded >= 1 and abs(ratio - rounded) < 0.05:
            detector_rows = f"{rounded}排（准直 {rounded}×{single_collimation:g} mm）"

    params = SeriesParameters(
        uid=str(tags.SeriesInstanceUID),
        number=str(tags.get("SeriesNumber", "未标注")),
        manufacturer=vendor,
        model=str(tags.get("ManufacturerModelName", "")),
        plane=plane,
        frames=info.frames,
        thickness_mm=float(info.thickness) if info.thickness else None,
        pixel_spacing_mm=tags.get("PixelSpacing"),
        spacing_tag_mm=spacing_tag_val,
        spacing_mm=spacing,
        spacing_source=source,
        kernel=info.kernel,
        kernel_type=classify_kernel(vendor, info.kernel),
        window_center=first_value("WindowCenter"),
        window_width=first_value("WindowWidth"),
        acquisition=_parse_acquisition_labels(tags, description),
        detector_rows=detector_rows,
        z_span_mm=z_span_mm,
        fov_mm=fov_mm,
        lung_air_volume_l=lung_air_volume_l,
        lung_mean_hu=lung_mean_hu,
        is_local_fov=is_local_fov,
    )
    ctx = _SeriesScanContext(
        stack=stack,
        description=description,
        body_part=body_part,
        image_type=image_type,
        acquisition_time_s=acquisition_time_s,
        physics_warning=physics_warning,
    )
    return params, ctx


def _non_chest_exclusion_reason(ctx: _SeriesScanContext, params: SeriesParameters) -> str | None:
    if _NON_CHEST_DESC_RE.search(ctx.description) and not _CHEST_DESC_RE.search(ctx.description):
        return f"非胸部序列描述（{ctx.description.strip()}）"
    if (
        ctx.body_part
        and _NON_CHEST_DESC_RE.search(ctx.body_part)
        and not _CHEST_DESC_RE.search(ctx.body_part)
        and params.lung_air_volume_l is not None
        and params.lung_air_volume_l < _MIN_CHEST_LUNG_AIR_L
    ):
        return (
            f"非胸部部位且肺含气容积过低"
            f"（BodyPart={ctx.body_part}，约 {params.lung_air_volume_l:.2f} L）"
        )
    if (
        params.plane == "轴位"
        and params.lung_air_volume_l is not None
        and params.lung_air_volume_l < _MIN_CHEST_LUNG_AIR_L
    ):
        return f"物理抽样肺含气容积过低（约 {params.lung_air_volume_l:.2f} L < {_MIN_CHEST_LUNG_AIR_L:.2f} L）"
    return None


def _thickness_tier(eff_mm: float) -> int:
    """临床层厚分档：黄金薄层优先于超薄，绝不丢弃厚层（如 5mm）。"""
    if not np.isfinite(eff_mm):
        return 5
    if 0.5 <= eff_mm <= 1.5:
        return 0
    if 0 < eff_mm < 0.5:
        return 1
    if 1.5 < eff_mm <= 3.0:
        return 2
    if 3.0 < eff_mm <= 5.5:
        return 3
    return 4


def _effective_thickness(stack: CTSeriesStack) -> tuple[float, float, float | None]:
    info = stack.info
    data = info.parameters if isinstance(info, DicomSeriesInfo) else None
    thickness = float(info.thickness or "inf")
    spacing = data.spacing_mm if data else None
    eff = max(thickness, spacing or thickness) if np.isfinite(thickness) else (spacing or float("inf"))
    return eff, thickness, spacing


def _infer_cross_acquisition_phases(contexts: list[_SeriesScanContext]) -> list[str]:
    """对同 Study 内跨采集时间、未标注呼吸相的原生全胸轴位序列做物理呼气判定。"""
    candidates = [
        ctx
        for ctx in contexts
        if isinstance(ctx.stack.info, DicomSeriesInfo)
        and ctx.stack.info.parameters.plane == "轴位"
        and not ctx.stack.info.parameters.is_local_fov
        and ctx.acquisition_time_s is not None
        and ctx.stack.info.parameters.lung_air_volume_l is not None
        and ctx.stack.info.parameters.lung_mean_hu is not None
    ]
    if len(candidates) < 2:
        return []

    candidates.sort(key=lambda c: c.acquisition_time_s or 0.0)
    groups: list[list[_SeriesScanContext]] = []
    for ctx in candidates:
        assert ctx.acquisition_time_s is not None
        if not groups or (ctx.acquisition_time_s - (groups[-1][-1].acquisition_time_s or 0.0)) > _ACQ_GROUP_GAP_S:
            groups.append([ctx])
        else:
            groups[-1].append(ctx)

    if len(groups) < 2:
        return []

    def _group_has_kernel(group: list[_SeriesScanContext], kind: KernelType) -> bool:
        return any(
            isinstance(c.stack.info, DicomSeriesInfo) and c.stack.info.parameters.kernel_type == kind
            for c in group
        )

    preferred_kernel: KernelType | None = None
    if all(_group_has_kernel(g, "常规核") for g in groups):
        preferred_kernel = "常规核"
    elif all(_group_has_kernel(g, "肺核") for g in groups):
        preferred_kernel = "肺核"

    stats: list[tuple[float, float]] = []
    for group in groups:
        subset = [
            c.stack.info.parameters
            for c in group
            if isinstance(c.stack.info, DicomSeriesInfo)
            and (preferred_kernel is None or c.stack.info.parameters.kernel_type == preferred_kernel)
            and c.stack.info.parameters.lung_air_volume_l is not None
            and c.stack.info.parameters.lung_mean_hu is not None
        ]
        vols = [p.lung_air_volume_l for p in subset if p.lung_air_volume_l is not None]
        hus = [p.lung_mean_hu for p in subset if p.lung_mean_hu is not None]
        stats.append((float(np.median(vols)), float(np.median(hus))))

    max_idx = max(range(len(stats)), key=lambda i: stats[i][0])
    max_vol, ref_hu = stats[max_idx]
    warnings: list[str] = []

    for idx, group in enumerate(groups):
        if idx == max_idx:
            continue
        vol, mean_hu = stats[idx]
        if vol <= max_vol * 0.90 and mean_hu >= ref_hu + 20.0:
            triggered = False
            for ctx in group:
                assert isinstance(ctx.stack.info, DicomSeriesInfo)
                acq = ctx.stack.info.parameters.acquisition
                if "吸气" in acq or "呼气" in acq:
                    continue
                new_acq = (
                    "疑似呼气（物理判定）"
                    if acq == "时相未标注"
                    else f"{acq}、疑似呼气（物理判定）"
                )
                ctx.stack.info = ctx.stack.info.model_copy(
                    update={"parameters": ctx.stack.info.parameters.model_copy(update={"acquisition": new_acq})}
                )
                triggered = True
            if triggered:
                warnings.append(
                    f"物理呼吸相判定：检测到另一采集组肺含气容积较低（约 {vol:.2f} L / {mean_hu:.1f} HU "
                    f"vs 最大组 {max_vol:.2f} L / {ref_hu:.1f} HU），已标为疑似呼气（物理判定）"
                )

    return warnings


def _select_series(stacks: Sequence[CTSeriesStack], *, visual: bool) -> CTSeriesStack:
    if not stacks:
        raise ValueError("未找到可用的 3D CT 序列")

    def priority(stack: CTSeriesStack) -> tuple:
        info = stack.info
        data = info.parameters if isinstance(info, DicomSeriesInfo) else None
        eff, thickness, spacing = _effective_thickness(stack)
        kind = data.kernel_type if data else classify_kernel("", info.kernel)
        order = ("肺核", "锐利核", "常规核", "未分类") if visual else (
            "常规核", "未分类", "肺核", "锐利核"
        )
        return (
            info.label.startswith("轴位") and "重建" not in info.label,
            not data or not data.is_local_fov,
            not data or not any(x in data.acquisition for x in ("呼气", "俯卧")),
            not data or "对比剂" not in data.acquisition,
            not data or data.spacing_source not in ("位置中位数，间距不均", "层面位置重复"),
            -_thickness_tier(eff),
            -order.index(kind),
            -eff,
            -thickness,
            -(spacing or float("inf")),
            ("肺窗" if visual else "软组织窗") in info.label,
            info.frames,
        )

    ranked = sorted(stacks, key=priority, reverse=True)
    selected = ranked[0]
    if not isinstance(selected.info, DicomSeriesInfo):
        return selected
    others = [
        s.info.parameters for s in stacks
        if s is not selected and isinstance(s.info, DicomSeriesInfo)
    ]
    basis = "仅有一套可用序列"
    if len(ranked) > 1:
        criteria = (
            "原生轴位",
            "完整胸腔视野",
            "扫描时相与体位",
            "非增强扫描",
            "间距均匀性",
            "层厚分档",
            "重建核",
            "层厚与层间距较大值",
            "层厚",
            "层间距",
            "同等条件下的默认显示窗",
            "帧数",
        )
        winner, runner_up = priority(selected), priority(ranked[1])
        reason = next(
            (name for name, a, b in zip(criteria, winner, runner_up, strict=True) if a != b),
            "同等条件下的扫描顺序",
        )
        number = ranked[1].info.parameters.number if isinstance(ranked[1].info, DicomSeriesInfo) else "未知"
        basis = f"与备选序列 {number} 比较，按{reason}优选"
    info = selected.info.model_copy(
        update={"alternatives": others if visual else [], "selection_basis": basis}
    )
    return replace(selected, info=info)


def select_visual_series(stacks: Sequence[CTSeriesStack]) -> CTSeriesStack:
    """优选肺实质观察序列。"""
    return _select_series(stacks, visual=True)


def select_quant_series(stacks: Sequence[CTSeriesStack]) -> CTSeriesStack:
    """优选解剖分割及几何测量序列。"""
    return _select_series(stacks, visual=False)


def _scan_series_contexts(root: Path) -> list[_SeriesScanContext]:
    """扫描去重并提取参数与内部过滤上下文。"""
    contexts: list[_SeriesScanContext] = []
    for stack in scan_series(root):
        seen: set[str] = set()
        paths: list[Path] = []
        positioned_paths: list[tuple[Path, list[float]]] = []
        frames = 0
        for path in stack.paths:
            tags = dcmread(
                path,
                stop_before_pixels=True,
                specific_tags=["SOPInstanceUID", "NumberOfFrames", "ImagePositionPatient"],
            )
            uid = tags.get("SOPInstanceUID")
            if uid:
                if uid in seen:
                    continue
                seen.add(uid)
            pos = tags.get("ImagePositionPatient")
            if pos and len(pos) == 3:
                positioned_paths.append((path, [float(v) for v in pos]))
            paths.append(path)
            frames += int(tags.get("NumberOfFrames") or 1)
        if frames > 1:
            stack.info.frames = frames
            stack.paths = paths
            params, ctx = _parameters(stack, positioned_paths)
            stack.info = DicomSeriesInfo(**stack.info.model_dump(), parameters=params)
            contexts.append(ctx)
    return contexts


def _filter_contexts(
    contexts: list[_SeriesScanContext],
) -> tuple[list[_SeriesScanContext], list[ExcludedSeries], list[str]]:
    kept: list[_SeriesScanContext] = []
    excluded: list[ExcludedSeries] = []
    warnings: list[str] = []
    for ctx in contexts:
        assert isinstance(ctx.stack.info, DicomSeriesInfo)
        params = ctx.stack.info.parameters
        reason = _derivative_exclusion_reason(ctx.image_type, ctx.description)
        if reason is None:
            reason = _non_chest_exclusion_reason(ctx, params)
        if reason is not None:
            excluded.append(
                ExcludedSeries(
                    number=params.number,
                    uid=params.uid,
                    plane=params.plane,
                    frames=params.frames,
                    description=ctx.description,
                    reason=reason,
                )
            )
            continue
        if ctx.physics_warning:
            warnings.append(f"序列 {params.number}: {ctx.physics_warning}")
        kept.append(ctx)
    return kept, excluded, warnings


def scan_unique_series(root: Path) -> list[CTSeriesStack]:
    """按序列保留每个 SOPInstanceUID 的首份文件，并过滤非诊断/非胸部序列。"""
    contexts = _scan_series_contexts(root)
    kept, _, _ = _filter_contexts(contexts)
    by_study: dict[tuple[tuple[str, str], str], list[_SeriesScanContext]] = {}
    for ctx in kept:
        key = (ctx.stack.info.patient_key, ctx.stack.info.study_uid)
        by_study.setdefault(key, []).append(ctx)
    for study_contexts in by_study.values():
        _infer_cross_acquisition_phases(study_contexts)
    return [ctx.stack for ctx in kept]


def inspect_dicom_directory(root: Path) -> StudyAuditReport:
    """只读审阅单个 DICOM 目录的过滤、分组、告警与双路选片结果。"""
    resolved = Path(root).expanduser().resolve()
    contexts = _scan_series_contexts(resolved)
    kept, excluded, warnings = _filter_contexts(contexts)

    ctx_by_uid_plane = {
        (ctx.stack.info.study_uid, ctx.stack.info.parameters.uid, ctx.stack.info.parameters.plane): ctx
        for ctx in kept
        if isinstance(ctx.stack.info, DicomSeriesInfo)
    }
    studies = group_studies([ctx.stack for ctx in kept])
    study_dates = sorted({entry.study_date for entry in studies})

    if not studies:
        msg = f"未在目录中找到可用的胸部 3D CT 序列: {resolved}"
        if excluded:
            msg += f"（已排除 {len(excluded)} 个非胸部或衍生序列）"
        return StudyAuditReport(
            root_path=str(resolved),
            study_count=0,
            study_dates=[],
            kept_count=0,
            excluded=excluded,
            warnings=warnings,
            error=msg,
        )

    if len(studies) > 1:
        details = "；".join(
            f"{entry.study_date}（{len(entry.series)} 个序列）" for entry in studies
        )
        return StudyAuditReport(
            root_path=str(resolved),
            study_count=len(studies),
            study_dates=study_dates,
            kept_count=len(kept),
            excluded=excluded,
            warnings=warnings,
            error=(
                f"目录 {resolved} 中包含 {len(studies)} 次胸部检查（{details}），"
                "请人工确认保留哪一次检查（T0）"
            ),
        )

    study_contexts = [
        ctx_by_uid_plane[(s.info.study_uid, s.info.parameters.uid, s.info.parameters.plane)]
        for s in studies[0].series
        if isinstance(s.info, DicomSeriesInfo)
    ]
    phase_warnings = _infer_cross_acquisition_phases(study_contexts)
    warnings.extend(phase_warnings)

    # 检测同一 Study 下存在多个未标注呼吸相的独立原生轴位全胸采集组
    unlabeled_acq_times: list[float] = sorted(
        ctx.acquisition_time_s
        for ctx in study_contexts
        if isinstance(ctx.stack.info, DicomSeriesInfo)
        and ctx.stack.info.parameters.plane == "轴位"
        and not ctx.stack.info.parameters.is_local_fov
        and ctx.acquisition_time_s is not None
        and "吸气" not in ctx.stack.info.parameters.acquisition
        and "呼气" not in ctx.stack.info.parameters.acquisition
    )
    unlabeled_groups = 0
    prev_t: float | None = None
    for t_val in unlabeled_acq_times:
        if prev_t is None or (t_val - prev_t) > _ACQ_GROUP_GAP_S:
            unlabeled_groups += 1
        prev_t = t_val
    if unlabeled_groups >= 2:
        warnings.append(
            f"同次检查存在 {unlabeled_groups} 次未标注呼吸相的独立采集，建议人工确认吸气相"
        )

    study_stacks = [ctx.stack for ctx in study_contexts]
    visual = select_visual_series(study_stacks).info
    quant = select_quant_series(study_stacks).info
    assert isinstance(visual, DicomSeriesInfo) and isinstance(quant, DicomSeriesInfo)

    return StudyAuditReport(
        root_path=str(resolved),
        study_count=1,
        study_dates=study_dates,
        kept_count=len(study_stacks),
        excluded=excluded,
        warnings=warnings,
        visual_series=visual,
        quant_series=quant,
    )


def single_study_series(root: Path) -> list[CTSeriesStack]:
    """过滤非诊断/非胸部序列并校验目录只含一次有效胸部检查。"""
    resolved = Path(root).expanduser().resolve()
    contexts = _scan_series_contexts(resolved)
    kept, excluded, _ = _filter_contexts(contexts)
    studies = group_studies([ctx.stack for ctx in kept])
    if not studies:
        msg = f"未在目录中找到可用的胸部 3D CT 序列: {resolved}"
        if excluded:
            msg += f"（已排除 {len(excluded)} 个非胸部或衍生序列）"
        raise ValueError(msg)
    if len(studies) > 1:
        details = "；".join(
            f"{entry.study_date}（{len(entry.series)} 个序列）" for entry in studies
        )
        raise ValueError(
            f"目录 {resolved} 中包含 {len(studies)} 次胸部检查（{details}），"
            "请人工确认保留哪一次检查（T0）"
        )
    _infer_cross_acquisition_phases(kept)
    return studies[0].series


def _research_uid(uid: str) -> str:
    if not uid or re.fullmatch(r"anon-[a-f0-9]{24}", uid):
        return uid
    return "anon-" + sha256(uid.encode()).hexdigest()[:24]


def research_series(info: CTSeriesInfo) -> CTSeriesInfo:
    """只保留选片所需参数与稳定的伪名关联，避免写出 DICOM 标识。"""

    clean = info.model_copy(deep=True)
    clean.source_path = ""
    clean.patient_key = ("", "")
    clean.patient_name = ""
    clean.study_uid = _research_uid(info.study_uid)
    if isinstance(clean, DicomSeriesInfo):
        for item in [clean.parameters, *clean.alternatives]:
            item.uid = _research_uid(item.uid)
    return clean


def research_stack(stack: CTSeriesStack) -> CTSeriesStack:
    return replace(stack, info=research_series(stack.info))


class CTStudySession:
    """本次检查只保留一个活动阅片器。主序列独立于当前调阅的序列。"""

    def __init__(
        self, stacks: Sequence[CTSeriesStack], *, config: CTReaderConfig | None, use_cache: bool,
    ):
        if len({s.info.study_uid for s in stacks}) != 1:
            raise ValueError("只允许调阅同一次检查的序列")
        selected = select_visual_series(stacks)
        self.config = config if config is not None else load_ct_reader_config()
        self._use_cache = use_cache
        self._stacks = {s.info.parameters.reference: research_stack(s) for s in stacks}
        if len(self._stacks) != len(stacks):
            raise ValueError("序列代号存在歧义，无法安全切换图像")
        self.series_info = research_series(selected.info)
        self._reader: CTReadSession | None = None
        self._active: str | None = None
        self._started = False
        self._closed = False

    def select_primary(self, reference: str) -> None:
        if self._closed or self._started:
            raise RuntimeError("开始阅片后不能重新选择主序列")
        if reference not in self._stacks:
            raise ValueError("主序列不在本次目录中")
        self.series_info = self._stacks[reference].info.model_copy(update={
            "selection_basis": "影像科依据本次检查目录选择",
            "alternatives": [s.info.parameters for k, s in self._stacks.items() if k != reference],
        })

    def reader(self, reference: str | None = None) -> CTReadSession:
        if self._closed:
            raise RuntimeError("本次阅片已结束")
        key = reference or self.series_info.parameters.reference
        if key not in self._stacks:
            raise ValueError("序列不在本次目录中")
        if self._reader is None or key != self._active:
            self.release_reader()
            self._reader = CTReadSession(
                series_stack=self._stacks[key], config=self.config, use_cache=self._use_cache,
            )
            self._active = key
            self._started = True
        return self._reader

    def read_overview(self, *, prompt: str | None = None):
        return self.reader().read_overview(prompt=prompt)

    def ask(self, question: str):
        return self.reader().ask(question)

    def release_reader(self) -> None:
        """释放活动卷的模型与临时文件，仍保留本次主序列选择和调阅目录。"""
        if self._reader is not None:
            self._reader.close()
            self._reader = None
            self._active = None
            # 关闭卷后释放 MLX 保留的空闲缓冲区。命中磁盘缓存时不额外加载 Metal。
            if mx := sys.modules.get("mlx.core"):
                mx.clear_cache()

    def close(self) -> None:
        self.release_reader()
        self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def open_ct_session(
    image_path: str | Path, *, config: CTReaderConfig | None = None
) -> CTReadSession | CTStudySession:
    """目录按去重与过滤后的序列选片，单文件沿用阅片工具的 NIfTI 入口。"""
    resolved = Path(image_path).expanduser().resolve()
    if resolved.is_dir():
        return CTStudySession(single_study_series(resolved), config=config, use_cache=True)
    session = CTReadSession(resolved, config=config, use_cache=True)
    # NIfTI 路径由会话内部独立持有，首次读取前移除对外元数据中的路径。
    session.series_info.patient_key = ("", "")
    session.series_info.source_path = ""
    return session
