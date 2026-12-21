"""DICOM 实例去重、采集参数提取与视觉及定量序列优选。"""

from collections.abc import Sequence
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
import re
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field
from pydicom import dcmread

from configs.ct_reader_config import CTReaderConfig
from tools.ct_reader import (
    CTReadSession,
    CTSeriesInfo,
    CTSeriesStack,
    group_studies,
    scan_series,
)


KernelType = Literal["肺核", "锐利核", "常规核", "未分类"]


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


class DicomSeriesInfo(CTSeriesInfo):
    """在只读阅片接口的元信息上补充选片依据及同次检查的其余序列。"""

    selection_basis: str = ""
    parameters: SeriesParameters
    alternatives: list[SeriesParameters] = Field(default_factory=list)


def classify_kernel(manufacturer: str, kernel: str) -> KernelType:
    """仅按明确的厂商核名分类，不从默认显示窗推断重建核。"""
    vendor = manufacturer.upper()
    name = kernel.strip().upper()
    if name in {"LUNG", "LUNG PLUS", "LUNGPLUS"}:
        return "肺核"
    if name in {"STANDARD", "SOFT", "SOFT TISSUE", "STND"}:
        return "常规核"
    if name in {"BONE", "BONEPLUS", "BONE PLUS", "SHARP", "EDGE"}:
        return "锐利核"
    if "PHILIPS" in vendor:
        if name in {"A", "B", "C"}:
            return "常规核"
        if name in {"D", "YA", "YB", "YC"}:
            return "锐利核"
    if "SIEMENS" in vendor:
        if re.fullmatch(r"BL(?:5[67]|6[024]|70)[A-Z]?", name):
            return "肺核"
        if re.fullmatch(r"(?:B|I|BR)(?:20|30|31|32|35|36|40|41)[A-Z]?", name):
            return "常规核"
        if re.fullmatch(r"(?:B|I|BR)(?:50|60|65|70|75|80)[A-Z]?", name):
            return "锐利核"
    if "CANON" in vendor or "TOSHIBA" in vendor:
        if name in {"FC50", "FC51", "FC52", "FC53"}:
            return "肺核"
        if name in {"FC08", "FC10", "FC11", "FC12", "FC13"}:
            return "常规核"
    return "未分类"


def _parameters(stack: CTSeriesStack, positions: list[list[float]]) -> SeriesParameters:
    tags = dcmread(stack.paths[0], stop_before_pixels=True)
    info = stack.info
    orientation = tags.get("ImageOrientationPatient")
    spacing_tag = tags.get("SpacingBetweenSlices")
    spacing = abs(float(spacing_tag)) if spacing_tag else None
    source = "标签" if spacing else "未提供"
    if orientation and len(orientation) == 6 and len(positions) == info.frames:
        normal = np.cross(orientation[:3], orientation[3:])
        intervals = np.diff(np.sort(np.asarray(positions, dtype=float) @ normal))
        if np.all(intervals > 0):
            spacing = round(float(np.median(intervals)), 5)
            source = "位置" if np.allclose(intervals, spacing, atol=0.01) else "位置中位数，间距不均"
        else:
            spacing, source = None, "层面位置重复"

    def first_value(name: str) -> float | None:
        element = tags.data_element(name) if name in tags else None
        if element is None or not element.VM:
            return None
        return float(element.value[0] if element.VM > 1 else element.value)

    vendor = str(tags.get("Manufacturer", ""))
    description = str(tags.get("SeriesDescription", "")).upper()
    acquisition = []
    if re.search(r"(?<![A-Z])EXP(?:IRATION|IRATORY)?(?![A-Z])|呼气", description):
        acquisition.append("呼气")
    elif re.search(r"(?<![A-Z])INSP(?:IRATION|IRATORY)?(?![A-Z])|吸气", description):
        acquisition.append("吸气")
    if tags.get("PatientPosition") in ("HFP", "FFP"):
        acquisition.append("俯卧")
    if tags.get("ContrastBolusAgent"):
        acquisition.append("有对比剂记录")
    single_collimation = first_value("SingleCollimationWidth")
    total_collimation = first_value("TotalCollimationWidth")
    detector_rows: str | None = None
    if single_collimation and single_collimation > 0 and total_collimation and total_collimation > 0:
        ratio = total_collimation / single_collimation
        rounded = round(ratio)
        if rounded >= 1 and abs(ratio - rounded) < 0.05:
            detector_rows = f"{rounded}排（准直 {rounded}×{single_collimation:g} mm）"
    return SeriesParameters(
        uid=str(tags.SeriesInstanceUID),
        number=str(tags.get("SeriesNumber", "未标注")),
        manufacturer=vendor,
        model=str(tags.get("ManufacturerModelName", "")),
        plane=info.label.split(" · ")[0],
        frames=info.frames,
        thickness_mm=float(info.thickness) if info.thickness else None,
        pixel_spacing_mm=tags.get("PixelSpacing"),
        spacing_tag_mm=float(spacing_tag) if spacing_tag is not None else None,
        spacing_mm=spacing,
        spacing_source=source,
        kernel=info.kernel,
        kernel_type=classify_kernel(vendor, info.kernel),
        window_center=first_value("WindowCenter"),
        window_width=first_value("WindowWidth"),
        acquisition="、".join(acquisition) or "时相未标注",
        detector_rows=detector_rows,
    )


def _select_series(stacks: Sequence[CTSeriesStack], *, visual: bool) -> CTSeriesStack:
    if not stacks:
        raise ValueError("未找到可用的 3D CT 序列")

    def priority(stack: CTSeriesStack) -> tuple:
        info = stack.info
        data = info.parameters if isinstance(info, DicomSeriesInfo) else None
        thickness = float(info.thickness or "inf")
        spacing = data.spacing_mm if data else None
        kind = data.kernel_type if data else classify_kernel("", info.kernel)
        order = ("肺核", "锐利核", "常规核", "未分类") if visual else (
            "常规核", "未分类", "肺核", "锐利核"
        )
        return (
            info.label.startswith("轴位") and "重建" not in info.label,
            not data or not any(x in data.acquisition for x in ("呼气", "俯卧", "对比剂")),
            not data or data.spacing_source not in ("位置中位数，间距不均", "层面位置重复"),
            -max(thickness, spacing or thickness),
            -order.index(kind),
            -thickness,
            -(spacing or float("inf")),
            info.frames,
            ("肺窗" if visual else "软组织窗") in info.label,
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
        criteria = ("原生轴位", "扫描类型", "间距均匀性", "层厚与层间距较大值", "重建核",
                    "层厚", "层间距", "帧数", "同等条件下的默认显示窗")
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


def scan_unique_series(root: Path) -> list[CTSeriesStack]:
    """按序列保留每个 SOPInstanceUID 的首份文件，缺失编号时保留原文件。"""
    stacks: list[CTSeriesStack] = []
    for stack in scan_series(root):
        seen: set[str] = set()
        paths: list[Path] = []
        positions: list[list[float]] = []
        frames = 0
        for path in stack.paths:
            tags = dcmread(
                path, stop_before_pixels=True,
                specific_tags=["SOPInstanceUID", "NumberOfFrames", "ImagePositionPatient"],
            )
            uid = tags.get("SOPInstanceUID")
            if uid:
                if uid in seen:
                    continue
                seen.add(uid)
            if tags.get("ImagePositionPatient"):
                positions.append(tags.ImagePositionPatient)
            paths.append(path)
            frames += int(tags.get("NumberOfFrames") or 1)
        if frames > 1:
            stack.info.frames = frames
            stack.paths = paths
            stack.info = DicomSeriesInfo(**stack.info.model_dump(), parameters=_parameters(stack, positions))
            stacks.append(stack)
    return stacks


def single_study_series(root: Path) -> list[CTSeriesStack]:
    """校验目录只含一次有效检查，供视觉与定量工具分别选片。"""
    studies = group_studies(scan_unique_series(root))
    if not studies:
        raise ValueError(f"未在目录中找到可用的 3D CT 序列: {root}")
    if len(studies) > 1:
        raise ValueError(
            f"目录 {root} 中包含 {len(studies)} 次检查，请指定单次检查目录或传入选定序列"
        )
    return studies[0].series


def research_series(info: CTSeriesInfo) -> CTSeriesInfo:
    """只保留选片所需参数与稳定的伪名关联，避免写出 DICOM 标识。"""
    def token(uid: str) -> str:
        if not uid or re.fullmatch(r"anon-[a-f0-9]{24}", uid):
            return uid
        return "anon-" + sha256(uid.encode()).hexdigest()[:24]

    clean = info.model_copy(deep=True)
    clean.source_path = ""
    clean.patient_key = ("", "")
    clean.patient_name = ""
    clean.study_uid = token(info.study_uid)
    if isinstance(clean, DicomSeriesInfo):
        for item in [clean.parameters, *clean.alternatives]:
            item.uid = token(item.uid)
    return clean


def research_stack(stack: CTSeriesStack) -> CTSeriesStack:
    return replace(stack, info=research_series(stack.info))


def open_ct_session(
    image_path: str | Path, *, config: CTReaderConfig | None = None
) -> CTReadSession:
    """目录按去重后的序列选片，单文件沿用阅片工具的 NIfTI 入口。"""
    resolved = Path(image_path).expanduser().resolve()
    if resolved.is_dir():
        stack = select_visual_series(single_study_series(resolved))
        return CTReadSession(series_stack=research_stack(stack), config=config, use_cache=True)
    session = CTReadSession(resolved, config=config, use_cache=True)
    # NIfTI 路径由会话内部独立持有，首次读取前移除对外元数据中的路径。
    session.series_info.patient_key = ("", "")
    session.series_info.source_path = ""
    return session
