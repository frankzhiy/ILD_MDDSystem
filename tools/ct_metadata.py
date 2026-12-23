"""影像科初评、复核及报告共用的 CT 输入参数与选片说明。"""

from collections.abc import Sequence

import numpy as np

from tools.ct_input import DicomSeriesInfo, SeriesParameters
from tools.ct_quant.schema import CTQuantRecord
from tools.ct_reader.cache import CTObservationRecord
from tools.ct_reader.dicom import CTSeriesInfo


def record_visual_geometry(overview: CTObservationRecord) -> CTObservationRecord:
    """补记 MLX-Reason-CT 固定输入规格及本次实际几何信息，保留原始仿射矩阵。"""
    geometry = overview.ct_geometry
    if not geometry:
        return overview
    # MLX-Reason-CT 的视觉编码器固定输入尺寸，processor_mlx 在重采样后截断 HU。
    details = dict(geometry, input_shape_xyz=[192, 192, 192], hu_clip=[-1000, 1000])
    for stage in ("source", "resampled"):
        affine = geometry.get(f"{stage}_affine_ras_mm")
        if affine is not None:
            spacing = np.linalg.norm(np.asarray(affine)[:3, :3], axis=0)
            details[f"{stage}_spacing_mm"] = spacing.tolist()
    return overview.model_copy(update={"ct_geometry": details})


def _dimensions(values: Sequence[float]) -> str:
    return "×".join(f"{x:.5g}" for x in values)


def _describe(data: SeriesParameters) -> str:
    thickness = f"{data.thickness_mm:g}" if data.thickness_mm else "未知"
    spacing = f"{data.spacing_mm:g}" if data.spacing_mm else "未知"
    source = data.spacing_source
    if data.spacing_tag_mm and data.spacing_mm and not np.isclose(
        abs(data.spacing_tag_mm), data.spacing_mm, atol=0.01
    ):
        source += f"，标签 {data.spacing_tag_mm:g} mm"
    return (
        f"序列 {data.number} {data.plane}，{data.frames} 帧，{data.acquisition}，"
        f"层厚 {thickness} mm，层间距 {spacing} mm（{source}），"
        f"重建核 {data.kernel or '未标注'}（{data.kernel_type}）"
    )


def _selected(series: CTSeriesInfo) -> str:
    if not isinstance(series, DicomSeriesInfo):
        if series.label == "NIfTI 3D":
            return "NIfTI 3D，未提供 DICOM 序列参数"
        return (
            f"{series.label.split(' · ')[0]}，层厚 {series.thickness or '未知'} mm，"
            f"{series.frames} 帧，重建核 {series.kernel or '未标注'}"
        )
    data = series.parameters
    parts = [_describe(data)]
    if data.pixel_spacing_mm:
        parts.append(f"像素间距 {_dimensions(data.pixel_spacing_mm)} mm")
    if data.window_width is not None and data.window_center is not None:
        parts.append(f"默认显示窗宽/窗位 {data.window_width:g}/{data.window_center:g}")
    return "，".join(parts)


def visual_review_scope(series: CTSeriesInfo) -> str:
    """复核会话沿用初阅载入的三维序列。仅提供临床参数。"""
    return f"初阅与复核仅可查看同一套图像（{_selected(series)}）。可直接阅片的时间点仅有本次，未载入既往图像。如需判读其他序列，应另行调阅原片。"


def _visual_preprocessing_line(observations: Sequence[CTObservationRecord]) -> str | None:
    overview = next((rec for rec in observations if rec.kind == "overview"), None)
    if not overview:
        return None
    geo = overview.ct_geometry or {}
    visual = []
    for key, title in (("source_spacing_mm", "转换后原图"), ("resampled_spacing_mm", "重采样")):
        if key in geo:
            visual.append(f"{title}体素 {_dimensions(geo[key])} mm")
    if "input_shape_xyz" in geo:
        visual.append(f"裁剪尺寸 {_dimensions(geo['input_shape_xyz'])}")
    if "crop_start_padded_xyz" in geo:
        visual.append(f"补齐后裁剪起点 XYZ {geo['crop_start_padded_xyz']}")
    if "padding_xyz" in geo:
        visual.append(f"各轴两端补齐 {geo['padding_xyz']}")
    if "hu_clip" in geo:
        visual.append(f"HU 截断范围 {geo['hu_clip']}，独立于默认显示窗")
    return "视觉预处理：" + ("，".join(visual) or "未提供处理参数")


def _clinical_lines(
    series: CTSeriesInfo | None,
    quant: CTQuantRecord | None,
    *,
    visual_line: str | None = None,
    audit: bool = True,
) -> list[str]:
    """生成临床序列与定量参数说明；审计场景可嵌入视觉预处理几何说明。"""
    lines: list[str] = []
    measured = quant.series if quant else None
    if isinstance(series, DicomSeriesInfo):
        data = series.parameters
        device = f"{data.manufacturer} {data.model}".strip()
        if device:
            lines.append(f"设备：{device}")
        if series.selection_basis:
            lines.append(f"视觉选片依据：{series.selection_basis}")
    if series is not None:
        if audit:
            lines.append(f"视觉原始输入：{_selected(series)}")
        else:
            lines.append(visual_review_scope(series))
    if visual_line:
        lines.append(visual_line)
    if quant:
        if isinstance(measured, DicomSeriesInfo) and measured.selection_basis:
            lines.append(f"定量选片依据：{measured.selection_basis}")
        if measured is not None:
            lines.append(f"定量原始输入：{_selected(measured)}")
        lines.append(f"定量测量体素：{_dimensions(quant.spacing_mm)} mm")
    if isinstance(series, DicomSeriesInfo):
        if audit:
            available = [series.parameters, *series.alternatives]
            missing = [
                mark for mark in ("呼气", "俯卧")
                if not any(mark in item.acquisition for item in available)
            ]
            if missing:
                lines.append(f"本次可用序列中未识别到明确标注的{'、'.join(missing)}序列")
        unused = series.alternatives
        if isinstance(measured, DicomSeriesInfo):
            same = (series.parameters.uid, series.parameters.plane) == (
                measured.parameters.uid, measured.parameters.plane
            )
            lines.append("视觉与定量" + ("共用序列" if same else "使用不同序列"))
            unused = [item for item in unused if item != measured.parameters]
        for item in unused:
            label = "其他可用序列" if quant and not isinstance(measured, DicomSeriesInfo) else "已提供未使用"
            lines.append(f"{label}：{_describe(item)}")
    return lines


def format_scan_metadata(
    series: CTSeriesInfo | None,
    observations: Sequence[CTObservationRecord],
    quant: CTQuantRecord | None,
) -> str:
    """生成含完整视觉预处理几何参数的审计用技术说明（供报告与 Trace 展示）。"""
    lines = _clinical_lines(
        series,
        quant,
        visual_line=_visual_preprocessing_line(observations),
        audit=True,
    )
    return "\n".join(f"- {line}" for line in lines) or "未提供序列元信息"


def format_scan_metadata_for_agent(
    series: CTSeriesInfo | None,
    quant: CTQuantRecord | None,
) -> str:
    """仅向影像科推理提供临床扫描参数，排除底层重采样/裁剪规格与告警式提示。"""
    lines = _clinical_lines(
        series,
        quant,
        visual_line=None,
        audit=False,
    )
    return "\n".join(f"- {line}" for line in lines) or "未提供序列元信息"
