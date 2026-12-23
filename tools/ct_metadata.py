"""影像科初评、复核及报告共用的 CT 输入参数与选片说明。"""

from collections.abc import Sequence
import re
from typing import get_args

import numpy as np

from schemas.ct_observation import GRID_MISMATCH
from schemas.radiology_reading import CTView, ScanPhaseAnnotation
from tools.ct_input import DicomSeriesInfo, SeriesParameters
from tools.ct_quant.schema import CTQuantRecord
from tools.ct_reader.cache import CTObservationRecord
from tools.ct_reader.dicom import CTSeriesInfo


_REFUSAL = re.compile(
    r"\b(?:i (?:can(?:not|'t) answer|am unable to answer)|non-imaging request|"
    r"please provide a ct|does not include sufficient chest anatomy|"
    r"(?:image|input) (?:does not appear to be|is not) a valid (?:chest )?ct"
    r"(?: (?:image|scan))?(?=[.!?]|$))\b",
    re.IGNORECASE,
)


def is_usable_observation(record: CTObservationRecord) -> bool:
    """拒答与空白不可作证。旧缓存缺少标志时仍核对正文，保留已有的不可用判定。"""
    if getattr(record, "failure_code", None) or not getattr(record, "usable", True):
        return False
    text = " ".join(record.text.replace("’", "'").split())
    # 开放式细节问题没有可供单独“是/否”判断的命题。保留普通封闭式问答。
    if "focusing specifically on " in record.prompt and text.casefold().rstrip(".!") in {"yes", "no"}:
        return False
    return bool(text) and not _REFUSAL.search(text)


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
        f"[{data.reference}] 序列 {data.number} {data.plane}，{data.frames} 帧，{data.acquisition}，"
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


VIEW_LABELS: dict[ScanPhaseAnnotation, str] = {
    "not_provided": "本次未提供",
    "not_annotated": "未明确标注，无法确认是否提供",
    "suspected": "存在疑似序列，时相待核实",
    "annotated_present": "已提供，未调阅",
    "reviewed": "已调阅，有可用观察",
    "limited": "已调阅，回答受限",
}


def ct_view_status(
    series: CTSeriesInfo | None, target: CTView,
    observations: Sequence[CTObservationRecord] = (),
) -> tuple[ScanPhaseAnnotation, set[str]]:
    """判断本次可用目录是否包含目标图像。呼吸相与体位独立判断，未知序列保留。"""
    if series is None and not observations:
        return "not_provided", set()
    if not isinstance(series, DicomSeriesInfo):
        return "not_annotated", set()

    axis = {"吸气", "呼气"} if target.endswith("相") else {"仰卧", "俯卧", "侧卧"}
    matches, possible = set(), set()
    suspected = False
    for item in (series.parameters, *series.alternatives):
        labels = set(re.split(r"[、\s,，]+", item.acquisition))
        known = labels & axis
        if len(known) != 1:
            possible.add(item.reference)
            if target == "呼气相" and "疑似呼气（物理判定）" in labels:
                suspected = True
        elif target[:-1] in known:
            matches.add(item.reference)
    if not matches:
        if suspected:
            return "suspected", possible
        if possible:
            return "not_annotated", possible
        return "not_provided", set()

    seen = [
        r for r in observations
        if getattr(r, "series_ref", None) in matches and not getattr(r, "failure_code", None)
    ]
    if not seen:
        return "annotated_present", matches
    return ("reviewed" if any(is_usable_observation(r) for r in seen) else "limited"), matches


def describe_ct_views(
    series: CTSeriesInfo | None, observations: Sequence[CTObservationRecord] = (),
) -> str:
    if series is None and not observations:
        return "本次未提供胸部 CT。"
    status = "，".join(
        f"{target}（{VIEW_LABELS[ct_view_status(series, target, observations)[0]]}）"
        for target in get_args(CTView)
    )
    for ref in _failed_series(observations):
        status += f"。{ref} {GRID_MISMATCH}"
    return status


def _failed_series(observations: Sequence[CTObservationRecord]) -> list[str]:
    return list(dict.fromkeys(
        r.series_ref for r in observations if getattr(r, "failure_code", None) == "grid_mismatch"
    ))


def visual_review_scope(
    series: CTSeriesInfo, observations: Sequence[CTObservationRecord] = (),
) -> str:
    """仅列出本次可直接调阅的图像，不把目录当成已阅证据。"""
    scope = f"本次主序列（{_selected(series)}）。未载入既往图像。"
    if isinstance(series, DicomSeriesInfo) and series.alternatives:
        failed = _failed_series(observations)
        available = [_describe(p) for p in series.alternatives if p.reference not in failed]
        if available:
            scope += "本次可另行调阅：" + "；".join(available)
    return (
        scope.rstrip("。") + "。" + describe_ct_views(series, observations)
        + "。仅说明本次可用资料，不推断患者是否做过检查。不能新建重建或完成同层配准。"
    )


def _visual_preprocessing_line(observations: Sequence[CTObservationRecord]) -> str | None:
    overview = next(iter(observations), None)
    if not overview:
        return None
    geo = overview.ct_geometry or {}
    visual = []
    for key, title in (("source_spacing_mm", "转换后原图"), ("resampled_spacing_mm", "重采样")):
        if key in geo:
            visual.append(f"{title}体素 {_dimensions(geo[key])} mm")
    if "resampled_shape_xyz" in geo:
        visual.append(f"重采样尺寸 {_dimensions(geo['resampled_shape_xyz'])}")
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
    observations: Sequence[CTObservationRecord] = (),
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
        if audit and series.selection_basis:
            lines.append(f"视觉选片依据：{series.selection_basis}")
    if series is not None:
        if audit:
            lines.append(f"视觉原始输入：{_selected(series)}")
        else:
            lines.append(visual_review_scope(series, observations))
    if audit:
        lines.append(describe_ct_views(series, observations))
        if visual_line := _visual_preprocessing_line(observations):
            lines.append(visual_line)
    if quant:
        if isinstance(measured, DicomSeriesInfo) and measured.selection_basis:
            lines.append(f"定量选片依据：{measured.selection_basis}")
        if measured is not None:
            lines.append(f"定量原始输入：{_selected(measured)}")
        lines.append(f"定量测量体素：{_dimensions(quant.spacing_mm)} mm")
    if isinstance(series, DicomSeriesInfo):
        unused = series.alternatives
        if isinstance(measured, DicomSeriesInfo):
            same = (series.parameters.uid, series.parameters.plane) == (
                measured.parameters.uid, measured.parameters.plane
            )
            lines.append("视觉与定量" + ("共用序列" if same else "使用不同序列"))
            unused = [item for item in unused if item != measured.parameters]
        if audit:
            for item in unused:
                lines.append(f"本次其他序列：{_describe(item)}")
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
        observations=observations,
        audit=True,
    )
    if isinstance(series, DicomSeriesInfo):
        for other in series.alternatives:
            records = [o for o in observations if getattr(o, "series_ref", None) == other.reference]
            if records:
                lines.append(f"已调阅 {other.reference}，{_visual_preprocessing_line(records)}")
    return "\n".join(f"- {line}" for line in lines) or "未提供序列元信息"


def format_scan_metadata_for_agent(
    series: CTSeriesInfo | None,
    quant: CTQuantRecord | None,
    observations: Sequence[CTObservationRecord] = (),
) -> str:
    """提供临床扫描目录。每套图像的实际视觉条件随观察交付。"""
    lines = _clinical_lines(
        series,
        quant,
        observations=observations,
        audit=False,
    )
    return "\n".join(f"- {line}" for line in lines) or "未提供序列元信息"


def format_observations(records: Sequence[CTObservationRecord]) -> str:
    """按图像保留问题和回答，长的几何信息每套仅列一次。"""
    blocks = [
        "只可引用回答直接描述的客观所见。工具附带的诊断推断不作证据。"
        "答复未涉及所问细节时保留该疑点，不得凭提问补全。"
    ] if records else []
    seen = set()
    for rec in records:
        ref = getattr(rec, "series_ref", None) or "单套图像或旧记录"
        if getattr(rec, "failure_code", None) == "grid_mismatch":
            blocks.append(f"[{rec.obs_id}] {ref} 调阅失败。{GRID_MISMATCH}不可引用或据此排除征象。")
            continue
        if ref not in seen:
            blocks.append(f"{ref} {_visual_preprocessing_line([rec])}")
            seen.add(ref)
        usable = is_usable_observation(rec)
        flag = "" if usable else "，无有效观察"
        answer = rec.text if usable else "未得到有效回答，不可作为支持或排除依据。"
        blocks.append(f"[{rec.obs_id}] {ref}{flag}\nQ: {rec.prompt}\nA: {answer}")
    return "\n\n".join(blocks)
