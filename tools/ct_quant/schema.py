"""3D CT 定量分割测量结果契约与唯一格式化入口。"""

from __future__ import annotations

from pydantic import BaseModel, Field, field_validator

from tools.ct_input import DicomSeriesInfo, research_series
from tools.ct_reader.dicom import CTSeriesInfo


class LungLobeMetrics(BaseModel):
    """单个肺叶的容积与 CT 衰减区间分布统计。"""

    lobe: str
    lobe_zh: str
    volume_ml: float
    mean_hu: float
    low_attenuation_pct: float
    high_attenuation_pct: float
    very_high_attenuation_pct: float
    hu_hist_pct: list[float] = Field(default_factory=list)


class LungMetrics(BaseModel):
    """全肺及各肺叶定量容积与衰减区间分布汇总。"""

    total_volume_ml: float
    right_volume_ml: float
    left_volume_ml: float
    lower_lobes_volume_ml: float
    lower_lobes_ratio_pct: float
    hu_hist_edges_hu: list[int] = Field(default_factory=list)
    lobes: list[LungLobeMetrics]


class VesselMetrics(BaseModel):
    """主肺动脉与升主动脉定量径线及 PA/Ao 比值。"""

    mpa_diameter_3d_mm: float
    mpa_diameter_2d_mm: float
    aao_diameter_3d_mm: float
    aao_diameter_2d_mm: float
    pa_ao_ratio_3d: float
    pa_ao_ratio_2d: float
    slice_z: int
    mpa_center_xy: tuple[float, float]
    aao_center_xy: tuple[float, float]


class EsophagusSegmentMetrics(BaseModel):
    """胸段食管单段口径统计（短轴内切径与等效圆径）。"""

    inscribed_median_mm: float
    inscribed_p90_mm: float
    inscribed_max_mm: float
    equiv_max_mm: float
    max_slice_z: int
    max_center_xy: tuple[float, float]


class EsophagusMetrics(BaseModel):
    """胸段食管分段口径（区分上中段 2/3 与近膈肌下 1/3）。"""

    upper_mid: EsophagusSegmentMetrics
    lower_third: EsophagusSegmentMetrics


class CTQuantQCImages(BaseModel):
    """带测量标注的质控 PNG 文件路径。"""

    vessels_png: str | None = None
    esophagus_png: str | None = None
    lobes_png: str | None = None


def vessel_discrepancy_warning(vessels: VesselMetrics) -> str | None:
    """检查主肺动脉 2D 截面与 3D 空间内切径/比值是否存在明显差异。"""
    mpa_diff = abs(vessels.mpa_diameter_2d_mm - vessels.mpa_diameter_3d_mm)
    ratio_diff = abs(vessels.pa_ao_ratio_2d - vessels.pa_ao_ratio_3d)
    if mpa_diff < 3.0 and ratio_diff < 0.10:
        return None
    parts: list[str] = []
    if mpa_diff >= 3.0:
        parts.append(f"主肺动脉径线差 {mpa_diff:.1f} mm")
    if ratio_diff >= 0.10:
        parts.append(f"PA/Ao 比值差 {ratio_diff:.2f}")
    return (
        f"2D 截面与 3D 空间内切径测量差异较大（{'，'.join(parts)}），"
        "请结合质控图、扫描层厚及视觉形态综合判读，不宜单凭固定阈值直接定性。"
    )


class CTQuantRecord(BaseModel):
    """单次 TotalSegmentator + 几何测量定量清单记录（默认事实编号 Q1）。"""

    obs_id: str = "Q1"
    series: DicomSeriesInfo | CTSeriesInfo | None = None
    spacing_mm: tuple[float, float, float]
    shape_xyz: tuple[int, int, int]
    lung: LungMetrics
    vessels: VesselMetrics
    esophagus: EsophagusMetrics
    qc_images: CTQuantQCImages = Field(default_factory=CTQuantQCImages, exclude=True)
    cached: bool = False
    elapsed_s: float | None = None

    @field_validator("series")
    @classmethod
    def _research_series(cls, value: CTSeriesInfo | None) -> CTSeriesInfo | None:
        return research_series(value) if value else None


def format_quant_for_prompt(record: CTQuantRecord) -> str:
    """将定量测量清单格式化为供影像科 Agent 与主持人使用的结构化文本（不含直方图 bin 数组）。"""
    vessels = record.vessels
    lung = record.lung
    esophagus = record.esophagus
    lobe_lines = [
        (
            f"  - {item.lobe_zh}（{item.lobe}）: 体积 {item.volume_ml:.1f} mL | "
            f"平均 {item.mean_hu:.1f} HU | 低衰减区(<-950HU) {item.low_attenuation_pct:.2f}% | "
            f"高衰减区间([-700,-200]HU) {item.high_attenuation_pct:.2f}% | "
            f"极高衰减区(>-200HU) {item.very_high_attenuation_pct:.2f}%"
        )
        for item in lung.lobes
    ]
    vessel_lines = [
        "1. 大血管径线（主肺动脉 / 升主动脉，轴位测量层面 z=" + str(vessels.slice_z) + "）：",
        f"  - 主肺动脉（MPA）最大内切径：3D={vessels.mpa_diameter_3d_mm:.1f} mm（2D截面={vessels.mpa_diameter_2d_mm:.1f} mm）",
        f"  - 升主动脉（AAo）最大内切径：3D={vessels.aao_diameter_3d_mm:.1f} mm（2D截面={vessels.aao_diameter_2d_mm:.1f} mm）",
        f"  - PA/Ao 比值：3D={vessels.pa_ao_ratio_3d:.2f}（2D={vessels.pa_ao_ratio_2d:.2f}）",
    ]
    discrepancy_note = vessel_discrepancy_warning(vessels)
    if discrepancy_note is not None:
        vessel_lines.append(f"  - 注意：{discrepancy_note}")

    return "\n".join(
        [
            f"[{record.obs_id}] 3D CT 全分辨率定量测量清单（基于 {record.spacing_mm[0]:.2f}×{record.spacing_mm[1]:.2f}×{record.spacing_mm[2]:.2f} mm 原图）",
            *vessel_lines,
            "2. 五肺叶容积与密度统计：",
            (
                f"  - 全肺总容积：{lung.total_volume_ml:.1f} mL（右肺 {lung.right_volume_ml:.1f} mL，"
                f"左肺 {lung.left_volume_ml:.1f} mL）；双下叶合计 {lung.lower_lobes_volume_ml:.1f} mL"
                f"（占全肺 {lung.lower_lobes_ratio_pct:.1f}%）"
            ),
            *lobe_lines,
            (
                "  - 注：密度区间为客观 CT 值分布统计（受吸气程度、扫描层厚、重建核与坠积效应等影响），"
                "不直接等同于肺气肿、纤维化或实变，具体形态学含义须结合图像判读。"
            ),
            "3. 胸段食管分段口径（短轴内切径 / 等效圆径）：",
            (
                f"  - 上中段（胸段上 2/3）：短轴中位数 {esophagus.upper_mid.inscribed_median_mm:.1f} mm，"
                f"第90百分位数 {esophagus.upper_mid.inscribed_p90_mm:.1f} mm，最大 {esophagus.upper_mid.inscribed_max_mm:.1f} mm"
                f"（等效圆最大 {esophagus.upper_mid.equiv_max_mm:.1f} mm，z={esophagus.upper_mid.max_slice_z}）"
            ),
            (
                f"  - 近膈肌下段（胸段下 1/3）：短轴中位数 {esophagus.lower_third.inscribed_median_mm:.1f} mm，"
                f"第90百分位数 {esophagus.lower_third.inscribed_p90_mm:.1f} mm，最大 {esophagus.lower_third.inscribed_max_mm:.1f} mm"
                f"（等效圆最大 {esophagus.lower_third.equiv_max_mm:.1f} mm，z={esophagus.lower_third.max_slice_z}）"
            ),
        ]
    )


def format_quant_markdown(
    record: CTQuantRecord,
    *,
    qc_image_relpaths: dict[str, str] | None = None,
) -> str:
    """将定量测量清单格式化为面向临床医生展示的 Markdown 表格与可选质控图。"""
    vessels = record.vessels
    lung = record.lung
    esophagus = record.esophagus
    discrepancy_note = vessel_discrepancy_warning(vessels)
    lines = [
        f"- TotalSegmentator 三维分割及原图几何测量，原始序列体素间距为 `{record.spacing_mm[0]:.2f}×{record.spacing_mm[1]:.2f}×{record.spacing_mm[2]:.2f} mm`。",
        "",
        "### 1. 大血管径线与胸段食管口径",
        "| 测量项目 | 核心实测值 | 辅助参考 / 层面 |",
        "| :--- | :--- | :--- |",
        f"| 主肺动脉直径（MPA） | **{vessels.mpa_diameter_3d_mm:.1f} mm**（3D 内切） | 2D 截面 {vessels.mpa_diameter_2d_mm:.1f} mm（z={vessels.slice_z}） |",
        f"| 升主动脉直径（AAo） | **{vessels.aao_diameter_3d_mm:.1f} mm**（3D 内切） | 2D 截面 {vessels.aao_diameter_2d_mm:.1f} mm（z={vessels.slice_z}） |",
        f"| 主肺动脉 / 升主动脉比值（PA/Ao） | **{vessels.pa_ao_ratio_3d:.2f}** | 2D 比值 {vessels.pa_ao_ratio_2d:.2f} |",
        (
            f"| 胸段食管（上中段 2/3） | 中位数 **{esophagus.upper_mid.inscribed_median_mm:.1f} mm** / "
            f"最大 **{esophagus.upper_mid.inscribed_max_mm:.1f} mm** | P90 {esophagus.upper_mid.inscribed_p90_mm:.1f} mm，"
            f"等效圆最大 {esophagus.upper_mid.equiv_max_mm:.1f} mm（z={esophagus.upper_mid.max_slice_z}） |"
        ),
        (
            f"| 胸段食管（近膈肌下 1/3） | 中位数 **{esophagus.lower_third.inscribed_median_mm:.1f} mm** / "
            f"最大 **{esophagus.lower_third.inscribed_max_mm:.1f} mm** | P90 {esophagus.lower_third.inscribed_p90_mm:.1f} mm，"
            f"等效圆最大 {esophagus.lower_third.equiv_max_mm:.1f} mm（z={esophagus.lower_third.max_slice_z}） |"
        ),
    ]
    if discrepancy_note is not None:
        lines.extend(["", f"> 提示：{discrepancy_note}"])
    lines.extend(
        [
            "",
            "### 2. 五肺叶容积与密度统计",
            (
                f"- **全肺总容积**：**{lung.total_volume_ml:.1f} mL**（右肺 {lung.right_volume_ml:.1f} mL，左肺 {lung.left_volume_ml:.1f} mL）；"
                f"**双下叶合计**：**{lung.lower_lobes_volume_ml:.1f} mL**（占全肺 **{lung.lower_lobes_ratio_pct:.1f}%**）"
            ),
            "",
            "| 肺叶 | 容积（mL） | 平均 CT 值（HU） | 低衰减区（<-950 HU） | 高衰减区间（[-700,-200] HU） | 极高衰减区（>-200 HU） |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for item in lung.lobes:
        lines.append(
            f"| {item.lobe_zh} | {item.volume_ml:.1f} | {item.mean_hu:.1f} | "
            f"{item.low_attenuation_pct:.2f}% | {item.high_attenuation_pct:.2f}% | "
            f"{item.very_high_attenuation_pct:.2f}% |"
        )
    lines.append("")
    lines.append(
        "> 注：上述百分比为客观 CT 密度区间统计，受吸气程度、扫描层厚、重建核与坠积效应等影响，不直接等同于肺气肿、纤维化或实变，具体形态学含义须结合图像判读（参考 Fleischner Society 定量 CT 立场原则）。"
    )

    if qc_image_relpaths:
        vessels_rel = qc_image_relpaths.get("vessels")
        esoph_rel = qc_image_relpaths.get("esophagus")
        lobes_rel = qc_image_relpaths.get("lobes")
        if vessels_rel or esoph_rel or lobes_rel:
            lines.extend(["", "### 3. 定量测量层面质控核对图"])
            if vessels_rel:
                lines.append(f"![大血管定量测量质控图]({vessels_rel})")
            if esoph_rel:
                lines.append(f"![胸段食管定量测量质控图]({esoph_rel})")
            if lobes_rel:
                lines.append(f"![五肺叶多平面分割质控图]({lobes_rel})")

    return "\n".join(lines)
