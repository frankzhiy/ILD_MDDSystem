"""3D CT 定量分割测量结果契约与唯一格式化入口。"""

from __future__ import annotations

from pydantic import BaseModel, Field

from tools.ct_input import DicomSeriesInfo
from tools.ct_reader.dicom import CTSeriesInfo


class LungLobeMetrics(BaseModel):
    """单个肺叶的容积与 CT 密度统计。"""

    lobe: str
    lobe_zh: str
    volume_ml: float
    mean_hu: float
    emphysema_pct: float
    high_attenuation_pct: float


class LungMetrics(BaseModel):
    """全肺及各肺叶定量容积与密度汇总。"""

    total_volume_ml: float
    right_volume_ml: float
    left_volume_ml: float
    lower_lobes_volume_ml: float
    lower_lobes_ratio_pct: float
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
    """带测量标注的轴位质控 PNG 文件路径。"""

    vessels_png: str | None = None
    esophagus_png: str | None = None


class CTQuantRecord(BaseModel):
    """单次 TotalSegmentator + 几何测量定量清单记录（默认事实编号 Q1）。"""

    obs_id: str = "Q1"
    series: DicomSeriesInfo | CTSeriesInfo | None = None
    spacing_mm: tuple[float, float, float]
    shape_xyz: tuple[int, int, int]
    lung: LungMetrics
    vessels: VesselMetrics
    esophagus: EsophagusMetrics
    qc_images: CTQuantQCImages = Field(default_factory=CTQuantQCImages)
    cached: bool = False
    elapsed_s: float | None = None


def format_quant_for_prompt(record: CTQuantRecord) -> str:
    """将定量测量清单格式化为供影像科 Agent 与追问助手使用的结构化文本。"""
    v = record.vessels
    l = record.lung
    e = record.esophagus
    lobe_lines = [
        (
            f"  - {item.lobe_zh}（{item.lobe}）: 体积 {item.volume_ml:.1f} mL | "
            f"平均 {item.mean_hu:.1f} HU | 肺气肿(%LAA-950) {item.emphysema_pct:.2f}% | "
            f"非特异性高密度负荷([-700,-200]HU) {item.high_attenuation_pct:.2f}%"
        )
        for item in l.lobes
    ]
    return "\n".join(
        [
            f"[{record.obs_id}] 3D CT 全分辨率定量测量清单（基于 {record.spacing_mm[0]:.2f}×{record.spacing_mm[1]:.2f}×{record.spacing_mm[2]:.2f} mm 原图）",
            "1. 大血管径线（主肺动脉 / 升主动脉，轴位测量层面 z=" + str(v.slice_z) + "）：",
            f"  - 主肺动脉（MPA）最大内切径：3D={v.mpa_diameter_3d_mm:.1f} mm（2D截面={v.mpa_diameter_2d_mm:.1f} mm）",
            f"  - 升主动脉（AAo）最大内切径：3D={v.aao_diameter_3d_mm:.1f} mm（2D截面={v.aao_diameter_2d_mm:.1f} mm）",
            f"  - PA/Ao 比值：3D={v.pa_ao_ratio_3d:.2f}（2D={v.pa_ao_ratio_2d:.2f}）",
            "2. 五肺叶容积与密度统计：",
            (
                f"  - 全肺总容积：{l.total_volume_ml:.1f} mL（右肺 {l.right_volume_ml:.1f} mL，"
                f"左肺 {l.left_volume_ml:.1f} mL）；双下叶合计 {l.lower_lobes_volume_ml:.1f} mL"
                f"（占全肺 {l.lower_lobes_ratio_pct:.1f}%）"
            ),
            *lobe_lines,
            "  - 注：[-700,-200]HU 高密度占比为非特异性高密度负荷，不能单独区分纤维化、磨玻璃影、渗出或坠积效应；肺气肿按 <-950 HU (%LAA-950) 统计。",
            "3. 胸段食管分段口径（短轴内切径 / 等效圆径）：",
            (
                f"  - 上中段（胸段上 2/3）：短轴中位数 {e.upper_mid.inscribed_median_mm:.1f} mm，"
                f"P90 {e.upper_mid.inscribed_p90_mm:.1f} mm，最大 {e.upper_mid.inscribed_max_mm:.1f} mm"
                f"（等效圆最大 {e.upper_mid.equiv_max_mm:.1f} mm，z={e.upper_mid.max_slice_z}）"
            ),
            (
                f"  - 近膈肌下段（胸段下 1/3）：短轴中位数 {e.lower_third.inscribed_median_mm:.1f} mm，"
                f"P90 {e.lower_third.inscribed_p90_mm:.1f} mm，最大 {e.lower_third.inscribed_max_mm:.1f} mm"
                f"（等效圆最大 {e.lower_third.equiv_max_mm:.1f} mm，z={e.lower_third.max_slice_z}）"
            ),
        ]
    )


def format_quant_markdown(
    record: CTQuantRecord,
    *,
    qc_image_relpaths: dict[str, str] | None = None,
) -> str:
    """将定量测量清单格式化为面向临床医生展示的 Markdown 表格与可选质控图。"""
    v = record.vessels
    l = record.lung
    e = record.esophagus
    lines = [
        f"- **定量测量来源**：TotalSegmentator 3D 分割 + 原图几何测量（编号 `{record.obs_id}`，体素 `{record.spacing_mm[0]:.2f}×{record.spacing_mm[1]:.2f}×{record.spacing_mm[2]:.2f} mm`）",
        "",
        "### 1. 大血管径线与胸段食管口径",
        "| 测量项目 | 核心实测值 | 辅助参考 / 层面 |",
        "| :--- | :--- | :--- |",
        f"| 主肺动脉直径（MPA） | **{v.mpa_diameter_3d_mm:.1f} mm**（3D 内切） | 2D 截面 {v.mpa_diameter_2d_mm:.1f} mm（z={v.slice_z}） |",
        f"| 升主动脉直径（AAo） | **{v.aao_diameter_3d_mm:.1f} mm**（3D 内切） | 2D 截面 {v.aao_diameter_2d_mm:.1f} mm（z={v.slice_z}） |",
        f"| 主肺动脉 / 升主动脉比值（PA/Ao） | **{v.pa_ao_ratio_3d:.2f}** | 2D 比值 {v.pa_ao_ratio_2d:.2f} |",
        (
            f"| 胸段食管（上中段 2/3） | 中位数 **{e.upper_mid.inscribed_median_mm:.1f} mm** / "
            f"最大 **{e.upper_mid.inscribed_max_mm:.1f} mm** | P90 {e.upper_mid.inscribed_p90_mm:.1f} mm，"
            f"等效圆最大 {e.upper_mid.equiv_max_mm:.1f} mm（z={e.upper_mid.max_slice_z}） |"
        ),
        (
            f"| 胸段食管（近膈肌下 1/3） | 中位数 **{e.lower_third.inscribed_median_mm:.1f} mm** / "
            f"最大 **{e.lower_third.inscribed_max_mm:.1f} mm** | P90 {e.lower_third.inscribed_p90_mm:.1f} mm，"
            f"等效圆最大 {e.lower_third.equiv_max_mm:.1f} mm（z={e.lower_third.max_slice_z}） |"
        ),
        "",
        "### 2. 五肺叶容积与密度统计",
        (
            f"- **全肺总容积**：**{l.total_volume_ml:.1f} mL**（右肺 {l.right_volume_ml:.1f} mL，左肺 {l.left_volume_ml:.1f} mL）；"
            f"**双下叶合计**：**{l.lower_lobes_volume_ml:.1f} mL**（占全肺 **{l.lower_lobes_ratio_pct:.1f}%**）"
        ),
        "",
        "| 肺叶 | 容积（mL） | 平均 CT 值（HU） | 肺气肿占比（%LAA-950） | 高密度负荷（[-700,-200] HU） |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for item in l.lobes:
        lines.append(
            f"| {item.lobe_zh} | {item.volume_ml:.1f} | {item.mean_hu:.1f} | "
            f"{item.emphysema_pct:.2f}% | {item.high_attenuation_pct:.2f}% |"
        )
    lines.append("")
    lines.append(
        "> 注：高密度负荷为 `[-700, -200] HU` 非特异性密度统计，不单独区分纤维化、磨玻璃影、渗出或坠积效应。"
    )

    if qc_image_relpaths:
        vessels_rel = qc_image_relpaths.get("vessels")
        esoph_rel = qc_image_relpaths.get("esophagus")
        if vessels_rel or esoph_rel:
            lines.extend(["", "### 3. 定量测量层面质控核对图"])
            if vessels_rel:
                lines.append(f"![大血管定量测量质控图]({vessels_rel})")
            if esoph_rel:
                lines.append(f"![胸段食管定量测量质控图]({esoph_rel})")

    return "\n".join(lines)
