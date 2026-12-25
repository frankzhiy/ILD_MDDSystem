"""影像模式候选、报告末端的客观所见及供医生审阅的 HRCT 结构化记录。"""

from __future__ import annotations

import re
from collections.abc import Collection, Sequence
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from schemas.case_views import CaseId

CT_OBSERVATION_ID = re.compile(r"CT[1-9]\d*")
FindingStatus = Literal["present", "absent", "not_reported", "unassessable"]
SubfieldYesNo = Literal["yes", "no", "not_specified"]
SubpleuralSparingStatus = Literal["yes", "no", "not_specified", "unassessable"]
CTView = Literal["吸气相", "呼气相", "仰卧位", "俯卧位"]
ScanPhaseAnnotation = Literal[
    "not_provided", "not_annotated", "suspected", "annotated_present", "reviewed", "limited",
]
InspiratoryQuality = Literal["excellent", "good", "poor", "not_specified", "unassessable"]

CraniocaudalDistribution = Literal[
    "upper_predominant",
    "mid_predominant",
    "lower_predominant",
    "craniocaudal_gradient",
    "diffuse_no_predominance",
    "other",
    "not_specified",
    "unassessable",
]
SymmetryStatus = Literal[
    "symmetric",
    "asymmetric_left",
    "asymmetric_right",
    "asymmetric_unspecified",
    "not_specified",
    "unassessable",
]
AxialDistribution = Literal[
    "subpleural_predominant",
    "peribronchovascular_predominant",
    "diffuse_random",
    "mixed",
    "other",
    "not_specified",
    "unassessable",
]

HRCTPattern = Literal[
    "UIP型",
    "可能UIP型",
    "NSIP型",
    "BIP型",
    "OP型",
    "DAD型",
    "PPFE型",
    "LIP型",
    "RB-ILD/AMP型",
    "结节病模式",
    "LAM模式",
    "LCH模式",
    "混合型",
]

HRCTSignKey = Literal[
    "craniocaudal",
    "symmetry",
    "axial",
    "subpleural_sparing",
    "reticulation",
    "traction_bronchiectasis",
    "honeycombing",
    "architectural_distortion",
    "lobar_volume_loss",
    "ggo",
    "consolidation",
    "nodules",
    "mosaic_attenuation",
    "air_trapping",
    "three_density_sign",
    "cysts",
    "emphysema_bullae",
    "lymphadenopathy",
    "pleural_effusion",
    "pleural_thickening",
    "pleural_calcification",
    "pulmonary_artery",
    "esophagus",
]


def _clear_nonapplicable_subfields(
    model: BaseModel,
    status: FindingStatus,
    field_names: Sequence[str],
) -> None:
    if status == "present":
        return
    for name in field_names:
        val = getattr(model, name)
        if isinstance(val, list):
            if val:
                setattr(model, name, [])
        elif val is not None:
            setattr(model, name, None)


def _normalize_unassessable_reason(
    model: BaseModel,
    status: str,
    finding_label: str,
) -> None:
    reason = getattr(model, "unassessable_reason", None)
    has_reason = bool(reason and str(reason).strip())
    if status == "unassessable":
        if not has_reason:
            raise ValueError(
                f"{finding_label} 状态为 'unassessable' 时必须填写 unassessable_reason"
            )
    elif has_reason:
        setattr(model, "unassessable_reason", None)


class HRCTScanInfo(BaseModel):
    """患者基础锚点与扫描技术参数（由代码从输入锚点与 DICOM 确定性填充，不交由 LLM 生成）。"""

    case_id: CaseId = Field(description="病例标识。")
    sex: str | None = Field(default=None, description="性别锚点。")
    age: str | None = Field(default=None, description="年龄锚点。")
    exam_date: str | None = Field(default=None, description="检查日期。")
    device: str | None = Field(default=None, description="扫描设备厂商与型号。")
    detector_rows: str | None = Field(default=None, description="CT 排数（若 DICOM 未提供则为空）。")
    position_and_technique: str = Field(
        default="未提供",
        description="扫描体位与重建算法/序列摘要。",
    )
    slice_thickness_mm: float | None = Field(default=None, description="层厚（mm）。")
    slice_spacing_mm: float | None = Field(default=None, description="实际层间距（mm）。")
    reconstruction_kernel: str | None = Field(default=None, description="重建核与核分类。")
    inspiratory_phase: ScanPhaseAnnotation = Field(default="not_annotated", description="吸气相序列标注与实际调阅情况。")
    supine_scan: ScanPhaseAnnotation = Field(default="not_annotated", description="仰卧位序列标注与实际调阅情况。")
    expiratory_phase: ScanPhaseAnnotation = Field(
        default="not_annotated",
        description="呼气相序列标注与实际调阅情况。未标注不能判定未采集。",
    )
    prone_scan: ScanPhaseAnnotation = Field(
        default="not_annotated",
        description="俯卧位序列标注与实际调阅情况。未标注不能判定未采集。",
    )


class LesionDistribution(BaseModel):
    """病变分布与定位。"""

    craniocaudal: CraniocaudalDistribution = Field(
        description="上下轴分布（头-足方向）：上叶为主 / 中肺野为主 / 下叶为主 / 梯度优势 / 弥漫分布 / 其他 / 未明确 / 受限无法评估。"
    )
    craniocaudal_other: str | None = Field(
        default=None,
        description="仅当 craniocaudal='other' 时填写具体分布说明，其余情况留空。",
    )
    symmetry: SymmetryStatus = Field(
        description="左右对称性：基本对称 / 不对称左肺 / 不对称右肺 / 不对称未明示侧别 / 未明确 / 受限无法评估。"
    )
    axial: AxialDistribution = Field(
        description="轴向分布（胸膜至肺门方向）：胸膜下为主 / 支气管血管周围为主 / 弥漫随机 / 混合分布 / 其他 / 未明确 / 受限无法评估。"
    )
    axial_other: str | None = Field(
        default=None,
        description="仅当 axial='other' 时填写具体轴向分布说明，其余情况留空。",
    )
    subpleural_sparing: SubpleuralSparingStatus = Field(
        description="胸膜下豁免：yes（胸膜下区相对正常）/ no（胸膜下区受累）/ not_specified（未明确）/ unassessable（受限无法评估）。"
    )
    unassessable_reason: str | None = Field(
        default=None,
        description="仅当上述四项中任一项为 'unassessable' 时必填受限原因，其余情况必须留空。",
    )
    supporting_fact_ids: list[str] = Field(
        default_factory=list,
        description="支撑分布评估的真实观察或定量编号列表。",
    )

    @model_validator(mode="after")
    def _validate_other_and_unassessable(self) -> LesionDistribution:
        if self.craniocaudal == "other":
            if not (self.craniocaudal_other and self.craniocaudal_other.strip()):
                raise ValueError("craniocaudal 为 'other' 时必须填写 craniocaudal_other")
        elif self.craniocaudal_other:
            self.craniocaudal_other = None

        if self.axial == "other":
            if not (self.axial_other and self.axial_other.strip()):
                raise ValueError("axial 为 'other' 时必须填写 axial_other")
        elif self.axial_other:
            self.axial_other = None

        has_unassessable = "unassessable" in (
            self.craniocaudal,
            self.symmetry,
            self.axial,
            self.subpleural_sparing,
        )
        _normalize_unassessable_reason(
            self,
            "unassessable" if has_unassessable else "assessed",
            "病变分布与定位",
        )
        return self


class ReticulationFinding(BaseModel):
    """网状影（Reticulation）。"""

    status: FindingStatus = Field(description="存在状态：present / absent / not_reported / unassessable。")
    reticulation_type: Literal["fine", "coarse", "mixed", "not_specified"] | None = Field(
        default=None,
        description="仅 status='present' 时填写：fine（细网状）/ coarse（粗网状）/ mixed（混合）/ not_specified（未细化）。",
    )
    distribution: list[Literal["subpleural", "peribronchovascular", "diffuse"]] = Field(
        default_factory=list,
        description="仅 status='present' 时填写分布部位（可多选）。",
    )
    unassessable_reason: str | None = Field(
        default=None,
        description="仅 status='unassessable' 时必填受限原因，其余情况必须留空。",
    )
    supporting_fact_ids: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_subfields(self) -> ReticulationFinding:
        _clear_nonapplicable_subfields(self, self.status, ("reticulation_type", "distribution"))
        _normalize_unassessable_reason(self, self.status, "网状影")
        return self


class TractionBronchiectasisFinding(BaseModel):
    """牵拉性支气管扩张/细支气管扩张。"""

    status: FindingStatus = Field(description="存在状态：present / absent / not_reported / unassessable。")
    severity: Literal["mild", "moderate", "severe", "not_specified"] | None = Field(
        default=None,
        description="仅 status='present' 时填写程度：mild / moderate / severe / not_specified（未细化）。",
    )
    distribution: list[
        Literal["peripheral", "focal", "diffuse", "with_bronchial_distortion"]
    ] = Field(
        default_factory=list,
        description="仅 status='present' 时填写分布及伴随支气管扭曲情况。",
    )
    unassessable_reason: str | None = Field(
        default=None,
        description="仅 status='unassessable' 时必填受限原因，其余情况必须留空。",
    )
    supporting_fact_ids: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_subfields(self) -> TractionBronchiectasisFinding:
        _clear_nonapplicable_subfields(self, self.status, ("severity", "distribution"))
        _normalize_unassessable_reason(self, self.status, "牵拉性支气管扩张")
        return self


class HoneycombingFinding(BaseModel):
    """蜂窝样改变（Honeycombing）。"""

    status: FindingStatus = Field(description="存在状态：present / absent / not_reported / unassessable。")
    morphology: Literal[
        "clustered_2_3_layers", "multilayer_ge_3_layers", "not_specified"
    ] | None = Field(
        default=None,
        description="仅 status='present' 时填写形态：簇状囊腔（2-3层）/ 多层囊腔（≥3层）/ not_specified（未细化）。",
    )
    wall: Literal["thick_ge_1mm", "thin", "not_specified"] | None = Field(
        default=None,
        description="仅 status='present' 时填写囊壁特征：清晰厚壁（≥1 mm）/ 薄壁 / not_specified（未细化）。",
    )
    distribution: list[
        Literal["subpleural", "peribronchovascular", "basal", "upper", "mid", "diffuse"]
    ] = Field(
        default_factory=list,
        description="仅 status='present' 时填写分布位置。",
    )
    size: Literal["uniform_3_10mm", "variable", "not_specified"] | None = Field(
        default=None,
        description="仅 status='present' 时填写大小：一致（3-10 mm）/ 大小不一 / not_specified（未细化）。",
    )
    unassessable_reason: str | None = Field(
        default=None,
        description="仅 status='unassessable' 时必填受限原因，其余情况必须留空。",
    )
    supporting_fact_ids: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_subfields(self) -> HoneycombingFinding:
        _clear_nonapplicable_subfields(
            self, self.status, ("morphology", "wall", "distribution", "size")
        )
        _normalize_unassessable_reason(self, self.status, "蜂窝样改变")
        return self


class ArchitecturalDistortionFinding(BaseModel):
    """结构扭曲（Architectural distortion）。"""

    status: FindingStatus = Field(description="存在状态：present / absent / not_reported / unassessable。")
    manifestations: list[
        Literal[
            "fissure_displacement",
            "fissure_traction",
            "hilar_displacement",
            "bronchovascular_crowding",
        ]
    ] = Field(
        default_factory=list,
        description="仅 status='present' 时填写表现形式。",
    )
    severity: Literal["mild", "moderate", "severe", "not_specified"] | None = Field(
        default=None,
        description="仅 status='present' 时填写程度。",
    )
    unassessable_reason: str | None = Field(
        default=None,
        description="仅 status='unassessable' 时必填受限原因，其余情况必须留空。",
    )
    supporting_fact_ids: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_subfields(self) -> ArchitecturalDistortionFinding:
        _clear_nonapplicable_subfields(self, self.status, ("manifestations", "severity"))
        _normalize_unassessable_reason(self, self.status, "结构扭曲")
        return self


class LobarVolumeLossFinding(BaseModel):
    """肺叶体积缩小。"""

    status: FindingStatus = Field(description="存在状态：present / absent / not_reported / unassessable。")
    laterality: Literal["left", "right", "bilateral", "not_specified"] | None = Field(
        default=None,
        description="仅 status='present' 时填写累及侧别：left / right / bilateral / not_specified（未细化）。",
    )
    unassessable_reason: str | None = Field(
        default=None,
        description="仅 status='unassessable' 时必填受限原因，其余情况必须留空。",
    )
    supporting_fact_ids: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_subfields(self) -> LobarVolumeLossFinding:
        _clear_nonapplicable_subfields(self, self.status, ("laterality",))
        _normalize_unassessable_reason(self, self.status, "肺叶体积缩小")
        return self


class FibrosisFindings(BaseModel):
    """（1）纤维化相关征象。"""

    reticulation: ReticulationFinding
    traction_bronchiectasis: TractionBronchiectasisFinding
    honeycombing: HoneycombingFinding
    architectural_distortion: ArchitecturalDistortionFinding
    lobar_volume_loss: LobarVolumeLossFinding


class GGOFinding(BaseModel):
    """磨玻璃影（Ground-glass opacity, GGO）。"""

    status: FindingStatus = Field(description="存在状态：present / absent / not_reported / unassessable。")
    density: Literal["faint", "dense", "not_specified"] | None = Field(
        default=None,
        description="仅 status='present' 时填写密度：faint（淡薄）/ dense（致密）/ not_specified（未细化）。",
    )
    margin: Literal["well_defined", "ill_defined", "not_specified"] | None = Field(
        default=None,
        description="仅 status='present' 时填写边界：well_defined（清晰）/ ill_defined（模糊）/ not_specified（未细化）。",
    )
    distribution: list[Literal["diffuse", "geographic", "centrilobular"]] = Field(
        default_factory=list,
        description="仅 status='present' 时填写分布。",
    )
    with_fine_reticulation: SubfieldYesNo | None = Field(
        default=None,
        description="仅 status='present' 时填写是否合并细网状影：yes / no / not_specified。",
    )
    unassessable_reason: str | None = Field(
        default=None,
        description="仅 status='unassessable' 时必填受限原因，其余情况必须留空。",
    )
    supporting_fact_ids: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_subfields(self) -> GGOFinding:
        _clear_nonapplicable_subfields(
            self, self.status, ("density", "margin", "distribution", "with_fine_reticulation")
        )
        _normalize_unassessable_reason(self, self.status, "磨玻璃影")
        return self


class ConsolidationFinding(BaseModel):
    """实变（Consolidation）。"""

    status: FindingStatus = Field(description="存在状态：present / absent / not_reported / unassessable。")
    morphology: list[Literal["patchy", "nodular", "mass_like", "reversed_halo"]] = Field(
        default_factory=list,
        description="仅 status='present' 时填写形态（斑片状/结节状/团块状/反晕征）。",
    )
    distribution: list[Literal["subpleural", "peribronchovascular", "random"]] = Field(
        default_factory=list,
        description="仅 status='present' 时填写分布。",
    )
    air_bronchogram: SubfieldYesNo | None = Field(
        default=None,
        description="仅 status='present' 时填写是否含空气支气管征：yes / no / not_specified。",
    )
    unassessable_reason: str | None = Field(
        default=None,
        description="仅 status='unassessable' 时必填受限原因，其余情况必须留空。",
    )
    supporting_fact_ids: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_subfields(self) -> ConsolidationFinding:
        _clear_nonapplicable_subfields(
            self, self.status, ("morphology", "distribution", "air_bronchogram")
        )
        _normalize_unassessable_reason(self, self.status, "实变")
        return self


class NodulesFinding(BaseModel):
    """结节影。"""

    status: FindingStatus = Field(description="存在状态：present / absent / not_reported / unassessable。")
    distribution: list[
        Literal["centrilobular", "perilymphatic_subpleural", "random"]
    ] = Field(
        default_factory=list,
        description="仅 status='present' 时填写结节分布。",
    )
    morphology: list[Literal["ground_glass", "solid", "tree_in_bud"]] = Field(
        default_factory=list,
        description="仅 status='present' 时填写结节形态。",
    )
    unassessable_reason: str | None = Field(
        default=None,
        description="仅 status='unassessable' 时必填受限原因，其余情况必须留空。",
    )
    supporting_fact_ids: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_subfields(self) -> NodulesFinding:
        _clear_nonapplicable_subfields(self, self.status, ("distribution", "morphology"))
        _normalize_unassessable_reason(self, self.status, "结节影")
        return self


class InfiltrativeActiveFindings(BaseModel):
    """（2）浸润/活动性病变征象。"""

    ggo: GGOFinding
    consolidation: ConsolidationFinding
    nodules: NodulesFinding


class MosaicAttenuationFinding(BaseModel):
    """马赛克灌注（Mosaic attenuation）。"""

    status: FindingStatus = Field(description="存在状态：present / absent / not_reported / unassessable。")
    mosaic_type: Literal["vascular", "air_trapping", "not_specified"] | None = Field(
        default=None,
        description="仅 status='present' 时填写类型：血管性 / 空气潴留性 / not_specified（未细化）。",
    )
    distribution: list[Literal["diffuse", "patchy", "lobular"]] = Field(
        default_factory=list,
        description="仅 status='present' 时填写分布。",
    )
    unassessable_reason: str | None = Field(
        default=None,
        description="仅 status='unassessable' 时必填受限原因，其余情况必须留空。",
    )
    supporting_fact_ids: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_subfields(self) -> MosaicAttenuationFinding:
        _clear_nonapplicable_subfields(self, self.status, ("mosaic_type", "distribution"))
        _normalize_unassessable_reason(self, self.status, "马赛克灌注")
        return self


class AirTrappingFinding(BaseModel):
    """空气潴留（Air trapping）。"""

    status: FindingStatus = Field(description="存在状态：present / absent / not_reported / unassessable。")
    expiratory_confirmed: SubfieldYesNo | None = Field(
        default=None,
        description="仅 status='present' 时填写是否经呼气相确认：yes / no / not_specified。",
    )
    severity: Literal[
        "mild_lt_25pct", "moderate_25_50pct", "severe_gt_50pct", "not_specified"
    ] | None = Field(
        default=None,
        description="仅 status='present' 时填写程度。",
    )
    unassessable_reason: str | None = Field(
        default=None,
        description="仅 status='unassessable' 时必填受限原因，其余情况必须留空。",
    )
    supporting_fact_ids: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_subfields(self) -> AirTrappingFinding:
        _clear_nonapplicable_subfields(self, self.status, ("expiratory_confirmed", "severity"))
        _normalize_unassessable_reason(self, self.status, "空气潴留")
        return self


class ThreeDensitySignFinding(BaseModel):
    """三密度征（Three-density sign）。"""

    status: FindingStatus = Field(description="存在状态：present / absent / not_reported / unassessable。")
    unassessable_reason: str | None = Field(
        default=None,
        description="仅 status='unassessable' 时必填受限原因，其余情况必须留空。",
    )
    supporting_fact_ids: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_reason(self) -> ThreeDensitySignFinding:
        _normalize_unassessable_reason(self, self.status, "三密度征")
        return self


class SmallAirwayFindings(BaseModel):
    """（3）小气道与空气潴留征象。"""

    mosaic_attenuation: MosaicAttenuationFinding
    air_trapping: AirTrappingFinding
    three_density_sign: ThreeDensitySignFinding


class CystsFinding(BaseModel):
    """囊肿（Cysts）。"""

    status: FindingStatus = Field(description="存在状态：present / absent / not_reported / unassessable。")
    shape: Literal["round", "irregular", "not_specified"] | None = Field(
        default=None,
        description="仅 status='present' 时填写形态。",
    )
    wall: Literal["thin_le_2mm", "thick", "not_specified"] | None = Field(
        default=None,
        description="仅 status='present' 时填写囊壁特征。",
    )
    distribution: list[
        Literal["diffuse", "random", "subpleural_peribronchovascular", "upper_predominant"]
    ] = Field(
        default_factory=list,
        description="仅 status='present' 时填写分布。",
    )
    size: Literal["uniform_2_10mm", "variable", "not_specified"] | None = Field(
        default=None,
        description="仅 status='present' 时填写大小。",
    )
    unassessable_reason: str | None = Field(
        default=None,
        description="仅 status='unassessable' 时必填受限原因，其余情况必须留空。",
    )
    supporting_fact_ids: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_subfields(self) -> CystsFinding:
        _clear_nonapplicable_subfields(
            self, self.status, ("shape", "wall", "distribution", "size")
        )
        _normalize_unassessable_reason(self, self.status, "囊肿")
        return self


class EmphysemaBullaeFinding(BaseModel):
    """肺气肿/肺大疱。"""

    status: FindingStatus = Field(description="存在状态：present / absent / not_reported / unassessable。")
    emphysema_types: list[
        Literal["centrilobular", "paraseptal", "panlobular"]
    ] = Field(
        default_factory=list,
        description="仅 status='present' 时填写肺气肿类型。",
    )
    distribution: list[Literal["upper_predominant", "diffuse"]] = Field(
        default_factory=list,
        description="仅 status='present' 时填写分布。",
    )
    unassessable_reason: str | None = Field(
        default=None,
        description="仅 status='unassessable' 时必填受限原因，其余情况必须留空。",
    )
    supporting_fact_ids: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_subfields(self) -> EmphysemaBullaeFinding:
        _clear_nonapplicable_subfields(self, self.status, ("emphysema_types", "distribution"))
        _normalize_unassessable_reason(self, self.status, "肺气肿/肺大疱")
        return self


class CysticEmphysemaFindings(BaseModel):
    """（4）囊性/空洞性病变。"""

    cysts: CystsFinding
    emphysema_bullae: EmphysemaBullaeFinding


class LymphadenopathyFinding(BaseModel):
    """淋巴结肿大。"""

    status: FindingStatus = Field(description="存在状态：present / absent / not_reported / unassessable。")
    locations: list[Literal["unilateral_hilar", "bilateral_hilar", "mediastinal"]] = Field(
        default_factory=list,
        description="仅 status='present' 时填写肿大部位。",
    )
    unassessable_reason: str | None = Field(
        default=None,
        description="仅 status='unassessable' 时必填受限原因，其余情况必须留空。",
    )
    supporting_fact_ids: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_subfields(self) -> LymphadenopathyFinding:
        _clear_nonapplicable_subfields(self, self.status, ("locations",))
        _normalize_unassessable_reason(self, self.status, "淋巴结肿大")
        return self


class PleuralEffusionFinding(BaseModel):
    """胸腔积液。"""

    status: FindingStatus = Field(description="存在状态：present / absent / not_reported / unassessable。")
    amount: Literal["small", "moderate", "large", "not_specified"] | None = Field(
        default=None,
        description="仅 status='present' 时填写积液量。",
    )
    unassessable_reason: str | None = Field(
        default=None,
        description="仅 status='unassessable' 时必填受限原因，其余情况必须留空。",
    )
    supporting_fact_ids: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_subfields(self) -> PleuralEffusionFinding:
        _clear_nonapplicable_subfields(self, self.status, ("amount",))
        _normalize_unassessable_reason(self, self.status, "胸腔积液")
        return self


class PleuralThickeningFinding(BaseModel):
    """胸膜增厚。"""

    status: FindingStatus = Field(description="存在状态：present / absent / not_reported / unassessable。")
    extent: Literal["focal", "diffuse", "not_specified"] | None = Field(
        default=None,
        description="仅 status='present' 时填写范围：局灶 / 弥漫 / not_specified（未细化）。",
    )
    unassessable_reason: str | None = Field(
        default=None,
        description="仅 status='unassessable' 时必填受限原因，其余情况必须留空。",
    )
    supporting_fact_ids: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_subfields(self) -> PleuralThickeningFinding:
        _clear_nonapplicable_subfields(self, self.status, ("extent",))
        _normalize_unassessable_reason(self, self.status, "胸膜增厚")
        return self


class PleuralCalcificationFinding(BaseModel):
    """胸膜钙化。"""

    status: FindingStatus = Field(description="存在状态：present / absent / not_reported / unassessable。")
    unassessable_reason: str | None = Field(
        default=None,
        description="仅 status='unassessable' 时必填受限原因，其余情况必须留空。",
    )
    supporting_fact_ids: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_reason(self) -> PleuralCalcificationFinding:
        _normalize_unassessable_reason(self, self.status, "胸膜钙化")
        return self


class PulmonaryArteryFinding(BaseModel):
    """肺动脉直径与 PA/Ao 比值评估（提供 Q1 时代码仅直填客观实测备注，最终状态由影像科综合判断）。"""

    mpa_enlarged: FindingStatus = Field(
        description="主肺动脉直径增宽：present / absent / not_reported / unassessable（由影像科结合 2D/3D 数值、性别、层厚与图像综合判断）。"
    )
    mpa_measured_note: str | None = Field(
        default=None,
        description="主肺动脉实测径线及说明（由代码从 Q1 客观直填，含 2D/3D 差异提醒）。",
    )
    pa_ao_ratio_enlarged: FindingStatus = Field(
        description="肺动脉/主动脉比值增宽：present / absent / not_reported / unassessable（由影像科结合 2D/3D 数值、层厚与图像综合判断）。"
    )
    pa_ao_measured_note: str | None = Field(
        default=None,
        description="PA/Ao 比值实测及说明（由代码从 Q1 客观直填）。",
    )
    unassessable_reason: str | None = Field(
        default=None,
        description="仅当 mpa_enlarged 或 pa_ao_ratio_enlarged 为 'unassessable' 时必填受限原因，其余情况必须留空。",
    )
    supporting_fact_ids: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_reason(self) -> PulmonaryArteryFinding:
        has_unassessable = "unassessable" in (
            self.mpa_enlarged,
            self.pa_ao_ratio_enlarged,
        )
        _normalize_unassessable_reason(
            self,
            "unassessable" if has_unassessable else "assessed",
            "肺动脉径线",
        )
        return self


class EsophagusFinding(BaseModel):
    """食管形态与扩张评估。"""

    status: Literal["normal", "not_reported", "dilated", "unassessable"] = Field(
        description="食管状态：normal（明确无异常）/ not_reported（未见报告）/ dilated（扩张）/ unassessable（受限无法评估）。"
    )
    note: str | None = Field(
        default=None,
        description="食管口径或扩张表现补充说明。",
    )
    unassessable_reason: str | None = Field(
        default=None,
        description="仅 status='unassessable' 时必填受限原因，其余情况必须留空。",
    )
    supporting_fact_ids: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_reason(self) -> EsophagusFinding:
        _normalize_unassessable_reason(self, self.status, "食管")
        return self


class OtherThoracicFindings(BaseModel):
    """（5）其他相关征象。"""

    lymphadenopathy: LymphadenopathyFinding
    pleural_effusion: PleuralEffusionFinding
    pleural_thickening: PleuralThickeningFinding
    pleural_calcification: PleuralCalcificationFinding
    pulmonary_artery: PulmonaryArteryFinding
    esophagus: EsophagusFinding


_NonBlank = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


def _check_components(pattern: HRCTPattern | None, components: list[HRCTPattern]) -> None:
    if pattern != "混合型":
        if components:
            raise ValueError("仅混合型可包含组成模式")
        return
    if len(components) < 2 or len(set(components)) != len(components):
        raise ValueError("混合型须包含至少两个互不重复的基础模式")
    if "混合型" in components:
        raise ValueError("混合成分不得包含混合型")


class PatternCandidate(BaseModel):
    """初评一次署名的完整形态候选。顺序即初始排序，标识由程序分配。"""

    model_config = ConfigDict(extra="forbid")
    pattern: HRCTPattern = Field(description="本次 CT 直接支持的一种标准影像模式。无可支持模式时不列候选。")
    components: list[HRCTPattern] = Field(default_factory=list, description="仅混合型填写全部共同存在的基础模式。")
    supporting_fact_ids: list[_NonBlank] = Field(min_length=1, description="支持该解释的有效图像观察及必要测量编号。")
    opposing_fact_ids: list[_NonBlank] = Field(default_factory=list, description="与该解释相悖的观察或测量编号。")
    rationale: _NonBlank = Field(description="联系分布、形态和反证说明排序依据。混合型逐一说明成分及并存依据。")
    limitations: list[_NonBlank] = Field(default_factory=list, description="影响判断的成像条件、缺失信息和矛盾。")
    reconsider_if: _NonBlank = Field(description="哪些可核实的事实会削弱这一解释或改变排序。")

    @property
    def label(self) -> str:
        return "混合型（" + " + ".join(self.components) + "）" if self.components else self.pattern

    @model_validator(mode="after")
    def _validate_candidate(self) -> PatternCandidate:
        _check_components(self.pattern, self.components)
        if not any(CT_OBSERVATION_ID.fullmatch(fid) for fid in self.supporting_fact_ids):
            raise ValueError("模式候选须有直接图像观察依据，定量值不能单独判型")
        for refs in (self.supporting_fact_ids, self.opposing_fact_ids):
            if len(refs) != len(set(refs)):
                raise ValueError("同一栏内的影像依据编号不得重复")
        return self


def validate_pattern_candidates(
    candidates: Sequence[PatternCandidate], allowed_ids: Collection[str] | None = None,
) -> None:
    """排序只容纳实际提名的候选。混合型内部顺序变化仍是同一解释。"""
    if len(candidates) > 3:
        raise ValueError("独立初评最多提出三个影像模式候选")
    seen = set()
    for item in candidates:
        key = (item.pattern, frozenset(item.components))
        if key in seen:
            raise ValueError("影像模式候选不得重复")
        seen.add(key)
        if allowed_ids is not None:
            unknown = set(item.supporting_fact_ids + item.opposing_fact_ids).difference(allowed_ids)
            if unknown:
                raise ValueError(f"影像候选引用了不可用的观察或测量编号：{sorted(unknown)}")


class HRCTPatternSynthesis(BaseModel):
    """报告只投影最终选择的一个模式。未确定时保留空值。"""

    model_config = ConfigDict(extra="forbid")
    primary_pattern: HRCTPattern | None
    primary_mixed_components: list[HRCTPattern] = Field(default_factory=list)
    supporting_fact_ids: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_pattern(self) -> HRCTPatternSynthesis:
        _check_components(self.primary_pattern, self.primary_mixed_components)
        if self.primary_pattern is None and self.supporting_fact_ids:
            raise ValueError("未定模式不得附加已采纳模式的证据")
        return self

    @classmethod
    def from_candidate(cls, candidate: PatternCandidate | None, final_fact_ids: list[str] | None = None) -> HRCTPatternSynthesis:
        if candidate is None:
            return cls(primary_pattern=None)
        return cls(
            primary_pattern=candidate.pattern,
            primary_mixed_components=candidate.components,
            # 单科独立出表取初评。会诊按本版实际选用的图像依据，不恢复已撤回的旧引用。
            supporting_fact_ids=candidate.supporting_fact_ids if final_fact_ids is None else [
                fid for fid in final_fact_ids if CT_OBSERVATION_ID.fullmatch(fid) or fid == "Q1"
            ],
        )


class ObservationClarification(BaseModel):
    """影像科核对所见后，可直接引用的事实与尚未显示的细节。"""

    finding_number: str = Field(description="对照表中需收窄的所见编号。")
    unspecified: str = Field(min_length=1, description="原句当作实见、原始观察却未说明的关键细节。")
    observed: str = Field(min_length=1, description="原始观察直接记载的事实，简短中文，省去编号及解释。保留有依据的部位与特征。")


class HRCTReadingAssessment(BaseModel):
    """报告末端仅回填客观观察，模式由程序写入。"""

    model_config = ConfigDict(extra="forbid")

    inspiratory_quality: InspiratoryQuality = Field(
        description="吸气相质量：excellent（优）/ good（良）/ poor（差，存在运动伪影或剂量不足）/ not_specified（未明确）/ unassessable（受限无法评估）。"
    )
    inspiratory_quality_note: str = Field(
        default="",
        description="吸气质量及伪影/受限补充说明；当 inspiratory_quality='unassessable' 时必须填写原因。",
    )
    distribution: LesionDistribution
    fibrosis: FibrosisFindings
    infiltrative_active: InfiltrativeActiveFindings
    small_airway: SmallAirwayFindings
    cystic_emphysema: CysticEmphysemaFindings
    other_findings: OtherThoracicFindings
    clarifications: list[ObservationClarification] = Field(
        default_factory=list, description="仅列原意见中将推断写成实见的观察。区分征象本身与其位置、相互关系、累及范围和时间变化。"
    )

    @property
    def unreported_attributes(self) -> dict[str, list[str]]:
        """只列已观察征象中未明确的属性。保留原始阅片记录的可见范围。"""
        groups = (self.fibrosis, self.infiltrative_active, self.small_airway, self.cystic_emphysema, self.other_findings)
        findings = {"distribution": self.distribution.model_dump()}
        for group in groups:
            findings.update(group.model_dump())
        result = {}
        for name, finding in findings.items():
            if finding.get("status", "present") != "present":
                continue
            missing = [k for k, v in finding.items() if v in ("not_specified", "unassessable")]
            if missing:
                result[name] = missing
        return result

    @model_validator(mode="after")
    def _validate_inspiratory_quality(self) -> HRCTReadingAssessment:
        if self.inspiratory_quality == "unassessable" and not self.inspiratory_quality_note.strip():
            raise ValueError(
                "inspiratory_quality 为 'unassessable' 时必须填写 inspiratory_quality_note 说明受限原因"
            )
        return self


class HRCTReadingRecord(HRCTReadingAssessment):
    """完整 HRCT 结构化阅片记录（代码填充扫描技术与定量值 + 客观回填阅片表单）。"""

    scan_info: HRCTScanInfo
    pattern_synthesis: HRCTPatternSynthesis


def collect_reading_fact_ids(reading: HRCTReadingAssessment) -> list[str]:
    """收集结构化阅片记录中的所有 supporting_fact_ids 供编号真实性校验。"""
    nodes = (
        reading.distribution,
        reading.fibrosis.reticulation,
        reading.fibrosis.traction_bronchiectasis,
        reading.fibrosis.honeycombing,
        reading.fibrosis.architectural_distortion,
        reading.fibrosis.lobar_volume_loss,
        reading.infiltrative_active.ggo,
        reading.infiltrative_active.consolidation,
        reading.infiltrative_active.nodules,
        reading.small_airway.mosaic_attenuation,
        reading.small_airway.air_trapping,
        reading.small_airway.three_density_sign,
        reading.cystic_emphysema.cysts,
        reading.cystic_emphysema.emphysema_bullae,
        reading.other_findings.lymphadenopathy,
        reading.other_findings.pleural_effusion,
        reading.other_findings.pleural_thickening,
        reading.other_findings.pleural_calcification,
        reading.other_findings.pulmonary_artery,
        reading.other_findings.esophagus,
    )
    refs = [fid for node in nodes for fid in node.supporting_fact_ids]
    if isinstance(reading, HRCTReadingRecord):
        refs.extend(reading.pattern_synthesis.supporting_fact_ids)
    return refs
