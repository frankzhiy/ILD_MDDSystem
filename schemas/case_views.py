"""Structured ild-record/3.1 intake and asymmetric clinical isolation view contracts."""

from __future__ import annotations

from hashlib import sha256
import re
from typing import Annotated, Any, Literal

from pydantic import AfterValidator, BaseModel, Field, field_validator

Polarity = Literal["positive", "negative", "pending", "neutral"]


def anonymous_case_id(value: str) -> str:
    """本地编号与导入的文件名均不直接充当研究标识。已生成的编号可重复导入。"""
    value = value.strip()
    if not value:
        raise ValueError("病例编号不能为空")
    if re.fullmatch(r"ILD-[a-f0-9]{24}", value):
        return value
    return "ILD-" + sha256(value.encode()).hexdigest()[:24]


CaseId = Annotated[str, AfterValidator(anonymous_case_id)]


class Measurement(BaseModel):
    """保留原始读数与比较符，独立于临床展示文本。"""

    raw: str | int | float | None = None
    operator: str | None = None
    value: float | int | None = None


class ClinicalFact(BaseModel):
    """单条内聚的客观临床事实，带极性与来源 JSON 字段路径。"""

    fact_id: str
    content: str
    polarity: Polarity
    source_field: str
    measurement: Measurement | None = None


class CaseInput(BaseModel):
    """基于 ild-record/3.1 JSON 与可选 3D HRCT DICOM 的病例输入。"""

    case_id: CaseId
    record_json: dict[str, Any] = Field(exclude=True, repr=False)
    hrct_dicom_path: str | None = Field(default=None, exclude=True, repr=False)


class BaseAnchors(BaseModel):
    """全员可见的基础人口学锚点（不含任何身份隐私）。"""

    age: str | None = None
    sex: str | None = None


class StructuredCaseRecord(BaseModel):
    """由 ild-record/3.1 JSON 确定性解析生成的脱敏结构化中间记录。"""

    case_id: CaseId
    schema_version: str
    base_anchors: BaseAnchors = Field(default_factory=BaseAnchors)
    chief_complaint: str = ""
    clinical_facts: list[ClinicalFact] = Field(default_factory=list)
    missing_fields: list[str] = Field(default_factory=list)
    pathology_facts: list[ClinicalFact] = Field(default_factory=list)


class RadiologyView(BaseModel):
    """影像科严格盲读视图（仅含基础人口学、本次 3D HRCT）。"""

    base_anchors: BaseAnchors
    hrct_dicom_path: str | None = Field(default=None, exclude=True, repr=False)


class ClinicalSharedView(BaseModel):
    """呼吸与风湿共享的脱敏临床与化验视图（不含身份隐私、病理及本次影像）。"""

    base_anchors: BaseAnchors
    chief_complaint: str = ""
    clinical_facts: list[ClinicalFact] = Field(default_factory=list)
    missing_fields: list[str] = Field(default_factory=list)


class PulmonologyView(ClinicalSharedView):
    """呼吸专科视图（共享脱敏临床+化验，初评不见本次 HRCT 与病理）。"""


class RheumatologyView(ClinicalSharedView):
    """风湿专科视图（共享脱敏临床+化验，初评不见本次 HRCT 与病理）。"""


class PathologyView(BaseModel):
    """病理专科视图（条件激活：仅在有已回报书面病理时生成）。"""

    base_anchors: BaseAnchors
    pathology_facts: list[ClinicalFact]


class CaseViews(BaseModel):
    """由 StructuredCaseRecord 确定性投影生成的非对称隔离视图集合。"""

    case_id: CaseId
    radiology_view: RadiologyView
    pulmonology_view: PulmonologyView
    rheumatology_view: RheumatologyView
    pathology_view: PathologyView | None = None

    @field_validator("pathology_view")
    @classmethod
    def _reported_only(cls, value: PathologyView | None) -> PathologyView | None:
        if value is None:
            return None
        reported = [f for f in value.pathology_facts if f.polarity != "pending" and f.content.strip()]
        return value.model_copy(update={"pathology_facts": reported}) if reported else None
