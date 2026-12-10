"""Intake 与视角隔离的数据契约。"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Polarity = Literal["positive", "negative", "pending", "neutral"]


class ClinicalFact(BaseModel):
    """单条内聚的临床事实，带极性与原文锚点。"""

    fact_id: str
    content: str
    polarity: Polarity
    source_quote: str


class CaseInput(BaseModel):
    """T0 之前的多模态病例原始输入。"""

    case_id: str
    raw_text: str
    hrct_dicom_path: str | None = None


class BaseAnchors(BaseModel):
    """袋 1：全员可见的基础锚点。"""

    age: str | None = None
    sex: str | None = None
    bmi: str | None = None


class IntakeRecord(BaseModel):
    """6 袋客观临床事实。"""

    case_id: str
    base_anchors: BaseAnchors = Field(default_factory=BaseAnchors)
    prior_imaging_facts: list[ClinicalFact] = Field(default_factory=list)
    pulmonology_facts: list[ClinicalFact] = Field(default_factory=list)
    rheumatology_facts: list[ClinicalFact] = Field(default_factory=list)
    shared_clinical_facts: list[ClinicalFact] = Field(default_factory=list)
    pathology_facts: list[ClinicalFact] = Field(default_factory=list)
    chief_complaint_brief: str = ""
    pathology_sampling_context: str | None = None


class RadiologyView(BaseModel):
    """影像科视图（本次 HRCT 与既往历史影像客观说明）。"""

    base_anchors: BaseAnchors
    hrct_dicom_path: str | None = None
    prior_imaging_facts: list[ClinicalFact] = Field(default_factory=list)


class PulmonologyView(BaseModel):
    """呼吸专科视图。"""

    base_anchors: BaseAnchors
    prior_imaging_facts: list[ClinicalFact] = Field(default_factory=list)
    pulmonology_facts: list[ClinicalFact]
    shared_clinical_facts: list[ClinicalFact]


class RheumatologyView(BaseModel):
    """风湿专科视图。"""

    base_anchors: BaseAnchors
    chief_complaint_brief: str
    rheumatology_facts: list[ClinicalFact]
    shared_clinical_facts: list[ClinicalFact]


class PathologyView(BaseModel):
    """病理专科视图，仅在有已回报病理时生成。"""

    base_anchors: BaseAnchors
    sampling_context: str | None = None
    pathology_facts: list[ClinicalFact]


class CaseViews(BaseModel):
    """由 IntakeRecord 确定性投影生成的各专科隔离视图集合。"""

    case_id: str
    radiology_view: RadiologyView
    pulmonology_view: PulmonologyView
    rheumatology_view: RheumatologyView
    pathology_view: PathologyView | None = None
