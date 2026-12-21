"""StructuredCaseRecord → CaseViews 的确定性非对称临床隔离投影。

纯函数：不调用模型、不读文件、不写缓存，同一输入必得同一输出。
"""

from __future__ import annotations

from intake.parse import parse_ild_record
from schemas.case_views import (
    CaseInput,
    CaseViews,
    PathologyView,
    PulmonologyView,
    RadiologyView,
    RheumatologyView,
    StructuredCaseRecord,
)


def build_case_views(
    case_input: CaseInput,
    record: StructuredCaseRecord | None = None,
) -> CaseViews:
    """将脱敏结构化记录投影为四份非对称隔离视图（病理视图按条件生成）。"""
    resolved = record if record is not None else parse_ild_record(case_input)
    if case_input.case_id != resolved.case_id:
        raise ValueError(
            f"case_id mismatch: CaseInput({case_input.case_id!r}) != StructuredCaseRecord({resolved.case_id!r})"
        )

    radiology_view = RadiologyView(
        base_anchors=resolved.base_anchors,
        hrct_dicom_path=case_input.hrct_dicom_path,
    )
    pulmonology_view = PulmonologyView(
        base_anchors=resolved.base_anchors,
        chief_complaint=resolved.chief_complaint,
        clinical_facts=list(resolved.clinical_facts),
        missing_fields=list(resolved.missing_fields),
    )
    rheumatology_view = RheumatologyView(
        base_anchors=resolved.base_anchors,
        chief_complaint=resolved.chief_complaint,
        clinical_facts=list(resolved.clinical_facts),
        missing_fields=list(resolved.missing_fields),
    )

    pathology_view = (
        PathologyView(
            base_anchors=resolved.base_anchors,
            pathology_facts=resolved.pathology_facts,
        )
        if resolved.pathology_facts
        else None
    )

    return CaseViews(
        case_id=case_input.case_id,
        radiology_view=radiology_view,
        pulmonology_view=pulmonology_view,
        rheumatology_view=rheumatology_view,
        pathology_view=pathology_view,
    )
