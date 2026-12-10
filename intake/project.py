"""IntakeRecord → CaseViews 的确定性投影。

纯函数：不调用模型、不读文件、不写缓存，同一输入必得同一输出。
"""

from __future__ import annotations

from schemas.case_views import (
    CaseInput,
    CaseViews,
    IntakeRecord,
    PathologyView,
    PulmonologyView,
    RadiologyView,
    RheumatologyView,
)


def build_case_views(case_input: CaseInput, intake: IntakeRecord) -> CaseViews:
    """把 IntakeRecord 投影为四份隔离视图（病理视图按条件生成）。"""
    if case_input.case_id != intake.case_id:
        raise ValueError(
            f"case_id mismatch: CaseInput({case_input.case_id!r}) != IntakeRecord({intake.case_id!r})"
        )

    radiology_view = RadiologyView(
        base_anchors=intake.base_anchors,
        hrct_dicom_path=case_input.hrct_dicom_path,
        prior_imaging_facts=list(intake.prior_imaging_facts),
    )
    pulmonology_view = PulmonologyView(
        base_anchors=intake.base_anchors,
        prior_imaging_facts=list(intake.prior_imaging_facts),
        pulmonology_facts=list(intake.pulmonology_facts),
        shared_clinical_facts=list(intake.shared_clinical_facts),
    )
    rheumatology_view = RheumatologyView(
        base_anchors=intake.base_anchors,
        chief_complaint_brief=intake.chief_complaint_brief,
        rheumatology_facts=list(intake.rheumatology_facts),
        shared_clinical_facts=list(intake.shared_clinical_facts),
    )

    has_reported_pathology = any(f.polarity != "pending" for f in intake.pathology_facts)
    pathology_view = (
        PathologyView(
            base_anchors=intake.base_anchors,
            sampling_context=intake.pathology_sampling_context,
            pathology_facts=list(intake.pathology_facts),
        )
        if has_reported_pathology
        else None
    )

    return CaseViews(
        case_id=case_input.case_id,
        radiology_view=radiology_view,
        pulmonology_view=pulmonology_view,
        rheumatology_view=rheumatology_view,
        pathology_view=pathology_view,
    )
