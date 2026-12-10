"""intake/project.py：确定性投影与视角隔离。"""

from __future__ import annotations

import pytest

from schemas.case_views import CaseInput, ClinicalFact
from intake.project import build_case_views
from tests.factories import make_intake


def test_build_case_views_two_input_modes() -> None:
    intake = make_intake()

    # 1. 正式多模态态：提供 DICOM 路径，且不泄漏给呼吸/风湿视图
    multimodal = build_case_views(
        CaseInput(
            case_id="case_16",
            raw_text="...",
            hrct_dicom_path="/data/images/case_16",
        ),
        intake,
    )
    assert multimodal.radiology_view.hrct_dicom_path == "/data/images/case_16"
    assert not hasattr(multimodal.pulmonology_view, "hrct_dicom_path")
    assert not hasattr(multimodal.rheumatology_view, "hrct_dicom_path")

    # 2. 正式真实缺图态：无 DICOM
    missing_ct = build_case_views(
        CaseInput(case_id="case_16", raw_text="...", hrct_dicom_path=None),
        intake,
    )
    assert missing_ct.radiology_view.hrct_dicom_path is None


def test_pathology_conditional_activation() -> None:
    case_input = CaseInput(case_id="case_16", raw_text="...")

    # 无病理事实 → 不生成病理视图
    assert build_case_views(case_input, make_intake(pathology_facts=[])).pathology_view is None

    # 只有待回报的病理 → 不生成病理视图
    pending_only = [
        ClinicalFact(
            fact_id="H1",
            content="右肺下叶基底段TBLB活检标本已送检，病理待回报",
            polarity="pending",
            source_quote="右肺下叶基底段行TBLB肺活检，标本送检",
        )
    ]
    assert build_case_views(case_input, make_intake(pathology_facts=pending_only)).pathology_view is None

    # 已回报病理 → 条件激活
    reported = [
        ClinicalFact(
            fact_id="H1",
            content="右肺下叶基底段TBLB示肉芽肿性炎伴局部机化性肺炎样改变",
            polarity="positive",
            source_quote="符合肉芽肿性炎，局部呈机化性肺炎样改变",
        )
    ]
    views = build_case_views(case_input, make_intake(pathology_facts=reported))
    assert views.pathology_view is not None
    assert views.pathology_view.sampling_context == "右肺下叶基底段TBLB"
    assert [f.fact_id for f in views.pathology_view.pathology_facts] == ["H1"]


def test_strict_view_isolation_and_case_id_mismatch() -> None:
    prior_imaging = [
        ClinicalFact(
            fact_id="I1",
            content="2023-05 外院胸部CT：双下肺胸膜下网格影，未见磨玻璃影及胸腔积液",
            polarity="positive",
            source_quote="2023-05 外院胸部CT示双下肺胸膜下网格影，未见磨玻璃影及胸腔积液",
        )
    ]
    reported = [
        ClinicalFact(
            fact_id="H1",
            content="TBLB示肉芽肿性炎",
            polarity="positive",
            source_quote="符合肉芽肿性炎",
        )
    ]
    intake = make_intake(prior_imaging_facts=prior_imaging, pathology_facts=reported)
    views = build_case_views(CaseInput(case_id="case_16", raw_text="..."), intake)

    # 既往历史影像仅投影至影像与呼吸视图；其余各袋严格隔离
    assert [f.fact_id for f in views.radiology_view.prior_imaging_facts] == ["I1"]
    assert [f.fact_id for f in views.pulmonology_view.prior_imaging_facts] == ["I1"]
    assert [f.fact_id for f in views.pulmonology_view.pulmonology_facts] == ["P1"]
    assert [f.fact_id for f in views.pulmonology_view.shared_clinical_facts] == ["S1"]
    assert [f.fact_id for f in views.rheumatology_view.rheumatology_facts] == ["R1", "R2"]
    assert [f.fact_id for f in views.rheumatology_view.shared_clinical_facts] == ["S1"]
    assert views.rheumatology_view.chief_complaint_brief == intake.chief_complaint_brief
    assert not hasattr(views.radiology_view.base_anchors, "smoking_history")
    assert not hasattr(views.radiology_view, "pulmonology_facts")
    assert not hasattr(views.radiology_view, "rheumatology_facts")
    assert not hasattr(views.rheumatology_view, "prior_imaging_facts")
    assert views.pathology_view is not None
    assert not hasattr(views.pathology_view, "shared_clinical_facts")
    assert not hasattr(views.pathology_view, "prior_imaging_facts")
    for view in (
        views.radiology_view,
        views.pulmonology_view,
        views.rheumatology_view,
        views.pathology_view,
    ):
        assert not hasattr(view, "blind_spots")

    with pytest.raises(ValueError, match="case_id mismatch"):
        build_case_views(CaseInput(case_id="other", raw_text="..."), intake)
