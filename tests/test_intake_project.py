"""intake.project 单元测试：验证非对称临床隔离（C1）投影契约。"""

from __future__ import annotations

import pytest

from intake.project import build_case_views
from schemas.case_views import CaseInput
from tests.factories import make_case_input, make_sample_intake


def test_asymmetric_clinical_isolation_without_pathology() -> None:
    case_input = make_case_input("case_16", hrct_dicom_path="/data/ct/16")
    record = make_sample_intake("case_16", include_pathology=False)
    views = build_case_views(case_input, record)

    # 影像科严格盲读
    assert views.radiology_view.hrct_dicom_path == "/data/ct/16"
    assert views.radiology_view.base_anchors.age == "64岁"
    assert not hasattr(views.radiology_view, "clinical_facts")
    assert not hasattr(views.radiology_view, "missing_fields")
    assert "ANCA" not in views.radiology_view.model_dump_json()

    # 呼吸科与风湿科共享完整脱敏临床与化验记录
    assert views.pulmonology_view.clinical_facts == views.rheumatology_view.clinical_facts
    assert views.pulmonology_view.missing_fields == views.rheumatology_view.missing_fields
    assert any("MPO阳性" in f.content for f in views.pulmonology_view.clinical_facts)
    assert any("无吸烟史" in f.content for f in views.rheumatology_view.clinical_facts)

    # 身份隐私彻底剥离
    full_dump = views.model_dump_json()
    assert "白元占" not in full_dump
    assert "05440934" not in full_dump

    # 无已回报病理时不激活病理科
    assert views.pathology_view is None


def test_pathology_view_activated_when_written_biopsy_exists() -> None:
    case_input = make_case_input(
        "case_path",
        biopsy_done=True,
        biopsy_result="TBLC 见纤维化改变，未见肉芽肿。",
    )
    views = build_case_views(case_input)

    assert views.pathology_view is not None
    assert len(views.pathology_view.pathology_facts) == 1
    assert not hasattr(views.pathology_view, "clinical_facts")
    assert "ANCA" not in views.pathology_view.model_dump_json()


def test_case_id_mismatch_raises() -> None:
    record = make_sample_intake("case_a")
    with pytest.raises(ValueError, match="case_id mismatch"):
        build_case_views(CaseInput(case_id="case_b", record_json={}), record)


def test_pending_pathology_stays_clinical_and_local_paths_never_export() -> None:
    case = make_case_input("CASE-01", biopsy_done=True, biopsy_result="已送检，待回报",
                           hrct_dicom_path="/local/PRIVATE-PATH")
    views = build_case_views(case)
    assert views.pathology_view is None
    assert any(f.polarity == "pending" for f in views.pulmonology_view.clinical_facts)
    dumped = views.model_dump_json() + case.model_dump_json()
    assert views.case_id == "CASE-01"
    assert "/local/PRIVATE-PATH" not in dumped
    assert "白元占" not in dumped
    assert "registration" not in case.model_dump_json()


@pytest.mark.parametrize(("text", "pending"), [
    ("右肺活检，病理结果待回报", True), ("肺组织已送检，报告未出", True),
    ("经支气管肺活检报告尚未回报", True), ("纵隔淋巴结活检未做", False),
    ("右肺活检，未提供", False), (None, False), ("右肺，报告待回报", True),
    ("右肺活检（病理待回报）", True), ("右肺，未提供报告", False), ("右肺活检，结果待定", False),
    ("右肺下叶", False), ("右肺活检已做，结果暂缺", False),
])
def test_biopsy_site_does_not_imply_a_report(text, pending):
    views = build_case_views(make_case_input(biopsy_done=True, biopsy_result=text))
    assert views.pathology_view is None
    for view in (views.pulmonology_view, views.rheumatology_view):
        items = [f for f in view.clinical_facts if f.source_field == "biopsy.biopsy_result"]
        assert [f.polarity for f in items] == (["pending"] if pending else [])


@pytest.mark.parametrize("report_text", [
    "右肺活检见纤维化，未见肉芽肿。特殊染色待回报。",
    "右肺活检已送检，见纤维化，未见肉芽肿（特殊染色待回报）",
    "TBLC见纤维化，未见肉芽肿，特殊染色已送检",
])
def test_report_and_pending_additional_stain_have_separate_sources(report_text):
    from schemas.case_views import CaseViews
    views = build_case_views(make_case_input(
        biopsy_done=True, biopsy_result=report_text,
    ))
    report, = views.pathology_view.pathology_facts
    assert "未见肉芽肿" in report.content and "特殊染色" not in report.content
    waiting, = [f for f in views.pulmonology_view.clinical_facts if f.polarity == "pending"]
    assert report.fact_id != waiting.fact_id and "特殊染色" in waiting.content
    assert "肉芽肿" not in views.rheumatology_view.model_dump_json()
    payload = views.model_dump()
    payload["pathology_view"]["pathology_facts"].append(waiting.model_dump())
    restored = CaseViews.model_validate(payload)
    assert restored == views
    payload["radiology_view"]["base_anchors"]["age"] = "7岁"
    with pytest.raises(ValueError, match="人口学"):
        CaseViews.model_validate(payload)
