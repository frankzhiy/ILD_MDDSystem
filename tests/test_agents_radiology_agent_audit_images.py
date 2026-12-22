"""只读批量 DICOM 预检脚本契约测试。"""

import csv
from pathlib import Path

from agents.radiology_agent.audit_images import audit_dataset, classify_study_report, main
from tools.ct_input import DicomSeriesInfo, ExcludedSeries, SeriesParameters, StudyAuditReport


def _make_info(
    number: str,
    *,
    thickness: float = 1.0,
    spacing: float = 1.0,
    kernel: str = "Bl60u",
    kernel_type: str = "肺核",
    acquisition: str = "吸气",
) -> DicomSeriesInfo:
    return DicomSeriesInfo(
        label="轴位 · 肺窗",
        thickness=str(thickness),
        patient_key=("", ""),
        patient_name="",
        study_uid="1.2.3",
        study_date="2026-01-01",
        kernel=kernel,
        frames=300,
        selection_basis="测试优选",
        parameters=SeriesParameters(
            uid=f"1.2.3.{number}",
            number=number,
            manufacturer="Siemens",
            model="Force",
            plane="轴位",
            frames=300,
            thickness_mm=thickness,
            pixel_spacing_mm=(0.7, 0.7),
            spacing_tag_mm=None,
            spacing_mm=spacing,
            spacing_source="位置",
            kernel=kernel,
            kernel_type=kernel_type,  # type: ignore[arg-type]
            window_center=-600.0,
            window_width=1500.0,
            acquisition=acquisition,
        ),
        alternatives=[],
    )


def test_classify_study_report_ok_warn_error() -> None:
    ok_report = StudyAuditReport(
        root_path="/tmp/ok",
        study_count=1,
        study_dates=["2026-01-01"],
        kept_count=2,
        visual_series=_make_info("4", kernel="Bl60u", kernel_type="肺核"),
        quant_series=_make_info("5", kernel="Br40u", kernel_type="常规核"),
    )
    assert classify_study_report("case_ok", ok_report).status == "OK"

    warn_report = StudyAuditReport(
        root_path="/tmp/warn",
        study_count=1,
        study_dates=["2026-01-01"],
        kept_count=2,
        excluded=[
            ExcludedSeries(
                number="1",
                uid="1.2.3.1",
                plane="轴位",
                frames=30,
                description="Head 5mm",
                reason="非胸部序列描述（Head 5mm）",
            )
        ],
        visual_series=_make_info("302", thickness=5.0, spacing=5.0, acquisition="疑似对比剂（描述）"),
        quant_series=_make_info("3", thickness=5.0, spacing=5.0, kernel="STANDARD", kernel_type="常规核"),
    )
    warn_entry = classify_study_report("case_warn", warn_report)
    assert warn_entry.status == "WARN"
    assert any("仅厚层" in x for x in warn_entry.issues)
    assert any("非胸部序列" in x for x in warn_entry.issues)
    assert any("对比剂" in x for x in warn_entry.issues)

    err_report = StudyAuditReport(
        root_path="/tmp/err",
        study_count=2,
        study_dates=["2026-01-01", "2026-02-01"],
        kept_count=4,
        error="目录包含 2 次胸部检查，请人工确认",
    )
    assert classify_study_report("case_err", err_report).status == "ERROR"


def test_audit_dataset_matching_and_csv_export(tmp_path: Path) -> None:
    from tests.test_tools_ct_input import _write_synthetic_slice

    images_dir = tmp_path / "images"
    cases_dir = tmp_path / "cases"
    cases_dir.mkdir(parents=True)

    # case_a: 有 JSON 且有合格影像
    (cases_dir / "case_a.json").write_text("{}", encoding="utf-8")
    for i in range(3):
        _write_synthetic_slice(
            images_dir / "case_a" / f"{i}.dcm",
            sop_uid=f"9.1.1.{i}",
            series_uid="9.1.1",
            series_number=1,
            description="Chest 1.0mm LUNG",
            kernel="LUNG",
            thickness=1.0,
            z_mm=i * 1.0,
            with_pixels=False,
        )

    # case_missing: 有 JSON 但缺影像 -> ERROR
    (cases_dir / "case_missing.json").write_text("{}", encoding="utf-8")

    # orphan_dir: 有影像目录但无 JSON
    for i in range(3):
        _write_synthetic_slice(
            images_dir / "orphan_dir" / f"{i}.dcm",
            sop_uid=f"9.2.1.{i}",
            series_uid="9.2.1",
            series_number=1,
            description="Chest 1.0mm LUNG",
            kernel="LUNG",
            thickness=1.0,
            z_mm=i * 1.0,
            with_pixels=False,
        )

    entries, missing_cases, unmatched_dirs = audit_dataset(images_dir, cases_dir=cases_dir)
    assert missing_cases == ["case_missing"]
    assert unmatched_dirs == ["orphan_dir"]
    by_name = {e.name: e for e in entries}
    assert by_name["case_a"].status == "OK"
    assert by_name["case_missing"].status == "ERROR"
    assert by_name["orphan_dir"].matched_case is False

    out_csv = tmp_path / "audit.csv"
    exit_code = main(
        [
            "--images-dir",
            str(images_dir),
            "--cases-dir",
            str(cases_dir),
            "--out-csv",
            str(out_csv),
        ]
    )
    assert exit_code == 1
    with out_csv.open(encoding="utf-8-sig", newline="") as fp:
        rows = list(csv.DictReader(fp))
    assert {r["name"] for r in rows} == {"case_a", "case_missing", "orphan_dir"}
