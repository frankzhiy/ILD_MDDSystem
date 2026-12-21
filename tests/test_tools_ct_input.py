"""DICOM 目录去重与选片契约。"""

from pathlib import Path

import pytest
from pydicom import dcmread
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian

from tools.ct_input import (
    classify_kernel,
    open_ct_session,
    scan_unique_series,
    select_visual_series,
    single_study_series,
)
from tools.ct_quant import select_quant_series


def _write_ct(path: Path, uid: str | None, frames: int = 1) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = FileMetaDataset()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    image = FileDataset(str(path), {}, file_meta=meta, preamble=bytes(128))
    image.PatientName = "Hidden^Name"
    image.PatientID = "PRIVATE-ID"
    image.Modality = "CT"
    image.StudyInstanceUID = "1.2.3"
    image.SeriesInstanceUID = "1.2.3.4"
    if uid:
        image.SOPInstanceUID = uid
    image.NumberOfFrames = frames
    image.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
    image.save_as(path)


def test_duplicate_instances_count_once_for_both_tools(tmp_path: Path) -> None:
    for folder in ("a", "b"):
        _write_ct(tmp_path / folder / "first.dcm", "1.2.3.4.1", frames=3)
        _write_ct(tmp_path / folder / "second.dcm", "1.2.3.4.2")

    stack = select_quant_series(single_study_series(tmp_path))
    assert stack.info.frames == 4
    assert stack.paths == [tmp_path / "a" / "first.dcm", tmp_path / "a" / "second.dcm"]
    with open_ct_session(tmp_path) as session:
        assert session.series_info.frames == 4
        serialized = session.series_info.model_dump_json()
        for value in ("Hidden", "PRIVATE-ID", "1.2.3", str(tmp_path)):
            assert value not in serialized
        assert session.series_info.study_uid.startswith("anon-")
        assert stack.info.study_uid == "1.2.3"


def test_duplicate_single_slice_is_excluded_and_unidentified_files_are_kept(tmp_path: Path) -> None:
    _write_ct(tmp_path / "first.dcm", "1.2.3.4.1")
    _write_ct(tmp_path / "copy.dcm", "1.2.3.4.1")
    assert scan_unique_series(tmp_path) == []

    _write_ct(tmp_path / "unknown.dcm", None)
    _write_ct(tmp_path / "other.dcm", None)
    stack, = single_study_series(tmp_path)
    assert stack.info.frames == 3


@pytest.mark.parametrize(
    ("vendor", "kernel", "kind"),
    [
        ("Philips", "B", "常规核"),
        ("Philips", "YA", "锐利核"),
        ("GE MEDICAL SYSTEMS", "STANDARD", "常规核"),
        ("GE MEDICAL SYSTEMS", "LUNG", "肺核"),
        ("Siemens", "B70f", "锐利核"),
        ("Siemens", "Br40", "常规核"),
        ("Canon", "FC51", "肺核"),
        ("Toshiba", "FC13", "常规核"),
        ("Unknown", "B", "未分类"),
    ],
)
def test_classify_kernel(vendor: str, kernel: str, kind: str) -> None:
    assert classify_kernel(vendor, kernel) == kind


def test_selection_uses_positions_and_kernel_before_display_window(tmp_path: Path) -> None:
    for number, kernel, step, description, width in [
        (4, "STANDARD", 1.25, "", 1500),
        (5, "LUNG", 0.625, "", 300),
        (6, "LUNG", 0.5, "EXP_AXIAL", 1500),
        (7, "LUNG", 10, "", 1500),
    ]:
        for index in range(3):
            path = tmp_path / f"{number}_{index}.dcm"
            _write_ct(path, f"1.2.3.{number}.{index}")
            image = dcmread(path)
            image.SeriesNumber = number
            image.SeriesInstanceUID = f"1.2.3.{number}"
            image.SeriesDescription = description
            image.ConvolutionKernel = kernel
            image.SliceThickness = 1.25
            image.SpacingBetweenSlices = 10
            image.ImagePositionPatient = [0, 0, index * step]
            image.WindowWidth = width
            image.WindowCenter = -600 if width == 1500 else 60
            image.SingleCollimationWidth = 0.625
            image.TotalCollimationWidth = 80.0
            image.save_as(path)

    stacks = single_study_series(tmp_path)
    visual = select_visual_series(stacks).info
    measured = select_quant_series(stacks).info
    assert visual.parameters.number == "5"
    assert visual.parameters.spacing_mm == 0.625
    assert visual.parameters.spacing_tag_mm == 10
    assert visual.parameters.window_width == 300
    assert visual.parameters.detector_rows == "128排（准直 128×0.625 mm）"
    assert measured.parameters.number == "4"
    assert measured.parameters.spacing_mm == 1.25
    assert {item.number for item in visual.alternatives} == {"4", "6", "7"}
    assert "重建核" in visual.selection_basis
