"""DICOM 目录去重、物理抽样校验与选片契约。"""

from pathlib import Path

import numpy as np
import pytest
from pydicom import dcmread
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian

from tools.ct_input import (
    classify_kernel,
    inspect_dicom_directory,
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


def _write_synthetic_slice(
    path: Path,
    *,
    sop_uid: str,
    series_uid: str,
    series_number: int,
    study_uid: str = "1.2.3",
    study_date: str = "20260101",
    description: str = "",
    body_part: str = "",
    image_type: list[str] | None = None,
    manufacturer: str = "GE MEDICAL SYSTEMS",
    kernel: str = "LUNG",
    thickness: float = 1.0,
    z_mm: float = 0.0,
    acq_time: str = "120000.000000",
    rows: int = 64,
    cols: int = 64,
    pixel_spacing: tuple[float, float] = (5.0, 5.0),
    lung_radius_px: int = 18,
    lung_hu: int = -800,
    window_center: float = -600.0,
    window_width: float = 1500.0,
    with_pixels: bool = True,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = FileMetaDataset()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = FileDataset(str(path), {}, file_meta=meta, preamble=bytes(128))
    ds.PatientName = "Hidden^Name"
    ds.PatientID = "PRIVATE-ID"
    ds.Modality = "CT"
    ds.StudyInstanceUID = study_uid
    ds.StudyDate = study_date
    ds.SeriesInstanceUID = series_uid
    ds.SeriesNumber = series_number
    ds.SOPInstanceUID = sop_uid
    ds.SeriesDescription = description
    if body_part:
        ds.BodyPartExamined = body_part
    ds.ImageType = image_type if image_type is not None else ["ORIGINAL", "PRIMARY", "AXIAL"]
    ds.Manufacturer = manufacturer
    ds.ConvolutionKernel = kernel
    ds.SliceThickness = thickness
    ds.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
    ds.ImagePositionPatient = [0, 0, z_mm]
    ds.AcquisitionTime = acq_time
    ds.WindowCenter = window_center
    ds.WindowWidth = window_width
    ds.NumberOfFrames = 1
    ds.Rows = rows
    ds.Columns = cols
    ds.PixelSpacing = [pixel_spacing[0], pixel_spacing[1]]
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated = 16
    ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 1
    ds.RescaleSlope = 1
    ds.RescaleIntercept = 0

    if with_pixels:
        arr = np.full((rows, cols), -1000, dtype=np.int16)
        yy, xx = np.ogrid[:rows, :cols]
        body_mask = ((yy - rows / 2) ** 2 + (xx - cols / 2) ** 2) <= (rows * 0.42) ** 2
        arr[body_mask] = 40
        if lung_radius_px > 0:
            lung_mask = ((yy - rows / 2) ** 2 + (xx - cols / 2) ** 2) <= lung_radius_px ** 2
            arr[lung_mask] = lung_hu
        ds.PixelData = arr.tobytes()
    ds.save_as(path)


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
        ("Philips", "L", "肺核"),
        ("Philips", "YA", "锐利核"),
        ("GE MEDICAL SYSTEMS", "STANDARD", "常规核"),
        ("GE MEDICAL SYSTEMS", "LUNG", "肺核"),
        ("Siemens", "B70f", "锐利核"),
        ("Siemens", "Br40", "常规核"),
        ("Siemens", "Bl64u", "肺核"),
        ("Canon", "FC51", "肺核"),
        ("Toshiba", "FC13", "常规核"),
        ("United Imaging", "B_VSHARP", "肺核"),
        ("UIH", "B_SOFT", "常规核"),
        ("Neusoft", "F70", "肺核"),
        ("Neusoft", "F30", "常规核"),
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


def test_excludes_non_chest_and_derivative_while_protecting_mislabelled_chest(tmp_path: Path) -> None:
    # 头颅描述 -> 排除
    for i in range(4):
        _write_synthetic_slice(
            tmp_path / f"head_{i}.dcm",
            sop_uid=f"1.2.3.1.{i}",
            series_uid="1.2.3.1",
            series_number=1,
            description="Head 1.25mm STND",
            body_part="HEAD",
            thickness=1.25,
            z_mm=i * 50.0,
            lung_radius_px=0,
        )
    # 无标签但物理肺容积为 0 -> 排除
    for i in range(4):
        _write_synthetic_slice(
            tmp_path / f"unlabeled_head_{i}.dcm",
            sop_uid=f"1.2.3.2.{i}",
            series_uid="1.2.3.2",
            series_number=2,
            description="",
            thickness=1.0,
            z_mm=i * 50.0,
            lung_radius_px=0,
        )
    # MIP 衍生序列 -> 排除
    for i in range(4):
        _write_synthetic_slice(
            tmp_path / f"mip_{i}.dcm",
            sop_uid=f"1.2.3.3.{i}",
            series_uid="1.2.3.3",
            series_number=3,
            description="Chest MIP 10mm",
            image_type=["DERIVED", "SECONDARY", "MIP"],
            thickness=10.0,
            z_mm=i * 50.0,
            lung_radius_px=18,
        )
    # 误标 BodyPartExamined='HEAD' 但实为 5mm 胸部肺核 -> 必须保留且被选中
    for i in range(4):
        _write_synthetic_slice(
            tmp_path / f"chest_lung_{i}.dcm",
            sop_uid=f"1.2.3.4.{i}",
            series_uid="1.2.3.4",
            series_number=4,
            description="Chest 5mm LUNG",
            body_part="HEAD",
            kernel="LUNG",
            thickness=5.0,
            z_mm=i * 80.0,
            lung_radius_px=18,
        )
    for i in range(4):
        _write_synthetic_slice(
            tmp_path / f"chest_stnd_{i}.dcm",
            sop_uid=f"1.2.3.5.{i}",
            series_uid="1.2.3.5",
            series_number=5,
            description="Chest 5mm STND",
            body_part="HEAD",
            kernel="STANDARD",
            thickness=5.0,
            z_mm=i * 80.0,
            lung_radius_px=18,
        )

    report = inspect_dicom_directory(tmp_path)
    assert report.error is None
    assert report.kept_count == 2
    assert {ex.number for ex in report.excluded} == {"1", "2", "3"}
    assert report.visual_series is not None and report.visual_series.parameters.number == "4"
    assert report.quant_series is not None and report.quant_series.parameters.number == "5"


@pytest.mark.parametrize(("description", "position", "expected"), [
    ("Lung-IN 1.00", "HFS", "吸气、仰卧"),
    ("EXP_AXIAL", "FFP", "呼气、俯卧"),
    ("EXP_PRONE", "HFS", "呼气、体位标注冲突"),
    ("INSP EXP", "FFS", "仰卧"),
    ("LUNG", "HFDL", "侧卧"),
])
def test_scan_position_and_phase_are_independent(tmp_path, description, position, expected):
    for i in range(3):
        path = tmp_path / f"{i}.dcm"
        _write_synthetic_slice(
            path, sop_uid=f"1.2.3.4.{i}", series_uid="1.2.3.4", series_number=4,
            description=description, z_mm=i * 80.0,
        )
        ds = dcmread(path)
        ds.PatientPosition = position
        ds.save_as(path)
    report = inspect_dicom_directory(tmp_path)
    assert report.error is None
    assert report.visual_series.parameters.acquisition == expected


def test_phase_labels_and_cross_acquisition_physics_expiration(tmp_path: Path) -> None:
    # 标签识别：Lung-IN / Lung-EX（呼气相故意多一帧）
    dir_labeled = tmp_path / "labeled"
    for i in range(3):
        _write_synthetic_slice(
            dir_labeled / f"in_{i}.dcm",
            sop_uid=f"1.1.1.{i}",
            series_uid="1.1.1",
            series_number=5,
            description="Lung-IN 1.00 Bl60 Q3",
            manufacturer="Siemens",
            kernel="Bl60u",
            thickness=1.0,
            z_mm=i * 80.0,
            acq_time="110000.000000",
        )
    for i in range(4):
        _write_synthetic_slice(
            dir_labeled / f"ex_{i}.dcm",
            sop_uid=f"1.1.2.{i}",
            series_uid="1.1.2",
            series_number=9,
            description="Lung-EX 1.00 Bl60 Q3",
            manufacturer="Siemens",
            kernel="Bl60u",
            thickness=1.0,
            z_mm=i * 70.0,
            acq_time="110030.000000",
        )
    # HD-IN-EX 同时命中时不单凭标签判定
    for i in range(3):
        _write_synthetic_slice(
            dir_labeled / f"both_{i}.dcm",
            sop_uid=f"1.1.3.{i}",
            series_uid="1.1.3",
            series_number=10,
            description="Thorax HD-IN-EX 1.00 Br40",
            manufacturer="Siemens",
            kernel="Br40u",
            thickness=1.0,
            z_mm=i * 80.0,
            acq_time="110000.000000",
        )
    rep_labeled = inspect_dicom_directory(dir_labeled)
    assert rep_labeled.visual_series is not None and rep_labeled.visual_series.parameters.number == "5"
    assert rep_labeled.visual_series.parameters.acquisition == "吸气"
    assert rep_labeled.quant_series is not None and rep_labeled.quant_series.parameters.number == "10"
    assert rep_labeled.quant_series.parameters.acquisition == "时相未标注"

    # 无标签跨采集物理判定：第二遍含气量更小且密度更高（更白）
    dir_phys = tmp_path / "phys"
    for i in range(4):
        _write_synthetic_slice(
            dir_phys / f"a_{i}.dcm",
            sop_uid=f"2.1.1.{i}",
            series_uid="2.1.1",
            series_number=4,
            description="Thorax 1.00 Bl60",
            manufacturer="Siemens",
            kernel="Bl60f",
            thickness=1.0,
            z_mm=i * 80.0,
            acq_time="080000.000000",
            lung_radius_px=20,
            lung_hu=-820,
        )
    for i in range(5):
        _write_synthetic_slice(
            dir_phys / f"b_{i}.dcm",
            sop_uid=f"2.1.2.{i}",
            series_uid="2.1.2",
            series_number=8,
            description="Thorax 1.00 Bl60",
            manufacturer="Siemens",
            kernel="Bl60f",
            thickness=1.0,
            z_mm=i * 60.0,
            acq_time="080040.000000",
            lung_radius_px=15,
            lung_hu=-740,
        )
    rep_phys = inspect_dicom_directory(dir_phys)
    assert rep_phys.visual_series is not None and rep_phys.visual_series.parameters.number == "4"
    ex_alt = [a for a in rep_phys.visual_series.alternatives if a.number == "8"][0]
    assert "疑似呼气（物理判定）" in ex_alt.acquisition
    assert any("物理呼吸相判定" in w for w in rep_phys.warnings)


def test_thickness_tiering_prefers_standard_thin_over_ultrathin_and_kernel_within_tier(tmp_path: Path) -> None:
    specs = [
        (5, "Siemens", "Bl60u", 1.0, 1.0),
        (6, "Siemens", "Br40u", 1.0, 1.0),
        (7, "Siemens", "Bl64u", 0.2, 0.2),
        (8, "Philips", "L", 1.5, 0.75),
    ]
    for sn, vendor, kernel, thick, step in specs:
        for i in range(3):
            _write_synthetic_slice(
                tmp_path / f"s{sn}_{i}.dcm",
                sop_uid=f"3.1.{sn}.{i}",
                series_uid=f"3.1.{sn}",
                series_number=sn,
                manufacturer=vendor,
                kernel=kernel,
                thickness=thick,
                z_mm=i * step,
                with_pixels=False,
            )

    # 先验证黄金薄层档(1.0mm)优先于 0.2mm 超薄
    report = inspect_dicom_directory(tmp_path)
    assert report.visual_series is not None and report.visual_series.parameters.number == "5"
    assert report.quant_series is not None and report.quant_series.parameters.number == "6"

    # 验证同一黄金薄层档内，1.5mm 肺核对视觉优先于 1.0mm 常规核
    dir_philips = tmp_path / "philips"
    for sn, kernel, thick in [(4, "L", 1.5), (5, "B", 1.0)]:
        for i in range(3):
            _write_synthetic_slice(
                dir_philips / f"p{sn}_{i}.dcm",
                sop_uid=f"4.1.{sn}.{i}",
                series_uid=f"4.1.{sn}",
                series_number=sn,
                manufacturer="Philips",
                kernel=kernel,
                thickness=thick,
                z_mm=i * thick,
                with_pixels=False,
            )
    rep_p = inspect_dicom_directory(dir_philips)
    assert rep_p.visual_series is not None and rep_p.visual_series.parameters.number == "4"
    assert rep_p.quant_series is not None and rep_p.quant_series.parameters.number == "5"


def test_multiple_studies_head_filtered_passes_but_two_chest_studies_error(tmp_path: Path) -> None:
    # 一个头颅 Study + 一个胸部 Study -> 过滤后仅剩 1 个胸部 Study，自动通过
    dir_mixed = tmp_path / "mixed"
    for i in range(3):
        _write_synthetic_slice(
            dir_mixed / f"head_{i}.dcm",
            sop_uid=f"5.1.1.{i}",
            study_uid="1.2.3.501",
            study_date="20260101",
            series_uid="5.1.1",
            series_number=1,
            description="Head 1.25mm",
            lung_radius_px=0,
        )
        _write_synthetic_slice(
            dir_mixed / f"chest_{i}.dcm",
            sop_uid=f"5.2.1.{i}",
            study_uid="1.2.3.502",
            study_date="20260102",
            series_uid="5.2.1",
            series_number=2,
            description="Chest 1.25mm LUNG",
            lung_radius_px=18,
        )
    assert len(single_study_series(dir_mixed)) == 1

    # 两个不同日期的胸部 Study -> 严格报错要求人工确认 T0
    dir_two = tmp_path / "two_chest"
    for idx, (suid, sdate) in enumerate([("1.2.3.601", "20260101"), ("1.2.3.602", "20260201")]):
        for i in range(3):
            _write_synthetic_slice(
                dir_two / f"c{idx}_{i}.dcm",
                sop_uid=f"6.{idx}.1.{i}",
                study_uid=suid,
                study_date=sdate,
                series_uid=f"6.{idx}.1",
                series_number=idx + 1,
                description="Chest 1.25mm LUNG",
                lung_radius_px=18,
            )
    with pytest.raises(ValueError, match="2 次胸部检查"):
        single_study_series(dir_two)
    rep_two = inspect_dicom_directory(dir_two)
    assert rep_two.error is not None and "请人工确认" in rep_two.error


def test_switch_series_opens_only_requested_volume_and_keeps_observation_identity(tmp_path, monkeypatch):
    from agents.radiology_agent.observations import observe
    from tools.ct_reader.cache import CTObservationRecord
    from tools.ct_metadata import format_observations

    for n in (4, 5, 6):
        for z in range(3):
            _write_synthetic_slice(
                tmp_path / f"{n}-{z}.dcm", sop_uid=f"1.2.3.{n}.{z}", series_uid=f"1.2.3.{n}",
                series_number=n, z_mm=z * 80.0, description="EXP_AXIAL" if n == 6 else "CHEST",
            )
    events = []

    class Reader:
        def __init__(self, *, series_stack, **kwargs):
            self.ref = series_stack.info.parameters.reference
            events.append(("open", self.ref))

        def ask(self, question):
            answer = "No" if self.ref == first else "Both"
            if question == "unclear":
                answer = "I cannot answer this non-imaging request."
            return CTObservationRecord(
                obs_id="CT1", prompt=question, text=answer, kind="probe", cached=True, elapsed_s=0,
            )

        def close(self):
            events.append(("close", self.ref))

    monkeypatch.setattr("tools.ct_input.CTReadSession", Reader)
    with open_ct_session(tmp_path) as session:
        first, second = [s.reference for s in session.series_info.alternatives]
        session.select_primary(first)
        assert not events
        history = [observe(session, [], "location?")]
        history.append(observe(session, history, "location?", series_ref=second))
        assert [r.text for r in history] == ["No", "Both"]
        assert all(r.usable and r.cached for r in history)
        assert [r.obs_id for r in history] == ["CT1", "CT2"]
        assert observe(session, history, "location?", series_ref=first) == history[0]
        assert events == [("open", first), ("close", first), ("open", second)]
        history.append(observe(session, history, "extent?", series_ref=first))
        block = format_observations(history)
        assert all(s in block for s in [first, second, "location?", "extent?", "CT3"])
        assert not observe(session, history, "unclear").usable
        with pytest.raises(ValueError):
            session.reader("unknown")
    assert events[-3:] == [("close", second), ("open", first), ("close", first)]


def test_spatial_conflict_isolated_only_for_supplemental_image(tmp_path, monkeypatch):
    from mlx_reason_ct.errors import InvalidInputError
    from agents.radiology_agent.agent import _ct_ids
    from agents.radiology_agent.observations import observe
    from schemas.ct_observation import VisualObservation
    from tools.ct_metadata import ct_view_status, format_observations, visual_review_scope
    from tools.ct_reader.cache import CTObservationRecord

    for n in (1, 2):
        for z in range(3):
            _write_synthetic_slice(
                tmp_path / f"{n}-{z}.dcm", sop_uid=f"1.2.4.{n}.{z}", series_uid=f"1.2.4.{n}",
                series_number=n, z_mm=z * 80.0, description="CHEST",
            )
    error = "NIfTI qform and sform encode different spatial grids"
    events = []

    class Reader:
        def __init__(self, *, series_stack, **kwargs):
            self.ref = series_stack.info.parameters.reference
            events.append(("open", self.ref))

        def read_overview(self, *, prompt):
            if prompt == "fail":
                raise InvalidInputError(error)
            return CTObservationRecord(obs_id="CT1", kind="overview", prompt=prompt, text="Lungs visible.")

        def ask(self, question):
            if question == "other":
                raise InvalidInputError("other")
            raise InvalidInputError(error)

        def close(self):
            events.append(("close", self.ref))

    monkeypatch.setattr("tools.ct_input.CTReadSession", Reader)
    import sys
    from types import SimpleNamespace

    releases = []
    monkeypatch.setitem(sys.modules, "mlx.core", SimpleNamespace(clear_cache=lambda: releases.append(len(events))))
    with open_ct_session(tmp_path) as session:
        primary = session.series_info.parameters.reference
        other, = session.series_info.alternatives
        session.series_info.parameters.acquisition = "吸气"
        other.acquisition = "呼气"
        with pytest.raises(InvalidInputError, match="spatial grids"):
            observe(session, [], "fail", overview=True)
        history = [observe(session, [], "overview", overview=True)]
        with pytest.raises(InvalidInputError, match="spatial grids"):
            observe(session, history, "primary probe")
        session.release_reader()
        session.release_reader()
        assert events == [("open", primary), ("close", primary)]
        assert releases == [2]
        with pytest.raises(RuntimeError):
            session.select_primary(other.reference)
        with pytest.raises(InvalidInputError, match="other"):
            observe(session, history, "other", series_ref=other.reference)
        with pytest.raises(InvalidInputError, match="spatial grids"):
            observe(session, [], "no baseline", series_ref=other.reference)
        failed = observe(session, history, "probe", series_ref=other.reference, query_id="R1")
        assert failed.failure_code == "grid_mismatch" and not failed.usable
        assert failed.query_id == "R1" and failed.obs_id == "CT2"
        with pytest.raises(ValueError):
            VisualObservation.model_validate({**failed.model_dump(), "usable": True})
        history.append(VisualObservation.model_validate_json(failed.model_dump_json()))
        assert observe(session, history, "different probe", series_ref=other.reference) == failed
        assert events[-2:] == [("open", other.reference), ("close", other.reference)]
        assert _ct_ids(history, None) == {"CT1"}
        assert ct_view_status(session.series_info, "呼气相", history)[0] == "annotated_present"
        assert "调阅失败" in format_observations(history)
        scope = visual_review_scope(session.series_info, history)
        assert "空间坐标" in scope and "可另行调阅" not in scope
        assert observe(session, history, "reopen", overview=True).obs_id == "CT3"
        assert events[-1] == ("open", primary)
    with pytest.raises(RuntimeError):
        session.reader()
