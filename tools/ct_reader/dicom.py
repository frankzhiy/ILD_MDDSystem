"""DICOM 扫描、序列优选、NIfTI 转换与确定性影像指纹计算。"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import re
from subprocess import run

from dcm2niix import bin_path
from nibabel import load as load_nifti
from numpy import cross
from pydantic import BaseModel
from pydicom import dcmread
from pydicom.errors import InvalidDicomError
from pydicom.multival import MultiValue

_DICOM_TAGS = [
    "Modality",
    "SeriesInstanceUID",
    "WindowCenter",
    "WindowWidth",
    "ImageType",
    "ImageOrientationPatient",
    "SliceThickness",
    "NumberOfFrames",
    "PatientID",
    "IssuerOfPatientID",
    "PatientName",
    "StudyInstanceUID",
    "StudyDate",
    "ConvolutionKernel",
]
_KERNEL_PRIORITY_RE = re.compile(r"LUNG|SHARP|BONE", re.I)


class CTSeriesInfo(BaseModel):
    """单个 3D CT 序列的技术元数据。"""

    label: str
    thickness: str
    patient_key: tuple[str, str]
    patient_name: str
    study_uid: str
    study_date: str
    kernel: str = ""
    frames: int = 0
    source_path: str = ""


@dataclass
class CTSeriesStack:
    """单个 3D CT 序列的元数据与 DICOM 文件路径列表。"""

    info: CTSeriesInfo
    paths: list[Path] = field(default_factory=list)


@dataclass
class StudyEntry:
    """按患者与检查汇总的一组 CT 序列。"""

    patient_name: str
    patient_key: tuple[str, str]
    study_uid: str
    study_date: str
    series: list[CTSeriesStack]


def plane_name(orientation: tuple[float, ...]) -> str:
    """根据 ImageOrientationPatient 判断扫描方位。"""
    if len(orientation) != 6:
        return "方向未标注"
    normal = abs(cross(orientation[:3], orientation[3:]))
    axis = int(normal.argmax())
    return ("矢状位", "冠状位", "轴位")[axis] if normal[axis] >= 0.97 else "斜位"


def display_window(center: object, width: object) -> str:
    """根据默认窗宽窗位判定肺窗或软组织窗。"""
    if isinstance(center, MultiValue):
        center = next(iter(center), None)
    if isinstance(width, MultiValue):
        width = next(iter(width), None)
    if center in (None, "") or not width:
        return ""
    center_val = float(center)
    width_val = float(width)
    if -800 <= center_val <= -400 and 1000 <= width_val <= 2000:
        return "肺窗"
    if 0 <= center_val <= 100 and 200 <= width_val <= 500:
        return "软组织窗"
    return ""


def scan_series(root: Path) -> list[CTSeriesStack]:
    """扫描指定目录下的可用 3D CT 序列（跳过定位像与单帧序列）。"""
    resolved_root = Path(root).expanduser().resolve()
    if not resolved_root.exists():
        raise FileNotFoundError(f"CT 影像目录不存在: {resolved_root}")

    stacks: dict[tuple[str, str, tuple[float, ...]], CTSeriesStack] = {}
    for path in sorted(resolved_root.rglob("*")):
        if not path.is_file() or path.name.startswith("."):
            continue
        try:
            tags = dcmread(path, stop_before_pixels=True, specific_tags=_DICOM_TAGS)
        except InvalidDicomError:
            continue

        study_uid = tags.get("StudyInstanceUID")
        series_uid = tags.get("SeriesInstanceUID")
        if tags.get("Modality") != "CT" or not study_uid or not series_uid:
            continue

        image_type = tags.get("ImageType", [])
        if {"LOCALIZER", "SCOUT"}.intersection(image_type):
            continue

        orientation = tuple(
            round(float(value), 4) for value in tags.get("ImageOrientationPatient", [])
        )
        key = (str(study_uid), str(series_uid), orientation)
        if key not in stacks:
            plane = plane_name(orientation)
            if {"MPR", "REFORMATTED"}.intersection(image_type):
                plane += "重建"
            window = display_window(tags.get("WindowCenter"), tags.get("WindowWidth"))
            thickness = tags.get("SliceThickness")
            patient_id = str(tags.get("PatientID") or "")
            issuer = str(tags.get("IssuerOfPatientID") or "")
            patient_name = str(tags.get("PatientName") or "").replace("^", " ").strip()
            study_date = str(tags.get("StudyDate") or "")
            formatted_date = (
                f"{study_date[:4]}-{study_date[4:6]}-{study_date[6:]}"
                if len(study_date) >= 8
                else (study_date or "日期未填写")
            )
            info = CTSeriesInfo(
                label=f"{plane} · {window}" if window else plane,
                thickness=f"{float(thickness):g}" if thickness else "",
                patient_key=(patient_id, issuer if patient_id else str(study_uid)),
                patient_name=patient_name or "姓名未填写",
                study_uid=str(study_uid),
                study_date=formatted_date,
                kernel=str(tags.get("ConvolutionKernel") or ""),
                source_path=str(resolved_root),
            )
            stacks[key] = CTSeriesStack(info=info)

        stack = stacks[key]
        stack.paths.append(path)
        stack.info.frames += int(tags.get("NumberOfFrames") or 1)

    return [stack for stack in stacks.values() if stack.info.frames > 1]


def group_studies(stacks: Sequence[CTSeriesStack]) -> list[StudyEntry]:
    """按患者与检查 UID 对序列进行确定性分组排序。"""
    grouped: dict[tuple[tuple[str, str], str], StudyEntry] = {}
    for stack in stacks:
        key = (stack.info.patient_key, stack.info.study_uid)
        if key not in grouped:
            grouped[key] = StudyEntry(
                patient_name=stack.info.patient_name,
                patient_key=stack.info.patient_key,
                study_uid=stack.info.study_uid,
                study_date=stack.info.study_date,
                series=[],
            )
        grouped[key].series.append(stack)

    return sorted(
        grouped.values(),
        key=lambda item: (item.patient_name, item.study_date, item.study_uid),
    )


def select_best_series(stacks: Sequence[CTSeriesStack]) -> CTSeriesStack:
    """自动优选最适合 3D VLM 阅片的原生薄层肺窗轴位序列。"""
    if not stacks:
        raise ValueError("未找到可用的 3D CT 序列")

    def priority(stack: CTSeriesStack) -> tuple[bool, float, bool, bool, int]:
        info = stack.info
        return (
            "轴位" in info.label and "重建" not in info.label,
            -float(info.thickness or "inf"),
            bool(_KERNEL_PRIORITY_RE.search(info.kernel)),
            "肺窗" in info.label,
            info.frames,
        )

    return max(stacks, key=priority)


def convert_series_to_nifti(stack: CTSeriesStack, directory: Path) -> Path:
    """将选定的 DICOM 序列转为单一三维 NIfTI 文件。"""
    dicom_dir = directory / "dicom"
    dicom_dir.mkdir(parents=True, exist_ok=True)
    for index, path in enumerate(stack.paths):
        (dicom_dir / f"{index:06}.dcm").symlink_to(path)

    result = run(
        [bin_path, "-g", "i", "-b", "n", "-z", "y", "-f", "scan", "-o", str(directory), str(dicom_dir)],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise ValueError(
            f"DICOM 转换失败，请检查所选序列是否完整: {result.stderr.strip() or result.stdout.strip()}"
        )

    volumes: list[Path] = []
    for volume in sorted(directory.glob("*.nii.gz")):
        shape = load_nifti(volume).shape
        if len(shape) == 3 and min(shape) > 1:
            volumes.append(volume)

    if len(volumes) == 1:
        return volumes[0]

    # dcm2niix may write both the original stack and a geometry-corrected copy.
    corrected = [volume for volume in volumes if volume.name.startswith(("scan_Eq", "scan_Tilt"))]
    if len(volumes) == 2 and directory / "scan.nii.gz" in volumes and len(corrected) == 1:
        return corrected[0]

    raise ValueError("所选序列未转换出一份独立的三维 CT 容积，请检查序列完整性。")


def compute_image_fingerprint(
    image_path: Path,
    stack: CTSeriesStack | None = None,
) -> str:
    """为 NIfTI 文件或 DICOM 序列生成确定性 SHA-256 指纹用于缓存键。"""
    if stack is None:
        resolved = image_path.resolve()
        stat = resolved.stat()
        payload = {
            "kind": "nifti",
            "name": resolved.name,
            "size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
        }
    else:
        files_meta = []
        for path in sorted(stack.paths):
            stat = path.stat()
            files_meta.append([path.name, stat.st_size, stat.st_mtime_ns])
        payload = {
            "kind": "dicom_series",
            "study_uid": stack.info.study_uid,
            "frames": stack.info.frames,
            "thickness": stack.info.thickness,
            "kernel": stack.info.kernel,
            "files": files_meta,
        }
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()
