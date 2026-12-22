"""Intake 全流程：加载 ild-record/3.1 JSON → 确定性脱敏解析 → 非对称视图投影。"""

from __future__ import annotations

from collections.abc import Mapping
from hashlib import sha256
import json
from pathlib import Path
from typing import Any

from intake.parse import parse_ild_record
from intake.project import build_case_views
from schemas.case_views import CaseInput, CaseViews, StructuredCaseRecord, normalize_case_id


def resolve_case_id(
    payload: Mapping[str, Any],
    *,
    case_id: str | None = None,
) -> str:
    """确定性解析病例编号：显式覆盖 > 登记号 > record_id > 载荷哈希兜底（绝不读取姓名）。"""
    if case_id is not None and case_id.strip():
        return normalize_case_id(case_id)
    data = payload.get("data")
    if isinstance(data, Mapping):
        registration = data.get("registration")
        if isinstance(registration, Mapping):
            reg_no = registration.get("registration_number")
            if isinstance(reg_no, str) and reg_no.strip():
                return normalize_case_id(reg_no)
    record_id = payload.get("record_id")
    if isinstance(record_id, str) and record_id.strip():
        return normalize_case_id(record_id)
    digest = sha256(
        json.dumps(payload, ensure_ascii=False, sort_keys=True).encode()
    ).hexdigest()[:12]
    return f"ILD-{digest}"


def load_case_input(
    json_path: Path,
    *,
    hrct_dicom_path: str | None = None,
    case_id: str | None = None,
) -> CaseInput:
    """从磁盘加载 ild-record/3.1 JSON 并构造 CaseInput（不落盘缓存）。"""
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"病例 JSON 顶层必须是对象: {json_path}")
    return case_from_payload(payload, case_id=case_id, hrct_dicom_path=hrct_dicom_path)


def case_from_payload(
    payload: dict, *, case_id: str | None = None, hrct_dicom_path: str | None = None
) -> CaseInput:
    resolved_id = resolve_case_id(payload, case_id=case_id)
    return CaseInput(
        case_id=resolved_id,
        record_json=payload,
        hrct_dicom_path=hrct_dicom_path,
    )


def run_intake(case_input: CaseInput) -> tuple[StructuredCaseRecord, CaseViews]:
    """确定性解析 ild-record/3.1 并投影出非对称隔离的 CaseViews。"""
    record = parse_ild_record(case_input)
    return record, build_case_views(case_input, record)


def load_case_views(input_file: Path, *, case_id_override: str | None) -> CaseViews:
    """专科 CLI 共用入口，保留真实病例编号或显式覆盖编号。"""
    payload = json.loads(input_file.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("输入 JSON 顶层必须是对象")
    if "schema" in payload:
        return run_intake(case_from_payload(payload, case_id=case_id_override))[1]
    views = CaseViews.model_validate(payload)
    if case_id_override:
        views.case_id = normalize_case_id(case_id_override)
    return views
