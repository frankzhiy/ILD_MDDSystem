"""Intake 全流程：加载 ild-record/3.1 JSON → 确定性脱敏解析 → 非对称视图投影。"""

from __future__ import annotations

import json
from pathlib import Path

from intake.parse import parse_ild_record
from intake.project import build_case_views
from schemas.case_views import CaseInput, CaseViews, StructuredCaseRecord, anonymous_case_id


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
    resolved_id = case_id or str(payload.get("record_id") or "").strip()
    if not resolved_id:
        resolved_id = json.dumps(payload, ensure_ascii=False, sort_keys=True)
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
    """专科 CLI 共用入口，外部视图和显式编号使用同一脱敏规则。"""
    payload = json.loads(input_file.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("输入 JSON 顶层必须是对象")
    if "schema" in payload:
        return run_intake(case_from_payload(payload, case_id=case_id_override))[1]
    views = CaseViews.model_validate(payload)
    if case_id_override:
        views.case_id = anonymous_case_id(case_id_override)
    return views
