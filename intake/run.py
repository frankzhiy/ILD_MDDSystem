"""Intake 全流程：抽取 → 确定性投影。"""

from __future__ import annotations

from pathlib import Path

from pydantic_ai.models import Model

from configs.llm_config import LLMConfig, LLMParams
from intake.extract import extract_intake_record
from intake.project import build_case_views
from schemas.case_views import CaseInput, CaseViews, IntakeRecord


def run_intake(
    case_input: CaseInput,
    *,
    model: Model | None = None,
    config: LLMConfig | LLMParams | None = None,
    cache_dir: Path | None = None,
    force_refresh: bool = False,
) -> tuple[IntakeRecord, CaseViews]:
    """抽取 IntakeRecord 并投影出隔离后的 CaseViews。"""
    intake = extract_intake_record(
        case_input,
        model=model,
        config=config,
        cache_dir=cache_dir,
        force_refresh=force_refresh,
    )
    return intake, build_case_views(case_input, intake)
