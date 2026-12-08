"""Intake 命令行入口。"""

from __future__ import annotations

import argparse
from pathlib import Path

from configs.llm_config import load_llm_config
from intake.run import run_intake
from schemas.case_views import CaseInput


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Intake extraction and view isolation.")
    parser.add_argument("case_file", type=Path, help="Path to clinical case .txt file.")
    parser.add_argument("--case-id", help="Optional case ID (defaults to file stem).")
    parser.add_argument("--hrct-dicom", default=None, help="Optional 3D HRCT DICOM directory path.")
    parser.add_argument("--config", type=Path, default=None, help="Path to llm.yaml config.")
    parser.add_argument("--model", default=None, help="Override APIYI model name.")
    parser.add_argument("--temperature", type=float, default=None, help="Override sampling temperature.")
    parser.add_argument("--max-tokens", type=int, default=None, help="Override max output tokens.")
    parser.add_argument("--cache-dir", type=Path, default=None, help="Optional cache directory.")
    parser.add_argument("--force-refresh", action="store_true", help="Ignore existing cache.")
    args = parser.parse_args()

    case_id = args.case_id or args.case_file.stem
    case_input = CaseInput(
        case_id=case_id,
        raw_text=args.case_file.read_text(encoding="utf-8"),
        hrct_dicom_path=args.hrct_dicom,
    )
    cfg = load_llm_config(
        "intake",
        config_path=args.config,
        model=args.model,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
    )
    intake, views = run_intake(
        case_input,
        config=cfg,
        cache_dir=args.cache_dir,
        force_refresh=args.force_refresh,
    )
    print("=== IntakeRecord ===")
    print(intake.model_dump_json(indent=2))
    print("\n=== CaseViews ===")
    print(views.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
