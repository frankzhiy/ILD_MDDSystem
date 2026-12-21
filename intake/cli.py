"""Intake 命令行入口（确定性解析 ild-record/3.1 JSON 并输出非对称隔离视图）。"""

from __future__ import annotations

import argparse
from pathlib import Path

from intake.run import load_case_input, run_intake


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Parse an ild-record/3.1 JSON file and build asymmetric CaseViews."
    )
    parser.add_argument("case_file", type=Path, help="Path to ild-record/3.1 .json file.")
    parser.add_argument("--case-id", default=None, help="Optional case ID override.")
    parser.add_argument("--hrct-dicom", default=None, help="Optional 3D HRCT DICOM directory path.")
    args = parser.parse_args()

    case_input = load_case_input(
        args.case_file,
        hrct_dicom_path=args.hrct_dicom,
        case_id=args.case_id,
    )
    record, views = run_intake(case_input)
    print("=== StructuredCaseRecord ===")
    print(record.model_dump_json(indent=2))
    print("\n=== CaseViews ===")
    print(views.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
