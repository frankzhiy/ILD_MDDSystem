"""影像专科 Agent 非交互式命令行试跑入口（支持 *_views.json、大病历现跑 intake 或直接传入 --dicom）。"""

from __future__ import annotations

import argparse
from pathlib import Path

from agents.radiology_agent.agent import run_radiology_review
from configs.ct_quant_config import load_ct_quant_config
from configs.ct_reader_config import load_ct_reader_config
from configs.llm_config import load_llm_config
from intake.run import run_intake
from schemas.case_views import BaseAnchors, CaseInput, CaseViews, RadiologyView
from tools.ct_metadata import format_scan_metadata
from tools.ct_quant import format_quant_for_prompt


def _load_radiology_view(
    input_file: Path | None,
    *,
    dicom_path: Path | None,
    case_id_override: str | None,
    age: str | None,
    sex: str | None,
    bmi: str | None,
    intake_cache_dir: Path | None,
    force_refresh_intake: bool,
) -> tuple[str, RadiologyView]:
    if input_file is None:
        assert dicom_path is not None
        case_id = case_id_override or dicom_path.resolve().name
        view = RadiologyView(
            base_anchors=BaseAnchors(age=age, sex=sex, bmi=bmi),
            hrct_dicom_path=str(dicom_path),
        )
        return case_id, view

    raw_text = input_file.read_text(encoding="utf-8")
    if input_file.suffix.lower() == ".json":
        views = CaseViews.model_validate_json(raw_text)
        case_id = case_id_override or views.case_id
        view = views.radiology_view
    else:
        case_id = case_id_override or input_file.stem
        case_input = CaseInput(
            case_id=case_id,
            raw_text=raw_text,
            hrct_dicom_path=str(dicom_path) if dicom_path is not None else None,
        )
        _, views = run_intake(
            case_input,
            cache_dir=intake_cache_dir,
            force_refresh=force_refresh_intake,
        )
        view = views.radiology_view

    if dicom_path is not None:
        view = view.model_copy(update={"hrct_dicom_path": str(dicom_path)})
    return case_id, view


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run radiology specialist initial review on a CaseViews JSON, case text, or CT DICOM directory."
    )
    parser.add_argument(
        "input_file",
        nargs="?",
        type=Path,
        default=None,
        help="Optional path to CaseViews JSON (e.g. outputs/intake/03_views.json) or raw case .txt file.",
    )
    parser.add_argument(
        "--dicom",
        type=Path,
        default=None,
        help="Optional CT DICOM directory or NIfTI file (.nii / .nii.gz).",
    )
    parser.add_argument("--case-id", default=None, help="Optional case ID override.")
    parser.add_argument("--age", default=None, help="Optional patient age anchor (used when input_file is omitted).")
    parser.add_argument("--sex", default=None, help="Optional patient sex anchor (used when input_file is omitted).")
    parser.add_argument("--bmi", default=None, help="Optional patient BMI anchor (used when input_file is omitted).")
    parser.add_argument("--config", type=Path, default=None, help="Path to llm.yaml config.")
    parser.add_argument("--ct-config", type=Path, default=None, help="Path to ct_reader.yaml config.")
    parser.add_argument("--quant-config", type=Path, default=None, help="Path to ct_quant.yaml config.")
    parser.add_argument("--model", default=None, help="Override APIYI model name.")
    parser.add_argument("--temperature", type=float, default=None, help="Override sampling temperature.")
    parser.add_argument(
        "--reasoning-effort",
        choices=("low", "medium", "high", "xhigh", "max"),
        default=None,
        help="Override reasoning effort for reasoning models.",
    )
    parser.add_argument("--max-tokens", type=int, default=None, help="Override max output tokens.")
    parser.add_argument("--max-steps", type=int, default=None, help="Override max request steps.")
    parser.add_argument("--no-ct-cache", action="store_true", help="Disable ct_reader disk cache.")
    parser.add_argument(
        "--intake-cache-dir",
        type=Path,
        default=None,
        help="Optional intake cache directory when input_file is a .txt file.",
    )
    parser.add_argument(
        "--force-refresh-intake",
        action="store_true",
        help="Ignore existing intake cache when input_file is a .txt file.",
    )
    parser.add_argument("--json", action="store_true", help="Print full RadiologyRunResult as JSON.")
    args = parser.parse_args()

    if args.input_file is None and args.dicom is None:
        parser.error("请至少提供 input_file 或 --dicom 之一。")

    case_id, view = _load_radiology_view(
        args.input_file,
        dicom_path=args.dicom,
        case_id_override=args.case_id,
        age=args.age,
        sex=args.sex,
        bmi=args.bmi,
        intake_cache_dir=args.intake_cache_dir,
        force_refresh_intake=args.force_refresh_intake,
    )
    cfg = load_llm_config(
        "radiology",
        config_path=args.config,
        model=args.model,
        temperature=args.temperature,
        reasoning_effort=args.reasoning_effort,
        max_tokens=args.max_tokens,
        max_steps=args.max_steps,
    )
    ct_cfg = load_ct_reader_config(config_path=args.ct_config)
    quant_cfg = load_ct_quant_config(config_path=args.quant_config)
    run_result = run_radiology_review(
        case_id,
        view,
        config=cfg,
        ct_config=ct_cfg,
        use_ct_cache=not args.no_ct_cache,
        quant_config=quant_cfg,
        use_quant_cache=not args.no_ct_cache,
    )

    if args.json:
        print(run_result.model_dump_json(indent=2))
        return

    if run_result.series is not None:
        print(format_scan_metadata(run_result.series, run_result.ct_trace, run_result.ct_quant))
    print("=== Radiology SpecialistOpinion ===")
    print(run_result.opinion.model_dump_json(indent=2))
    if run_result.ct_quant is not None:
        print("\n=== CT Quantitative Measurements (Q1) ===")
        print(format_quant_for_prompt(run_result.ct_quant))
    print(f"\n=== CT Observation Trace ({len(run_result.ct_trace)} calls) ===")
    for obs in run_result.ct_trace:
        print(
            f"\n--- {obs.obs_id} | kind={obs.kind} | cached={obs.cached} | elapsed_s={obs.elapsed_s} ---"
        )
        print(f"Prompt: {obs.prompt}")
        print(obs.text)
    print(f"\n=== RAG Retrieval Trace ({len(run_result.retrieval_trace)} calls) ===")
    for idx, item in enumerate(run_result.retrieval_trace, start=1):
        print(
            f"\n--- Call {idx} | stage={item.applied_stage} | "
            f"docs={item.matched_document_count} | query={item.query!r} ---"
        )
        print(item.format_for_agent())


if __name__ == "__main__":
    main()
