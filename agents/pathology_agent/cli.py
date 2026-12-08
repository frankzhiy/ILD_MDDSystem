"""病理专科 Agent 命令行试跑入口（无已回报病理时按条件激活规则干净跳过）。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from agents.pathology_agent.agent import run_pathology_review
from configs.llm_config import load_llm_config
from intake.run import run_intake
from schemas.case_views import CaseInput, CaseViews


def _load_case_views(
    input_file: Path,
    *,
    case_id_override: str | None,
    intake_cache_dir: Path | None,
    force_refresh_intake: bool,
) -> tuple[str, CaseViews]:
    raw_text = input_file.read_text(encoding="utf-8")
    if input_file.suffix.lower() == ".json":
        views = CaseViews.model_validate_json(raw_text)
        return (case_id_override or views.case_id), views

    case_id = case_id_override or input_file.stem
    case_input = CaseInput(case_id=case_id, raw_text=raw_text)
    _, views = run_intake(
        case_input,
        cache_dir=intake_cache_dir,
        force_refresh=force_refresh_intake,
    )
    return case_id, views


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run conditional pathology specialist review on a CaseViews JSON or case text file."
    )
    parser.add_argument(
        "input_file",
        type=Path,
        help="Path to CaseViews JSON (e.g. outputs/intake/03_views.json) or raw case .txt file.",
    )
    parser.add_argument("--case-id", default=None, help="Optional case ID override.")
    parser.add_argument("--config", type=Path, default=None, help="Path to llm.yaml config.")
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
    parser.add_argument("--json", action="store_true", help="Print full PathologyRunResult or skip status as JSON.")
    args = parser.parse_args()

    case_id, views = _load_case_views(
        args.input_file,
        case_id_override=args.case_id,
        intake_cache_dir=args.intake_cache_dir,
        force_refresh_intake=args.force_refresh_intake,
    )
    if views.pathology_view is None:
        if args.json:
            print(
                json.dumps(
                    {
                        "case_id": case_id,
                        "activated": False,
                        "reason": "无已回报肺/纵隔组织病理记录，病理科按规范未激活",
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
            return
        print(f"=== Pathology Agent Skipped (case_id={case_id}) ===")
        print("该病例无已回报肺/纵隔组织病理记录，病理科按规范未激活。")
        return

    cfg = load_llm_config(
        "pathology",
        config_path=args.config,
        model=args.model,
        temperature=args.temperature,
        reasoning_effort=args.reasoning_effort,
        max_tokens=args.max_tokens,
        max_steps=args.max_steps,
    )
    run_result = run_pathology_review(case_id, views.pathology_view, config=cfg)

    if args.json:
        print(run_result.model_dump_json(indent=2))
        return

    print("=== Pathology SpecialistOpinion ===")
    print(run_result.opinion.model_dump_json(indent=2))
    print(f"\n=== RAG Retrieval Trace ({len(run_result.retrieval_trace)} calls) ===")
    for idx, item in enumerate(run_result.retrieval_trace, start=1):
        print(
            f"\n--- Call {idx} | stage={item.applied_stage} | "
            f"docs={item.matched_document_count} | query={item.query!r} ---"
        )
        print(item.format_for_agent())


if __name__ == "__main__":
    main()
