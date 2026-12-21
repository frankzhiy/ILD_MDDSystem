"""风湿免疫专科 Agent 命令行试跑入口（支持 CaseViews JSON 或 ild-record/3.1 JSON）。"""

from __future__ import annotations

import argparse
from pathlib import Path

from agents.rheumatology_agent.agent import run_rheumatology_review
from configs.llm_config import load_llm_config
from intake.run import load_case_views


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run rheumatology specialist initial review on a CaseViews or ild-record/3.1 JSON file."
    )
    parser.add_argument(
        "input_file",
        type=Path,
        help="Path to CaseViews JSON or ild-record/3.1 JSON file.",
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
    parser.add_argument("--json", action="store_true", help="Print full RheumatologyRunResult as JSON.")
    args = parser.parse_args()

    views = load_case_views(
        args.input_file,
        case_id_override=args.case_id,
    )
    case_id = views.case_id
    cfg = load_llm_config(
        "rheumatology",
        config_path=args.config,
        model=args.model,
        temperature=args.temperature,
        reasoning_effort=args.reasoning_effort,
        max_tokens=args.max_tokens,
        max_steps=args.max_steps,
    )
    run_result = run_rheumatology_review(case_id, views.rheumatology_view, config=cfg)

    if args.json:
        print(run_result.model_dump_json(indent=2))
        return

    print("=== Rheumatology SpecialistOpinion ===")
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
