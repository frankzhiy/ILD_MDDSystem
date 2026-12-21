"""RAGFlow 指南检索命令行工具。"""

from __future__ import annotations

import argparse
from pathlib import Path

from configs.ragflow_config import load_ragflow_config
from tools.ragflow.retrieve import RagFlowRetriever, RetrievalFilter


def main() -> None:
    parser = argparse.ArgumentParser(description="Query ILD guidelines from local RAGFlow.")
    parser.add_argument("query", help="Clinical question or terminology query.")
    parser.add_argument(
        "--disease-domain",
        action="append",
        dest="disease_domains",
        default=None,
        help="Filter by disease_domains (repeatable).",
    )
    parser.add_argument(
        "--special-scenario",
        action="append",
        dest="special_scenarios",
        default=None,
        help="Filter by special_scenarios (repeatable).",
    )
    parser.add_argument(
        "--clinical-stage",
        action="append",
        dest="clinical_stages",
        default=None,
        help="Filter by clinical_stages (repeatable; treatment/monitoring/support stages require --allow-treatment).",
    )
    parser.add_argument(
        "--allow-treatment",
        action="store_true",
        help="Unlock treatment, monitoring, and support/referral guideline stages.",
    )
    parser.add_argument(
        "--population",
        choices=("adult", "pediatric"),
        default="adult",
        help="Target population guard (default: adult).",
    )
    parser.add_argument("--page-size", type=int, default=None, help="Max chunks returned.")
    parser.add_argument(
        "--similarity-threshold",
        type=float,
        default=None,
        help="Minimum similarity threshold (0.0-1.0).",
    )
    parser.add_argument(
        "--vector-weight",
        type=float,
        default=None,
        help="Vector similarity weight in hybrid search (0.0-1.0).",
    )
    parser.add_argument("--config", type=Path, default=None, help="Path to ragflow.yaml config.")
    parser.add_argument("--json", action="store_true", help="Print structured JSON output.")
    args = parser.parse_args()

    cfg = load_ragflow_config(
        config_path=args.config,
        page_size=args.page_size,
        similarity_threshold=args.similarity_threshold,
        vector_similarity_weight=args.vector_weight,
    )
    filt = RetrievalFilter(
        disease_domains=args.disease_domains,
        special_scenarios=args.special_scenarios,
        clinical_stages=args.clinical_stages,
        allow_treatment_stages=args.allow_treatment,
        population_group=args.population,
    )
    with RagFlowRetriever(cfg) as retriever:
        result = retriever.retrieve(args.query, filt)

    if args.json:
        print(result.model_dump_json(indent=2))
    else:
        print(result.format_for_agent())


if __name__ == "__main__":
    main()
