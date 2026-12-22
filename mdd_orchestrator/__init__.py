"""Team-level orchestration, Chair, mechanisms B/C, and deterministic MDD workflow."""

from mdd_orchestrator.chair import (
    BaselineGatingRunResult,
    ChairArbitrationPlan,
    ChairArbitrationRunResult,
    EvidenceMergeRunResult,
    run_baseline_gating,
    run_chair_arbitration,
    run_evidence_merge,
)
from mdd_orchestrator.html_renderer import render_mdd_html
from mdd_orchestrator.reporter import (
    format_run_stem,
    generate_narrative_report,
    save_mdd_outputs,
)
from mdd_orchestrator.workflow import run_mdd_workflow

__all__ = [
    "BaselineGatingRunResult",
    "ChairArbitrationPlan",
    "ChairArbitrationRunResult",
    "EvidenceMergeRunResult",
    "format_run_stem",
    "generate_narrative_report",
    "render_mdd_html",
    "run_baseline_gating",
    "run_chair_arbitration",
    "run_evidence_merge",
    "run_mdd_workflow",
    "save_mdd_outputs",
]
