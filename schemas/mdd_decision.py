"""MDD 最终双层输出、统一评测指标与全链路运行留痕契约。"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from schemas.case_views import CaseViews
from schemas.mdd_state import (
    AblationMode,
    ArbitrationRoundRecord,
    ConflictRecord,
    DecisionStage,
    DiagnosticConclusion,
    GlobalEvidenceGap,
    MergedEvidenceSummary,
    RecommendedWorkup,
    ResolvedFalseGap,
)
from schemas.specialist_opinion import GuidelineCitation, SpecialistOpinion, Specialty
from tools.ct_input import DicomSeriesInfo
from tools.ct_quant.schema import CTQuantRecord
from tools.ct_reader.cache import CTObservationRecord
from tools.ct_reader.dicom import CTSeriesInfo
from tools.ragflow.retrieve import RetrievalResult


class MDDDecision(BaseModel):
    """面向自动评测与临床盲评的最终双层输出。"""

    case_id: str
    ablation_mode: AblationMode
    final_stage: DecisionStage
    stage_rationale: str
    stage_cited_guidelines: list[GuidelineCitation] = Field(default_factory=list)
    conclusions: list[DiagnosticConclusion] = Field(default_factory=list)
    recommended_workups: list[RecommendedWorkup] = Field(default_factory=list)
    unresolved_conflicts: list[ConflictRecord] = Field(default_factory=list)
    resolved_conflicts: list[ConflictRecord] = Field(default_factory=list)
    resolved_false_gaps: list[ResolvedFalseGap] = Field(default_factory=list)
    pending_gaps: list[GlobalEvidenceGap] = Field(default_factory=list)
    true_gaps: list[GlobalEvidenceGap] = Field(default_factory=list)
    cited_guideline_ids: list[str] = Field(default_factory=list)
    narrative_report_md: str


class MDDRunMetrics(BaseModel):
    """四组消融模式统一口径的运行效率与证据收敛指标。"""

    ablation_mode: AblationMode
    active_specialties: list[Specialty]
    has_hrct: bool
    arbitration_rounds_used: int
    recheck_calls_by_specialty: dict[Specialty, int] = Field(default_factory=dict)
    ct_probes_pass1: int = 0
    ct_probes_pass2: int = 0
    rag_calls_by_role: dict[str, int] = Field(default_factory=dict)
    unique_guidelines_cited: int = 0
    conflicts_identified: int = 0
    conflicts_resolved: int = 0
    conflicts_unresolved: int = 0
    false_gaps_resolved: int = 0
    pending_gaps_count: int = 0
    true_gaps_count: int = 0
    elapsed_seconds_by_node: dict[str, float] = Field(default_factory=dict)
    total_elapsed_seconds: float = 0.0


class MDDTrace(BaseModel):
    """单次病例会诊的完整可复现留痕档案。"""

    run_id: str
    timestamp: str
    case_id: str
    ablation_mode: AblationMode
    llm_metadata: dict[str, dict[str, Any]] = Field(default_factory=dict)
    ct_series: DicomSeriesInfo | CTSeriesInfo | None = None
    ct_quant: CTQuantRecord | None = None
    case_views: CaseViews
    initial_opinions: dict[Specialty, SpecialistOpinion]
    latest_opinions: dict[Specialty, SpecialistOpinion]
    arbitration_rounds: list[ArbitrationRoundRecord] = Field(default_factory=list)
    conflicts: list[ConflictRecord] = Field(default_factory=list)
    merged_evidence: MergedEvidenceSummary
    raw_ct_observations: list[CTObservationRecord] = Field(default_factory=list)
    retrieval_traces_by_role: dict[str, list[RetrievalResult]] = Field(default_factory=dict)
    decision: MDDDecision
    metrics: MDDRunMetrics
