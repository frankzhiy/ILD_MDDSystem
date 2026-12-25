"""MDD 最终双层输出、统一评测指标与全链路运行留痕契约。"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, field_validator, model_validator

from schemas.metacognition import MetaAudit
from schemas.protocol import PROTOCOL, ProtocolId
from schemas.case_views import CaseId, CaseViews
from schemas.mdd_state import (
    AblationMode,
    ArbitrationRoundRecord,
    ConflictRecord,
    DiagnosticConclusion,
    EstablishedPhenotype,
    GatingDecision,
    GlobalEvidenceGap,
    MergedEvidenceSummary,
    ResolvedFalseGap,
)
from schemas.radiology_reading import HRCTPattern, HRCTReadingRecord
from schemas.specialist_opinion import SpecialistOpinion, Specialty
from tools.ct_input import DicomSeriesInfo, research_series
from tools.ct_quant.schema import CTQuantRecord
from schemas.ct_observation import VisualObservation
from tools.ct_reader.dicom import CTSeriesInfo
from tools.ragflow.retrieve import RetrievalResult


class LLMCallMetrics(BaseModel):
    """单次 Agent LLM 调用的耗时、步数、重试与 Token 用量统计。"""

    label: str
    restored: bool = False
    shared_from: AblationMode | None = None
    elapsed_seconds: float = 0.0
    requests: int = 0
    tool_calls: int = 0
    retries: int = 0
    retry_reasons: list[str] = Field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    cache_read_tokens: int = 0


class MDDRunMetrics(BaseModel, extra="forbid"):
    """五组会诊统一口径的运行效率与证据收敛指标。"""

    protocol: ProtocolId = PROTOCOL
    action_batches: int | None = Field(default=None, ge=0, exclude_if=lambda v: v is None)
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
    llm_calls: list[LLMCallMetrics] = Field(default_factory=list)
    total_llm_requests: int = 0
    new_llm_requests: int = 0
    total_llm_retries: int = 0
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_reasoning_tokens: int = 0


class MDDDecision(GatingDecision, extra="forbid"):
    """定稿沿用主持人裁决一致性约束。生成报告后写入运行指标。"""

    protocol: ProtocolId = PROTOCOL
    case_id: CaseId
    pair_id: str | None = None
    ablation_mode: AblationMode
    conclusions: list[DiagnosticConclusion | EstablishedPhenotype] = Field(default_factory=list)
    pattern_choice: str | None = None
    pattern_reason: str = ""
    pattern_fact_ids: list[str] = Field(default_factory=list)
    working_pattern: HRCTPattern | None = None
    pattern_components: list[HRCTPattern] = Field(default_factory=list)
    metrics: MDDRunMetrics | None = None
    unresolved_conflicts: list[ConflictRecord] = Field(
        default_factory=list, description="证据合并时保留的分歧。当前影响记录当时的判断，终判的取舍见理由与结论。",
    )
    resolved_conflicts: list[ConflictRecord] = Field(default_factory=list, description="证据合并时已消解的分歧。")
    resolved_false_gaps: list[ResolvedFalseGap] = Field(default_factory=list)
    pending_gaps: list[GlobalEvidenceGap] = Field(default_factory=list)
    true_gaps: list[GlobalEvidenceGap] = Field(default_factory=list)
    cited_guideline_ids: list[str] = Field(default_factory=list)
    narrative_report_md: str

    @model_validator(mode="after")
    def _check_conflicts(self) -> MDDDecision:
        if self.metrics and (
            self.metrics.protocol != self.protocol or self.metrics.ablation_mode != self.ablation_mode
        ):
            raise ValueError("决策与指标协议或组别不一致")
        if self.final_stage == 3 and any(c.is_core for c in self.unresolved_conflicts):
            raise ValueError("未解核心分歧不能进入 Stage 3")
        if self.treatment_guidance is not None:
            ids = {c.chunk_id for c in self.treatment_guidance.cited_guidelines}
            if any(m.chunk_id not in ids for m in self.treatment_guidance.medications):
                raise ValueError("每项药物方案都须绑定已引用的用药指南")
        return self


class MDDTrace(BaseModel, extra="forbid"):
    """单次病例会诊的完整可复现留痕档案。"""

    run_id: str
    pair_id: str | None = None
    timestamp: str
    case_id: CaseId
    ablation_mode: AblationMode
    llm_metadata: dict[str, dict[str, Any]] = Field(default_factory=dict)
    tool_metadata: dict[str, dict[str, Any]] = Field(default_factory=dict)
    ct_series: DicomSeriesInfo | CTSeriesInfo | None = None
    ct_quant: CTQuantRecord | None = None
    # 仅记录已内嵌的图像及其校验值，不存储质控图路径或额外图像副本。
    qc_uri_sha256: dict[str, str] = Field(default_factory=dict)
    case_views: CaseViews
    initial_opinions: dict[Specialty, SpecialistOpinion]
    latest_opinions: dict[Specialty, SpecialistOpinion]
    radiology_reading_latest: HRCTReadingRecord | None = None
    arbitration_rounds: list[ArbitrationRoundRecord] = Field(default_factory=list)
    conflicts: list[ConflictRecord] = Field(default_factory=list)
    merged_evidence: MergedEvidenceSummary
    protocol: ProtocolId
    task_digest: str | None = Field(default=None, pattern="^[a-f0-9]{64}$", exclude_if=lambda v: v is None)
    metacognition: MetaAudit
    raw_ct_observations: list[VisualObservation] = Field(default_factory=list)
    retrieval_traces_by_role: dict[str, list[RetrievalResult]] = Field(default_factory=dict)
    decision: MDDDecision
    metrics: MDDRunMetrics

    @field_validator("ct_series")
    @classmethod
    def _research_series(cls, value: CTSeriesInfo | None) -> CTSeriesInfo | None:
        return research_series(value) if value else None

    @model_validator(mode="after")
    def _attach_metrics(self) -> MDDTrace:
        from mdd_orchestrator.meta_audit import verify_trace
        from mdd_orchestrator.meta_final import verify_delivery

        if (any(x.ablation_mode != self.ablation_mode or x.protocol != self.protocol
                for x in (self.decision, self.metrics))
                or self.case_id != self.decision.case_id or self.case_id != self.case_views.case_id
                or self.decision.pair_id is not None and self.decision.pair_id != self.pair_id
                or self.decision.metrics is not None and (
                    self.decision.metrics != self.metrics or self.decision.pair_id != self.pair_id
                )):
            raise ValueError("协议、决策、配对身份或运行记录不一致")
        verify_trace(self)
        verify_delivery(self)
        self.decision = self.decision.model_copy(update={"metrics": self.metrics, "pair_id": self.pair_id})
        return self
