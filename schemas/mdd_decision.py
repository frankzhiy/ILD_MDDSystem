"""MDD 最终双层输出、统一评测指标与全链路运行留痕契约。"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from schemas.decision_review import DecisionReview
from schemas.process_review import ProcessReview, change_sources, current_sources
from schemas.belief import BeliefAudit
from schemas.consensus import ConsensusAudit
from schemas.deliberation import Comparison, IntegrationAudit, RevisionAudit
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
    llm_calls: list[LLMCallMetrics] = Field(default_factory=list)
    total_llm_requests: int = 0
    new_llm_requests: int = 0
    total_llm_retries: int = 0
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_reasoning_tokens: int = 0


class MDDDecision(GatingDecision):
    """定稿沿用主持人裁决一致性约束。生成报告后写入运行指标。"""

    case_id: CaseId
    pair_id: str | None = None
    ablation_mode: AblationMode
    conclusions: list[DiagnosticConclusion | EstablishedPhenotype] = Field(default_factory=list)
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
        if self.final_stage == 3 and any(c.is_core for c in self.unresolved_conflicts):
            raise ValueError("未解核心分歧不能进入 Stage 3")
        if self.treatment_guidance is not None:
            ids = {c.chunk_id for c in self.treatment_guidance.cited_guidelines}
            if any(m.chunk_id not in ids for m in self.treatment_guidance.medications):
                raise ValueError("每项药物方案都须绑定已引用的用药指南")
        return self


class MDDTrace(BaseModel):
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
    radiology_reading_initial: HRCTReadingRecord | None = None
    radiology_reading_latest: HRCTReadingRecord | None = None
    arbitration_rounds: list[ArbitrationRoundRecord] = Field(default_factory=list)
    conflicts: list[ConflictRecord] = Field(default_factory=list)
    merged_evidence: MergedEvidenceSummary
    protocol: str | None = None
    replayed_from: str | None = Field(default=None, pattern="^[0-9a-f]{64}$", description="常规讨论来源文件摘要")
    discussion_opinions: dict[Specialty, SpecialistOpinion] | None = None
    integration: IntegrationAudit | None = None
    revision: RevisionAudit | None = None
    decision_review: DecisionReview | None = None
    consensus: ConsensusAudit | None = Field(default=None, exclude_if=lambda value: value is None)
    merge_comparison: Comparison | None = Field(default=None, exclude_if=lambda value: value is None)
    decision_comparison: Comparison | None = Field(default=None, exclude_if=lambda value: value is None)
    belief: BeliefAudit | None = Field(default=None, exclude_if=lambda value: value is None)
    forecast_timing: Literal["prospective", "masked_replay"] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    process_review: ProcessReview | None = Field(default=None, exclude_if=lambda value: value is None)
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
        process = self.process_review
        if (self.protocol == "deliberation-10") != (process is not None):
            raise ValueError("过程核查与协议版本不一致")
        if process:
            if ("B" in self.ablation_mode) != bool(process.dissent) or (
                ("C" in self.ablation_mode) != bool(process.reconsideration)
            ):
                raise ValueError("过程核查与实际分组不符")
            process.check_responses(process.merge)
            process.check_responses(process.decision)
            sources = current_sources(self) if process.dissent else {}
            recipients = {r.target_specialty for rnd in self.arbitration_rounds
                          if rnd.round_source == "revision" for r in rnd.responses}
            if recipients and not process.reconsideration:
                raise ValueError("未启用复议时不可混入复议回执")
            if process.reconsideration:
                if sorted(x.role for x in process.reconsideration.changes) != sorted(recipients):
                    raise ValueError("复议比较与实际接收科不一致")
                sources.update(change_sources(self, self.discussion_opinions or {}))
            if any(sources.get(key) != passage for key, passage in process.passages.items()):
                raise ValueError("核查引文与实际发言或复议材料不符")
        if self.protocol == "deliberation-11":
            self._check_interventions()
        elif any((self.consensus, self.merge_comparison, self.decision_comparison, self.belief, self.forecast_timing)):
            raise ValueError("不能将第十一版干预写入其他版本")
        if self.protocol:
            review = self.decision_review
            if self.protocol == "deliberation-8":
                if not review or self.integration or self.revision:
                    raise ValueError("同稿复审必须独立留痕，不可混用其他干预记录")
                if sorted(x.point for x in review.answers) != sorted(review.points()):
                    raise ValueError("核查项与主持人回应不对应")
                if set(review.sources) != {key for p in review.points().values() for key in p.sources}:
                    raise ValueError("核查引用的材料与记录不对应")
            elif review is not None:
                raise ValueError("仅同稿复审使用 decision_review")
            if ("B" in self.ablation_mode) != bool(review.attribution if review else self.integration) or (
                ("C" in self.ablation_mode) != bool(review.update if review else self.revision)
            ):
                raise ValueError("分组与实际机制记录不一致")
            if self.decision.ablation_mode != self.ablation_mode or self.metrics.ablation_mode != self.ablation_mode:
                raise ValueError("决策、指标和记录的分组不一致")
        self.decision = self.decision.model_copy(update={"metrics": self.metrics, "pair_id": self.pair_id})
        return self

    def _check_interventions(self) -> None:
        from mdd_orchestrator.belief import verify_belief
        from mdd_orchestrator.consensus import verify_consensus
        from mdd_orchestrator.mechanism_c import verify_propagation

        b, c = "B" in self.ablation_mode, "C" in self.ablation_mode
        if b != bool(self.consensus) or c != bool(self.belief) or c != bool(self.forecast_timing):
            raise ValueError("分组与证据综合或判断更新状态不一致")
        if self.consensus:
            verify_consensus(self, self.consensus)
        compared = bool(self.consensus and self.consensus.preliminary)
        if any(bool(item) != compared for item in (self.merge_comparison, self.decision_comparison)):
            raise ValueError("首次综合与后续取舍不配对")
        if self.belief:
            verify_belief(self, self.belief)
            verify_propagation(self.revision, self.belief)
        elif any(r.round_source == "revision" for r in self.arbitration_rounds):
            raise ValueError("非 C 组不可混入复议")
        for call in self.metrics.llm_calls:
            if (not c and call.label.startswith("independent:anticipate:")) or (
                not b and call.label == "chair:evidence_first"
            ):
                raise ValueError("未启用的机制出现在调用记录中")
