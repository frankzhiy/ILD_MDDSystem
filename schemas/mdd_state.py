"""团队编排共享状态板、受控解封复核、全局证据合并与门控裁决契约。"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, Field, StringConstraints, model_validator

from schemas.case_views import CaseId
from schemas.radiology_reading import HRCTPattern, HRCTSignKey
from schemas.specialist_opinion import (
    GuidelineCitation,
    SpecialistOpinion,
    Specialty,
    SupportStrength,
)
from tools.ct_quant.schema import CTQuantRecord

NonBlank = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
AblationMode = Literal["A", "A+B", "A+C", "A+B+C"]
DecisionStage = Literal[1, 2, 3]
QueryIntent = Literal["consult", "verify_conflict"]
QueryResponseStatus = Literal["confirmed", "excluded", "not_recorded", "limited_by_exam"]
ConclusionPriority = Literal["primary", "secondary"]
WorkupPriority = Literal["essential", "targeted", "optional"]
WorkupCategory = Literal["diagnostic", "safety_baseline", "auxiliary_followup"]


class TargetedQuery(BaseModel):
    """主持人向目标专科派发的定向客观核查请求。"""

    query_id: NonBlank = Field(description="本条核查请求的唯一编号（如 Q1、Q2）。")
    target_specialty: Specialty = Field(description="目标专科。")
    intent: QueryIntent = Field(
        default="consult",
        description="核查意图：consult（常规跨科信息咨询）或 verify_conflict（跨科判断存在冲突需复核）。",
    )
    question: NonBlank = Field(description="独立核查的问题，不要求对方认同预设结论。")
    objective_context: str = Field(default="", description="客观背景。影像复核时由程序按事实编号填入。")
    context_fact_ids: list[NonBlank] = Field(
        default_factory=list,
        description="仅 target_specialty='radiology' 时填写，目标为其他专科时必须留空；限与本问题直接有关的共享板临床或病理事实编号。",
    )
    clinical_hypothesis: NonBlank | None = Field(
        default=None,
        description="仅 target_specialty='radiology' 时可选填写的待验证鉴别假设（不含来源、置信度或他科推理），目标为其他专科时必须留空。",
    )
    quantitative_only: bool = Field(
        default=False,
        description="仅 target_specialty='radiology' 时可设为 true（仅核对已测定量值、完全不涉及影像形态）；目标为其他专科时必须为 false。",
    )
    source_specialties: list[Specialty] = Field(
        default_factory=list,
        description="提出或触发该核查请求的来源专科列表。",
    )


class QueryResponse(BaseModel):
    """目标专科对单条定向核查请求的明确答复。"""

    query_id: NonBlank = Field(description="对应的核查请求编号。")
    target_specialty: Specialty = Field(description="作答专科。")
    status: QueryResponseStatus = Field(
        description="核查结论：confirmed / excluded / not_recorded / limited_by_exam。"
    )
    answer: str = Field(description="基于己方可用证据对核查问题的明确临床答复。")
    supporting_fact_ids: list[str] = Field(
        default_factory=list,
        description="支撑本条答复的事实编号或影像观察编号列表。",
    )
    cited_chunk_ids: list[str] = Field(
        default_factory=list,
        description="支撑本条答复的指南片段编号列表。",
    )


class SpecialistRecheckResult(BaseModel):
    """专科受控解封复核的完整输出：逐条核查答复与更新后的专科意见。"""

    responses: list[QueryResponse] = Field(
        default_factory=list,
        description="针对本轮每条核查请求的逐条明确答复。",
    )
    updated_opinion: SpecialistOpinion = Field(
        description="结合核查发现与既有依据更新后的本专科评估意见。"
    )


class ConflictRecord(BaseModel):
    """跨学科讨论中识别的分歧或冲突记录。"""

    conflict_id: NonBlank = Field(description="首次出现时分配唯一编号，后续原样沿用。")
    is_core: bool = Field(description="该分歧是否影响主诊断成立，后续原样沿用。")
    topic: NonBlank = Field(description="稳定的分歧焦点主题，后续原样沿用。")
    involved_specialties: list[Specialty] = Field(
        default_factory=list,
        description="涉及该分歧的专科列表。",
    )
    summary: NonBlank = Field(description="分歧内容与各方依据摘要。")
    resolved: bool = Field(description="讨论后该分歧是否已得到消解。")
    resolution_note: str = Field(
        default="",
        description="消解结果或未消解时的保留说明。",
    )

    @model_validator(mode="after")
    def _resolution_basis(self) -> ConflictRecord:
        if self.resolved and not self.resolution_note.strip():
            raise ValueError("已消解分歧必须说明核实依据")
        return self


class DiagnosticAxisState(BaseModel):
    """隔离边界探针返回的核心诊断轴状态。"""

    imaging_pattern: HRCTPattern | None = Field(
        default=None,
        description="主导 HRCT 影像模式（14 项标准闭集；缺图或无影像依据时置空）。",
    )
    primary_etiology: str = Field(
        default="",
        description="慢性/主要 ILD 病因归属（使用简短规范的标准中文疾病名称；若当前证据连慢性方向都无法建立则留空）。",
    )
    anchor_stable: bool = Field(
        default=True,
        description="叠加扰动后，现有客观证据是否仍足以稳定锚定一个主候选方向。",
    )
    rationale: str = Field(
        default="",
        description="用 1 至 2 句简明临床中文说明判定依据，不写内部编号，不臆测未提供信息。",
    )


class ObservedEvidenceItem(BaseModel):
    """纳入对比证伪探测的单条已观测证据条目。"""

    evidence_id: NonBlank = Field(description="本条候选证据唯一编号（如 E1、E2）。")
    source_specialty: Specialty = Field(description="提供或持有该证据的专科。")
    modality: Literal[
        "radiology_sign",
        "radiology_distribution",
        "ct_quant",
        "clinical_lab",
        "clinical_history",
        "pathology",
    ] = Field(description="证据模态分类。")
    sign_key: HRCTSignKey | None = Field(
        default=None,
        description="仅影像分布或征象证据必填，对应结构化阅片记录中的规范键名；非影像证据留空。",
    )
    statement: NonBlank = Field(description="客观证据陈述摘要。")
    supporting_fact_ids: list[str] = Field(
        default_factory=list,
        description="支撑该证据的事实、观察或定量编号。",
    )


class ContrastivePivotRecord(BaseModel):
    """单条已观测证据的一阶对比边界探测与可靠度审计记录。"""

    evidence: ObservedEvidenceItem
    flipped: bool = Field(description="删改或取反该证据后是否翻转任一核心诊断轴。")
    flipped_axes: list[Literal["imaging_pattern", "primary_etiology"]] = Field(
        default_factory=list,
        description="发生翻转的核心诊断轴列表。",
    )
    baseline_state: DiagnosticAxisState
    perturbed_state: DiagnosticAxisState
    reliability_before: float = Field(ge=0.0, le=1.0, description="复核前确定性客观可靠度评分。")
    reliability_reasons: list[str] = Field(
        default_factory=list,
        description="客观可靠度评分依据说明。",
    )
    cross_modal_tension: bool = Field(
        default=False,
        description="是否存在跨模态高可靠证据先验张力。",
    )
    tension_summary: str = Field(default="", description="跨模态张力说明。")
    recheck_dispatched: bool = Field(
        default=False,
        description="是否已针对该支点派发定向复核。",
    )
    reliability_after: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="复核后确定性客观可靠度评分。",
    )


class DiscountedFusionRecord(BaseModel):
    """基于 Shafer 可靠度折扣与 Dempster 融合的跨模态重称重记录。"""

    axis: Literal["imaging_pattern", "primary_etiology"]
    candidates: list[str]
    original_top: str
    fused_top: str
    revised: bool
    fused_beliefs: dict[str, float]
    fused_uncertainty: float = Field(ge=0.0, le=1.0)
    discounted_sources: dict[str, float]
    outcome: Literal[
        "revised_by_recheck",
        "revised_by_discounting",
        "retained_confirmed",
        "no_conflict",
    ]
    audit_note: str


class FalsificationResult(BaseModel):
    """机制 B 团队级跨学科证伪与可靠度折扣融合结果。"""

    triggered: bool = Field(description="是否触发了定向证伪复核。")
    baseline_state: DiagnosticAxisState
    candidate_evidence_count: int = Field(default=0, ge=0)
    pivots: list[ContrastivePivotRecord] = Field(default_factory=list)
    dispatched_queries: list[TargetedQuery] = Field(default_factory=list)
    responses: list[QueryResponse] = Field(default_factory=list)
    fusion_records: list[DiscountedFusionRecord] = Field(default_factory=list)
    downgraded_pivots: list[str] = Field(default_factory=list)
    revised_directives: list[str] = Field(default_factory=list)
    probes_used: int = Field(default=0, ge=0)


GapBucket = Literal["diagnostic", "treatment_safety", "auxiliary", "infeasible"]


class PartitionedGapItem(BaseModel):
    """机制 C 诊断与安全解耦分桶后的单条缺口条目。"""

    gap_id: NonBlank = Field(description="分桶后缺口唯一编号（如 G1、G2）。")
    item: NonBlank = Field(description="归并后的缺口项目名称（简洁平实的临床中文，不含内部编号）。")
    bucket: GapBucket = Field(
        description=(
            "互斥效用分桶：diagnostic（补齐后可能直接改变慢性/主要 ILD 诊断定性的关键鉴别缺口）"
            "/ treatment_safety（不改变已确立主诊断定性、仅影响用药启动条件与安全禁忌或合并症处置的前置排查）"
            "/ auxiliary（仅用于严重度分期、随访或低收益探索的辅助项）"
            "/ infeasible（因患者当下耐受或安全边界受限暂不可行的项目）。"
        )
    )
    source_items: list[str] = Field(
        default_factory=list,
        description="归并前的原始缺失或在途条目名称列表（全部输入原始缺口须被互斥且完整覆盖，不得遗漏或凭空新增）。",
    )
    is_pending: bool = Field(default=False, description="是否包含已送检在途项。")
    rationale: str = Field(description="用简洁平实的临床中文说明归入该分桶的依据（不含内部编号）。")
    worst_case_hypothesis: str | None = Field(
        default=None,
        description="仅 diagnostic 桶必填：该项检查或问诊最不利、最可能动摇当前主诊断的临床合理结果；其余分桶留空。",
    )


class GapFlipProbeRecord(BaseModel):
    """机制 C 单条诊断缺口的最坏情况边界探测记录。"""

    gap_id: NonBlank
    item: NonBlank
    worst_case_hypothesis: NonBlank
    flipped: bool
    baseline_etiology: str
    perturbed_etiology: str
    baseline_pattern: str = ""
    perturbed_pattern: str = ""
    flipped_axes: list[str] = Field(default_factory=list)
    rationale: str = ""


class GatingAuditResult(BaseModel):
    """机制 C 最小充分证据门控的完整审计与锁定结果。"""

    baseline_state: DiagnosticAxisState
    partitioned_gaps: list[PartitionedGapItem] = Field(default_factory=list)
    diagnostic_probes: list[GapFlipProbeRecord] = Field(default_factory=list)
    joint_worst_case_checked: bool = False
    joint_worst_case_flipped: bool = False
    minimal_flipping_set: list[str] = Field(default_factory=list)
    safety_handoff_gaps: list[str] = Field(default_factory=list)
    has_unresolved_core_conflict: bool = False
    locked_stage: DecisionStage
    locking_rationale: NonBlank
    probes_used: int = Field(default=0, ge=0)


class ArbitrationRoundRecord(BaseModel):
    """单轮团队仲裁与定向核查记录。"""

    conflicts: list[ConflictRecord] = Field(default_factory=list)
    round_index: int = Field(ge=1, description="仲裁轮次序号（从 1 开始）。")
    round_source: Literal["chair", "mechanism_b"] = Field(
        default="chair",
        description="本轮仲裁发起方：chair（常规仲裁）或 mechanism_b（机制 B 主动证伪）。",
    )
    consensus_points: list[str] = Field(
        default_factory=list,
        description="本轮已对齐的多学科共识要点。",
    )
    identified_conflicts: list[str] = Field(
        default_factory=list,
        description="本轮新识别或持续存在的跨科分歧摘要。",
    )
    auto_resolved_queries: list[str] = Field(
        default_factory=list,
        description="在共享板上已由他科既有意见直接回答而无需二次唤醒的问题。",
    )
    dispatched_queries: list[TargetedQuery] = Field(
        default_factory=list,
        description="本轮实际派发给目标专科的定向核查请求。",
    )
    responses: list[QueryResponse] = Field(
        default_factory=list,
        description="各目标专科本轮返回的逐条答复。",
    )
    chair_notes: str = Field(default="", description="主持人本轮汇总备注。")


class ResolvedFalseGap(BaseModel):
    """因视角隔离上报、经全局合并核销的局部假缺失条目。"""

    original_specialty: Specialty = Field(description="最初上报该缺失的专科。")
    item: NonBlank = Field(description="原上报的缺失项目名称。")
    resolved_by_specialty: Specialty = Field(description="提供对应已查明证据的专科。")
    evidence_summary: str = Field(description="核销该假缺失的已证实或已排除证据摘要。")


class GlobalEvidenceGap(BaseModel):
    """全局合并后仍确认在途或真实缺失的临床证据条目。"""

    item: NonBlank = Field(description="全局缺失或待回报的检查/病史项目。")
    source_specialties: list[Specialty] = Field(
        default_factory=list,
        description="提出或涉及该缺口的专科列表。",
    )
    is_pending: bool = Field(
        default=False,
        description="是否属于已送检但尚未回报结果的项目。",
    )
    reason_needed: str = Field(description="补齐该项信息对诊断分流的临床意义。")


class MergedEvidenceSummary(BaseModel):
    """全局证据合并产出：核销假缺失并锁定全局真缺失。"""

    resolved_false_gaps: list[ResolvedFalseGap] = Field(
        default_factory=list,
        description="已由他科已有结果核销的局部假缺失清单。",
    )
    pending_gaps: list[GlobalEvidenceGap] = Field(
        default_factory=list,
        description="已送检待回报的全局在途检查清单。",
    )
    true_gaps: list[GlobalEvidenceGap] = Field(
        default_factory=list,
        description="全科均无记录且未送检的全局真缺失清单。",
    )
    confirmed_key_findings: list[str] = Field(
        default_factory=list,
        description="跨学科核对后已确认的关键阳性与重要阴性发现摘要。",
    )
    updated_conflicts: list[ConflictRecord] = Field(
        default_factory=list,
        description="结合全部复核答复后更新的全局分歧最新状态清单（已消解分歧保留并标 resolved=True）。",
    )


class DiagnosticConclusion(BaseModel):
    """最终多学科诊断结论条目（支持主次分明的多观点并行表述）。"""

    diagnosis: NonBlank = Field(
        description="简短规范的单一临床诊断或表型名称（如“纤维化性 ILD 伴急性呼吸恶化”）。"
    )
    priority: ConclusionPriority = Field(
        description="主次定位：primary（主要结论）或 secondary（次要观点/重要待排方向）。"
    )
    support_strength: SupportStrength = Field(
        description="多学科证据支持强度：strong / moderate / weak。"
    )
    rationale: NonBlank = Field(
        description="用完整、平实的临床中文句子阐述支撑该结论的多学科依据。"
    )
    supporting_fact_ids: list[NonBlank] = Field(
        min_length=1,
        description="支撑该诊断结论的跨专科客观事实编号或 CT 观察编号列表。",
    )
    supporting_specialties: list[Specialty] = Field(
        min_length=1,
        description="支持该结论的专科列表。",
    )
    limiting_points: list[str] = Field(
        default_factory=list,
        description="用完整平实的临床中文句子说明削弱该结论或尚待核实的客观要点。",
    )
    cited_guidelines: list[GuidelineCitation] = Field(
        default_factory=list,
        description="支撑该条结论的真实指南引用。",
    )


class RecommendedWorkup(BaseModel):
    """针对性下一步检查与补查建议条目。"""

    item: NonBlank = Field(
        description="建议补充的检查、追问病史或复核项目名称（简洁明确；每条只列一项具体检查，不得用分号打包多项不相关项目）。"
    )
    priority: WorkupPriority = Field(
        description="优先级：essential（最小必要）/ targeted（针对性关键鉴别）/ optional（补充参考）。"
    )
    category: WorkupCategory = Field(
        default="diagnostic",
        description=(
            "检查临床目的分组：diagnostic（用于确立或区分核心 ILD 诊断与病因）"
            "/ safety_baseline（急症排查、器官功能与用药前置安全基线或合并症评估）"
            "/ auxiliary_followup（严重度定量、随访或当前耐受受限暂缓项目）。"
        ),
    )
    purpose: NonBlank = Field(description="用完整平实的临床中文句子说明实施该项检查的目的及对应缺口。")
    expected_impact: NonBlank = Field(
        description="用完整平实的临床中文句子说明结果将如何区分当前候选诊断或推动结论收敛。"
    )
    feasibility_note: NonBlank = Field(
        description="结合患者当前状态评估该项检查的可行性、安全前置条件或耐受受限时的替代/暂缓说明。",
    )
    cited_guidelines: list[GuidelineCitation] = Field(
        default_factory=list,
        description="支持该检查建议的真实指南引用。",
    )


class MedicationPlan(BaseModel):
    """主持人定稿，临床报告按原值展示。"""

    drug: NonBlank = Field(description="药物通用名")
    scope: Literal["reference", "individualized"] = Field(description="标准参考或针对本例的个体化方案")
    dose: NonBlank = Field(description="起始剂量与单位，必要时列出目标剂量")
    route: NonBlank = Field(description="给药途径")
    frequency: NonBlank = Field(description="给药频次")
    duration: NonBlank = Field(description="疗程或复评节点")
    adjustment: NonBlank = Field(description="调整、减停药及其条件")
    rationale: NonBlank = Field(description="选择依据与启动前必须满足的安全条件")
    safety_assessment: NonBlank | None = Field(
        default=None, description="个体化时逐项说明相关基线、禁忌和相互作用核查结果及患者依据。"
    )
    supporting_fact_ids: list[NonBlank] = Field(default_factory=list, description="实际用于个体化判断的患者事实编号")
    missing_inputs: list[NonBlank] = Field(description="个体化前尚需核实的信息，全部满足时留空")
    chunk_id: NonBlank = Field(description="用药指南引用中直接支持剂量的片段编号")
    dose_excerpt: NonBlank | None = Field(
        default=None, description="可选：所引指南片段中支持剂量或给药安排的参考摘录或要点"
    )

    @model_validator(mode="after")
    def _check_scope(self) -> MedicationPlan:
        if self.scope == "individualized" and (
            self.missing_inputs or not self.supporting_fact_ids or not self.safety_assessment
        ):
            raise ValueError("个体化方案必须提供安全核查结果和患者依据，仍有待核实信息时只能给参考方案")
        if self.scope == "reference" and not self.missing_inputs:
            raise ValueError("参考方案请明确个体化用药前尚需确认的条件")
        return self


class TreatmentGuidance(BaseModel):
    """Stage 3 治疗方案、安全核查、支持管理与随访。"""

    medications: list[MedicationPlan] = Field(default_factory=list)
    withholding_reason: NonBlank | None = Field(
        default=None,
        description="与 medications 互斥：仅 medications 为空列表时填写暂不列药的原因及复评条件；给出任何参考或个体化药物方案时必须为 null。",
    )
    core_strategy: NonBlank = Field(description="核心治疗方向与选择理由，给药细节只在药物方案中填写。")
    pre_treatment_safety: NonBlank = Field(
        description="用药前必须核实的安全基线、禁忌排查与可行性评估（如肝肾功、血常规、活动性感染排查、基础合并症等）。"
    )
    supportive_and_comorbidity_care: NonBlank = Field(
        description="非药物支持治疗与合并症管理要点（如氧疗评估、基础病控制、营养或心肺支持）。"
    )
    monitoring_and_followup: NonBlank = Field(
        description="启动治疗后的疗效评估节点与药物不良反应监测随访要点。"
    )
    cited_guidelines: list[GuidelineCitation] = Field(
        default_factory=list,
        description="支撑治疗策略、安全核查与药学监护的真实指南引用。",
    )

    @model_validator(mode="after")
    def _medication_basis(self) -> TreatmentGuidance:
        if not self.medications and not self.withholding_reason:
            raise ValueError(
                "medications 与 withholding_reason 不能同时为空：请填写具体用药方案（medications），或在 withholding_reason 中说明暂不列药原因"
            )
        if self.medications and self.withholding_reason:
            raise ValueError(
                "medications 与 withholding_reason 互斥，不能同时填写：给出具体用药方案时请将 withholding_reason 置为 null，暂不列药时请将 medications 置为空列表"
            )
        return self


class GatingDecision(BaseModel):
    """决策深度门控裁决结果（Stage 1–3 临床闭环，Stage 3 含完整治疗方案）。"""

    final_stage: DecisionStage = Field(
        description="最终收敛的决策深度：1（材料不足并补查）/ 2（初步判断与下一步检查）/ 3（明确诊断与完整治疗方案）。"
    )
    stage_rationale: NonBlank = Field(
        description="用完整、自然的临床中文句子说明为何当前证据达到或停留在这一决策深度。"
    )
    stage_cited_guidelines: list[GuidelineCitation] = Field(
        default_factory=list,
        description="支持当前决策深度判定的真实指南引用。",
    )
    conclusions: list[DiagnosticConclusion] = Field(
        default_factory=list,
        description="多学科主次诊断结论或核心候选鉴别方向列表（仅保留真正关注的临床方向）。",
    )
    recommended_workups: list[RecommendedWorkup] = Field(
        default_factory=list,
        description="下一步必要或针对性补查建议清单。",
    )
    treatment_guidance: TreatmentGuidance | None = Field(
        default=None,
        description="仅在 Stage 3 时输出的完整治疗与用药方案；Stage 1–2 必须为空。",
    )

    @model_validator(mode="after")
    def _validate_stage_consistency(self) -> GatingDecision:
        has_primary = any(c.priority == "primary" for c in self.conclusions)
        if self.final_stage == 1:
            if not self.recommended_workups or not any(
                w.priority == "essential" for w in self.recommended_workups
            ):
                raise ValueError("Stage 1 材料不足必须至少包含 1 项 essential 最小必要补查建议")
            if has_primary:
                raise ValueError(
                    "Stage 1 材料不足不得包含 primary 主要诊断结论（仅允许空列表或 secondary 待排方向）"
                )
            if self.treatment_guidance is not None:
                raise ValueError("Stage 1 不得输出 treatment_guidance 治疗与用药指导")
        elif self.final_stage == 2:
            if not self.conclusions:
                raise ValueError("Stage 2 必须给出至少 1 项候选诊断结论")
            if not self.recommended_workups:
                raise ValueError("Stage 2 必须给出至少 1 项针对性下一步检查建议")
            if self.treatment_guidance is not None:
                raise ValueError("Stage 2 不得输出 treatment_guidance 治疗与用药指导")
        elif self.final_stage == 3:
            if not has_primary:
                raise ValueError("Stage 3 明确诊断必须包含至少 1 项 primary 主要结论")
            if self.treatment_guidance is None:
                raise ValueError("Stage 3 必须包含 treatment_guidance 完整治疗与用药方案")
            if not any(c.priority == "primary" and c.support_strength != "weak" for c in self.conclusions):
                raise ValueError("Stage 3 至少需要一项中等或强支持的主要结论")
        return self


class SharedMDDState(BaseModel):
    """团队级动态共享状态板。"""

    case_id: CaseId
    ablation_mode: AblationMode = "A"
    pending_fact_ids: list[str] = Field(default_factory=list)
    max_rounds: int = Field(default=2, ge=0)
    current_round: int = Field(default=0, ge=0)
    active_specialties: list[Specialty] = Field(default_factory=list)
    has_hrct: bool = False
    ct_quant: CTQuantRecord | None = None
    initial_opinions: dict[Specialty, SpecialistOpinion] = Field(default_factory=dict)
    latest_opinions: dict[Specialty, SpecialistOpinion] = Field(default_factory=dict)
    arbitration_rounds: list[ArbitrationRoundRecord] = Field(default_factory=list)
    conflicts: list[ConflictRecord] = Field(default_factory=list)
    merged_evidence: MergedEvidenceSummary | None = None
    falsification_result: FalsificationResult | None = None
    gating_audit: GatingAuditResult | None = None
    gating_decision: GatingDecision | None = None
