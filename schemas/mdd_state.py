"""团队编排共享状态板、受控解封复核、全局证据合并与门控裁决契约。"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, Field, StringConstraints, model_validator

from schemas.case_views import BaseAnchors, CaseId
from schemas.radiology_reading import CTView, HRCTPattern, HRCTPatternSynthesis
from schemas.specialist_opinion import (
    GuidelineCitation,
    OpinionUpdate,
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

    query_id: NonBlank = Field(description="核查请求的唯一编号，与资料编号分开。")
    target_specialty: Specialty = Field(description="目标专科。")
    intent: QueryIntent = Field(
        default="consult",
        description="核查意图：consult（常规跨科信息咨询）或 verify_conflict（跨科判断存在冲突需复核）。",
    )
    question: NonBlank = Field(description="用一句话询问本科凭现有材料能回答、能改变判断的一件事。保持中立。")
    required_ct_view: CTView | None = Field(
        default=None, description="仅在当前主问题必须调阅特定呼吸相或体位时指定。其他问题留空。另需指定图像的目标各自派发。"
    )
    additional_questions: list[NonBlank] = Field(
        default_factory=list, description="同一背景下还有独立核查目标时每项单列，派发前各自编号。"
    )
    reassess_by: list[Literal["pulmonology", "rheumatology"]] = Field(
        default_factory=list, description="仅在影像或书面病理核查将改变某科既有判断依据时，指明需要据答复复议的临床专科。"
    )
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


    def individual_queries(self) -> list[TargetedQuery]:
        return [
            self.model_copy(update={
                "query_id": self.query_id if i == 0 else f"{self.query_id}.{i + 1}",
                "question": question, "additional_questions": [],
                "required_ct_view": self.required_ct_view if i == 0 else None,
            })
            for i, question in enumerate([self.question, *self.additional_questions])
        ]

    def identity(self) -> tuple:
        """同一材料上重复同一核查不产生新信息。影像背景由事实编号确定。"""
        return (
            self.target_specialty, self.question.strip().rstrip("。?？"),
            tuple(sorted(set(self.context_fact_ids))), self.quantitative_only, self.required_ct_view,
            self.clinical_hypothesis, "" if self.target_specialty == "radiology" else self.objective_context.strip(),
        )

    def can_reuse(self, previous: TargetedQuery, response: QueryResponse) -> bool:
        """冲突复核需要更强的取证，普通咨询受限时不得阻止重新核实。"""
        if self.identity() != previous.identity():
            return False
        if self.intent == "verify_conflict" and previous.intent == "consult":
            return (
                (self.target_specialty != "radiology" or self.quantitative_only)
                and response.status in ("confirmed", "excluded") and bool(response.supporting_fact_ids)
            )
        return True


class QueryResponse(BaseModel):
    """目标专科对单条定向核查请求的明确答复。"""

    query_id: NonBlank = Field(description="对应的核查请求编号。")
    target_specialty: Specialty = Field(description="作答专科。")
    status: QueryResponseStatus = Field(
        description="核查结论：confirmed / excluded / not_recorded / limited_by_exam。"
    )
    answer: str = Field(description="简短直接回答所问事实及必要局限，不复述既往病史或分析过程。")
    supporting_fact_ids: list[str] = Field(
        default_factory=list,
        description="支撑本条答复的事实编号或影像观察编号列表。",
    )
    cited_chunk_ids: list[str] = Field(
        default_factory=list,
        description="支撑本条答复的指南片段编号列表。",
    )


class RecheckDraft(BaseModel):
    """模型答复与增量，省略更新表示无变化。"""

    responses: list[QueryResponse]
    updated_opinion: OpinionUpdate = Field(default_factory=OpinionUpdate)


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
    current_impact: str = Field(default="", description="根据本轮实证说明分歧目前影响的判断，保留原核心属性。")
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


class PerturbedAxis(BaseModel):
    """隔离边界探针返回的核心诊断轴状态。"""

    imaging_pattern: HRCTPattern | None = Field(
        default=None,
        description="主导 HRCT 影像模式（14 项标准闭集；缺图或无影像依据时置空）。",
    )
    primary_etiology: str = Field(
        default="",
        description="最能解释现有实证的首选 ILD 病因，用规范名称。判断把握单独记录。各病因均无指向性证据时留空。",
    )
    leading_alternative: str = Field(default="", description="能解释同一基础间质性肺病的另一病因，缺少依据时留空。并存疾病和急性加重诱因另行考虑。")
    anchor_stable: bool = Field(
        default=False,
        description="现有客观证据能否稳定支持一个主要病因。只有表型或影像模式时，病因仍未定。",
    )
    rationale: str = Field(
        default="",
        description="仅简述决定性依据，不展开推演。",
    )

class DiagnosticAxisState(PerturbedAxis):
    """完整观察上的独立判断，保留实际证据的出处。"""

    support_ids: list[str] = Field(default_factory=list, description="直接支持主要病因的观察编号。")
    opposing_ids: list[str] = Field(default_factory=list, description="与主要病因相冲突的实际观察编号。")
    alternative_ids: list[str] = Field(default_factory=list, description="支持竞争病因的观察编号。")


class ObservedEvidenceItem(BaseModel):
    """可单独屏蔽的观察。来源由程序从记录绑定。"""

    evidence_id: NonBlank
    statement: NonBlank
    supporting_fact_ids: list[str] = Field(min_length=1)
    sources: list[Specialty] = Field(min_length=1)


class SupportedAlternative(BaseModel):
    """对实际病例有独立支持的替代解释。"""

    diagnosis: NonBlank
    evidence_ids: list[NonBlank] = Field(min_length=1, description="明确支持该替代解释且与待核实观察独立的既有观察编号。")


class AffectedDiagnosis(BaseModel):
    specialty: Specialty
    diagnosis: NonBlank = Field(description="直接依赖受修订主张的原专科候选名称。")


class EvidenceReview(BaseModel):
    """对一个实际观察及其临床用途的核实结果。"""

    evidence_id: NonBlank
    action: Literal["retain", "limit", "correct", "withdraw", "uncertain", "conflict"] = Field(
        description="保留、限制推断、据原文纠正引述、撤销已推翻的观察、暂不能核实、独立实证相互矛盾。"
    )
    basis_ids: list[NonBlank] = Field(min_length=1, description="据以核实的实际观察编号。")
    finding: NonBlank = Field(description="核对各科实际用语。需要校对署名时指出原句中超出证据的具体字词，再给出已确认的事实。时间变化须有相应时点的可比依据。只写事实及其局限。")
    affected_claim: NonBlank = Field(description="指出证据实际支持到哪一层。若多科将尚未确定的属性当作事实，收窄依赖这一属性的判断，保留有依据的部分。")
    affects_primary: bool = Field(description="是否实质影响主病因成立。")
    affected_answer_ids: list[NonBlank] = Field(
        default_factory=list, description="仅列被本次核实明确纠正的既有答复编号。"
    )
    affected_diagnoses: list[AffectedDiagnosis] = Field(
        default_factory=list, description="仅列理由确实依赖被纠正主张的原候选诊断名称。共享来源的其他候选保留。"
    )
    affected_summaries: list[Specialty] = Field(
        default_factory=list,
        description="只列署名短句本身确实使用了错误或过度确定的说法、需要本人改写的专科。仅详细鉴别受影响时留空。",
    )
    alternative: SupportedAlternative | None = None
    query: TargetedQuery | None = Field(default=None, description="可用已有材料核实且影响判断的具体疑问。")
    query_scope: Literal["observation", "conditions"] = Field(
        default="conditions", description="问题直接核实观察是否成立，或仅核实观察条件。"
    )


class ContrastivePivotRecord(BaseModel):
    evidence: ObservedEvidenceItem
    removed_ids: list[str]
    flipped_axes: list[str]
    perturbed_state: DiagnosticAxisState
    claim: str = ""
    verified_observation: str | None = None
    concerns: list[str]
    alternative_changed: bool = False
    assessment: EvidenceReview | None = None
    suggested_alternative: SupportedAlternative | None = None
    query_id: str | None = None
    dispatch_reason: str = ""
    review: Literal["not_requested", "confirmed", "excluded", "not_recorded", "limited_by_exam"] = "not_requested"

    exclusion_ids: list[str] = Field(default_factory=list)

    @property
    def withdrawn(self) -> bool:
        a = self.assessment
        return bool(a and (a.action == "withdraw" or (
            a.query_scope == "observation" and self.review == "excluded" and self.exclusion_ids
        )))

    @property
    def flipped(self) -> bool:
        return bool(self.flipped_axes)


class FalsificationResult(BaseModel):
    """反事实敏感性和实际复核分开记录。"""

    triggered: bool
    # 常规讨论后的真实截面，与最初的独立意见、机制执行后的最终署名分别保留。
    pre_review_opinions: dict[Specialty, SpecialistOpinion] = Field(default_factory=dict)
    skip_reason: str | None = None
    # 完整评估和各移除副本实际读取的更正原文。未列条目沿用 observations。
    baseline_corrections: dict[str, str] = Field(default_factory=dict)
    previous_summaries: dict[Specialty, str] = Field(default_factory=dict)
    baseline_state: DiagnosticAxisState | None
    pivots: list[ContrastivePivotRecord]
    observations: list[ObservedEvidenceItem] = Field(default_factory=list)
    dispatched_queries: list[TargetedQuery]
    responses: list[QueryResponse]
    probes_used: int

    @property
    def withdrawn_ids(self) -> set[str]:
        return {k for p in self.pivots if p.withdrawn for k in p.removed_ids}

    def matches_baseline(self, current: list[ObservedEvidenceItem]) -> bool:
        """核对完整输入，包括未入选移除试验的影像所见及其来源。"""
        if self.baseline_state is None:
            return False
        return current == [
            e.model_copy(update={"statement": self.baseline_corrections[e.evidence_id]})
            if e.evidence_id in self.baseline_corrections else e
            for e in self.observations
        ]


GapBucket = Literal["diagnostic", "treatment_safety", "auxiliary", "infeasible"]


HypotheticalResult = Literal["阳性", "阴性", "升高", "降低", "正常", "存在", "缺如", "不确定", "进展", "稳定"]


def workup_name(item: str, *, is_pending: bool) -> str:
    """将 T0 在途状态映射为统一的追踪动作。"""
    return f"追踪已送检结果：{item}" if is_pending else item


class PartitionedGapItem(BaseModel):
    """机制 C 诊断与安全解耦分桶后的单条缺口条目。"""

    source_items: list[NonBlank] = Field(
        min_length=1, description="本组对应的原始缺项编号，每个编号只归入一组。项目原文由程序回填。"
    )
    item: NonBlank = Field(description="给接诊医生的具体项目名。诊断项目只列能回答当前疑问的最小一项检查或核实事项。")
    bucket: GapBucket = Field(
        description=(
            "diagnostic（建立初步病因方向，或核实有本例独立线索的竞争病因。先问假设结果揭晓前已有哪项发现值得追查。仅理论上可能阳性的筛查归辅助评估）"
            "/ treatment_safety（不改变已确立主诊断定性、仅影响用药启动条件与安全禁忌或合并症处置的前置排查）"
            "/ auxiliary（仅用于严重度分期、随访或低收益探索的辅助项）"
            "/ infeasible（因患者当下耐受或安全边界受限暂不可行的项目）。"
        )
    )
    rationale: str = Field(description="以当前发现为起点，简述它使哪项判断存疑，再说明本项核查能回答什么。")
    finding: str | None = Field(default=None, description="诊断项目选取一个可单独报告的指标、征象或接触事实。组合检查取其中最有鉴别价值的一项，其他成分仍未知。")
    cited_guidelines: list[GuidelineCitation] = Field(default_factory=list, description="直接支持该项检查指征的实际检索片段。")
    result: HypotheticalResult | None = Field(
        default=None, description="仅针对所选单项，给出与现有观察相容且最不利的合理结果。"
    )
    feasibility: NonBlank = Field(description="这项检查何时可做？只写建议的时机和改变执行方式的具体条件。单纯问诊或查阅资料只写时机。只有病历有明确记录才可写成已安排或已送检。")
    # 历史记录未单独询问延迟后果，读取时保留未知。新审查在生成契约中要求两项均明确作答。
    delay_consequence: NonBlank | None = None
    urgent: bool = Field(default=False, description="需当下优先处理的安全或急症问题。")
    gap_id: str = Field(default="", description="由程序分配。")
    is_pending: bool = Field(default=False, description="由程序按来源回填送检状态。")

    @property
    def worst_case_hypothesis(self) -> str | None:
        if self.finding and self.result:
            return f"{self.finding}：{self.result}"
        return None


class DiagnosticIndication(BaseModel):
    result: HypotheticalResult | None = Field(default=None, description="缩小检查范围时，为具体观察对象重新给出最不利的合理结果。")
    feasibility: NonBlank | None = Field(default=None, description="缩小检查范围时，同时说明该单项的可行性及时机。")
    gap_id: NonBlank
    reason: NonBlank = Field(description="已有哪一处具体线索或必备的诊断条件使这项核查不可省略。")
    item: NonBlank = Field(description="医生可以直接执行的最小核查项目，写简短名称。")
    finding: NonBlank = Field(description="沿用候选所指的观察对象。若包含多项，仅选择其中一个指标、征象或接触事实，保留原有含义与方向。")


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
    anchor_stable: bool
    flipped_axes: list[str] = Field(default_factory=list)
    rationale: str = ""


class HypothesisReview(BaseModel):
    """主持人审查实际依据后，保留能够成立的病因判断。"""

    diagnosis: NonBlank = Field(description="有正向依据的初步或高置信度工作诊断。")
    support_strength: SupportStrength = Field(
        description="按现有实证填写。只有初步倾向而鉴别依据有限时保留 weak，不能为了保留候选提高强度。"
    )
    supporting_ids: list[NonBlank] = Field(min_length=1, description="经核对、直接支持该病因的客观观察编号。")
    discriminating_ids: list[NonBlank] = Field(description="上述依据中相较最强竞争解释更支持所选病因的编号。仅说明共同表型的依据不填，无法区分时留空。")
    opposing_ids: list[NonBlank] = Field(description="实际反驳这一方向的观察编号。")
    competing_ids: list[NonBlank] = Field(description="支持最有力的其他解释的客观观察编号。")
    cited_guidelines: list[GuidelineCitation] = Field(default_factory=list, description="逐条核对适用范围后，列出直接支持本次判断的真实片段及依据。")
    guideline_review: str = Field(default="", description="有既有依据或本次查证时，说明沿用、替换或舍弃的理由。")
    challenge: Literal["resolved", "unresolved", "refuted"] | None = Field(
        default=None, description="反证及竞争依据对主判断的实际影响。可由病程或并存过程解释、仍足以动摇判断、已推翻。存在反证或竞争依据时填写。"
    )
    rationale: NonBlank = Field(description="用一两句话说明决定该判断的临床依据。详细出处由观察编号保存。")
    limiting_points: list[str] = Field(default_factory=list, description="实际反证或竞争解释具体限制了哪项结论。")


class PatternReview(BaseModel):
    """独立评估与专科判断存在差异时，主持人核对实际影像观察。"""

    pattern: HRCTPattern
    components: list[HRCTPattern] = Field(default_factory=list, description="混合模式的组成部分。")
    imaging_ids: list[NonBlank] = Field(min_length=1, description="支持该模式的实际影像观察编号。")
    rationale: NonBlank = Field(description="有鉴别价值的影像形态及分布。")


class ConflictResolution(BaseModel):
    """机制 C 对合并后仍有争议的诊断依据所作的逐项复核。"""

    conflict_id: NonBlank
    evidence_ids: list[NonBlank] = Field(min_length=1, description="直接回答争议的现有观察编号。")
    resolution_note: NonBlank = Field(description="哪项已有事实解释了分歧，如何影响主病因判断。")


class GatingAuditResult(BaseModel):
    """机制 C 最小充分证据门控的完整审计与锁定结果。"""

    observations: list[ObservedEvidenceItem] = Field(default_factory=list)

    baseline_state: DiagnosticAxisState
    review: HypothesisReview | None = None
    pattern_review: PatternReview | None = None
    resolutions: list[ConflictResolution] = Field(default_factory=list)
    reused_baseline: bool = False
    partitioned_gaps: list[PartitionedGapItem] = Field(default_factory=list)
    indications: list[DiagnosticIndication] | None = None
    diagnostic_probes: list[GapFlipProbeRecord] = Field(default_factory=list)
    joint_probes: list[GapFlipProbeRecord] = Field(default_factory=list)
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


class ClinicalConclusion(BaseModel):
    """会诊结论及其证据来源。"""

    diagnosis: NonBlank = Field(
        description="单一疾病或表型的规范名称。把病程变化、并存过程和依据另列。"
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


class DiagnosticConclusion(ClinicalConclusion):
    priority: ConclusionPriority = Field(
        description="主次定位：primary（主要结论）或 secondary（次要观点/重要待排方向）。"
    )


class EstablishedPhenotype(ClinicalConclusion):
    """独立于病因归属的肺部病变判断。"""

    priority: Literal["phenotype"] = "phenotype"
    support_strength: Literal["moderate", "strong"]
    diagnosis: NonBlank = Field(description="已成立的肺部病变名称，含有依据的性质和类型。")


class EvidenceSynthesis(BaseModel):
    """全局证据合并产出：核销假缺失并锁定全局真缺失。"""

    established_phenotype: EstablishedPhenotype | None = Field(
        default=None, description="各科核对后有中等以上支持的肺部病变。即使病因或模式未定也独立记录，证据不足时留空。"
    )
    working_diagnosis: DiagnosticConclusion | None = Field(
        default=None, description="有正向依据时写入主要 ILD 病因工作诊断并标为主诊断。尚无病因方向时省略此项，单列妨碍判断的依据。"
    )
    working_pattern: HRCTPattern | None = Field(default=None, description="当前主导影像模式，未定或无图时留空。")
    pattern_components: list[HRCTPattern] = Field(default_factory=list, description="影像科明确提出混合模式时记录各组成模式。")
    etiology_limitation: str = Field(default="", description="主要病因仍未定时，指出阻碍判断的具体事实或鉴别问题。")
    resolved_false_gaps: list[ResolvedFalseGap] = Field(
        default_factory=list,
        description="已由他科已有结果核销的局部假缺失清单。",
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

    def align_pattern(self, reading: HRCTPatternSynthesis | None) -> None:
        """采纳影像科的混合模式时，组成直接取自该次阅片记录。"""
        if self.working_pattern != "混合型":
            self.pattern_components = []
        elif reading and reading.primary_pattern == "混合型":
            self.pattern_components = list(reading.primary_mixed_components)
        elif reading and reading.secondary_pattern == "混合型":
            self.pattern_components = list(reading.secondary_mixed_components)


class MergedEvidenceSummary(EvidenceSynthesis):
    """合并判断和会诊前病历中已经送检的项目。"""

    pending_gaps: list[GlobalEvidenceGap] = Field(
        default_factory=list,
        description="已送检待回报的全局在途检查清单。",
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
    urgent: bool = Field(default=False, description="延迟处理会影响当前安全，需要优先安排。与病因鉴别价值分别判断。")
    purpose: NonBlank = Field(description="用一个短句说明要解决的具体问题。")
    expected_impact: NonBlank = Field(
        description="简述结果会改变哪项判断。"
    )
    feasibility_note: NonBlank = Field(
        description="一句话交代执行时机、必要的安全前提或暂缓条件。",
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
        description="用药前必须核实的安全基线、禁忌排查与可行性评估。"
    )
    supportive_and_comorbidity_care: NonBlank = Field(
        description="非药物支持治疗与合并症管理要点。"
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


class GatingDraft(BaseModel):
    """主持人的阶段选择、候选排序和处置意见。"""

    final_stage: DecisionStage = Field(
        description="1 仅有鉴别方向，病因未定，所有候选均属次要。2 已有初步判断，尚需检查。3 能确定主要诊断并制定完整治疗方案。"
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
        description="主诊断和会改变处理的鉴别诊断。病因未定时仅列次要待排方向，已确认的肺部病变由程序单独保留。",
    )
    recommended_workups: list[RecommendedWorkup] = Field(
        default_factory=list,
        description="下一步必要或针对性补查建议清单。",
    )
    treatment_guidance: TreatmentGuidance | None = Field(
        default=None,
        description="仅在 Stage 3 时输出的完整治疗与用药方案；Stage 1–2 必须为空。",
    )



class GatingDecision(GatingDraft):
    """决策深度门控裁决结果（Stage 1–3 临床闭环，Stage 3 含完整治疗方案）。"""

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
                    "Stage 1 病因未定，不得包含 primary 主要病因结论"
                )
            if self.treatment_guidance is not None:
                raise ValueError("Stage 1 不得输出 treatment_guidance 治疗与用药指导")
        elif self.final_stage == 2:
            if not any(c.priority != "phenotype" for c in self.conclusions):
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
    base_anchors: BaseAnchors = Field(default_factory=BaseAnchors)
    source_facts: dict[str, str] = Field(default_factory=dict, exclude=True)
    pending_facts: dict[str, str] = Field(default_factory=dict, exclude=True)
    max_rounds: int = Field(default=2, ge=0)
    current_round: int = Field(default=0, ge=0)
    active_specialties: list[Specialty] = Field(default_factory=list)
    has_hrct: bool = False
    verified_imaging: dict[tuple[str, tuple[str, ...]], str] = Field(default_factory=dict, exclude=True)
    visual_review_scope: str | None = Field(default=None, exclude=True)
    ct_availability: str | None = Field(default=None, exclude=True)
    ct_quant: CTQuantRecord | None = None
    initial_opinions: dict[Specialty, SpecialistOpinion] = Field(default_factory=dict)
    latest_opinions: dict[Specialty, SpecialistOpinion] = Field(default_factory=dict)
    arbitration_rounds: list[ArbitrationRoundRecord] = Field(default_factory=list)
    conflicts: list[ConflictRecord] = Field(default_factory=list)
    merged_evidence: MergedEvidenceSummary | None = None
    falsification_result: FalsificationResult | None = None
    gating_audit: GatingAuditResult | None = None
    gating_decision: GatingDecision | None = None
