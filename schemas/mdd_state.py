"""团队编排共享状态板、受控解封复核、全局证据合并与门控裁决契约。"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, Field, StringConstraints, model_validator

from schemas.protocol import AblationMode as AblationMode
from schemas.case_views import BaseAnchors, CaseId, CaseViews
from schemas.radiology_reading import CT_OBSERVATION_ID, CTView
from schemas.admission import Stage3Assessment
from schemas.comparison import PairComparison, check_pairs, validate_diagnoses
from schemas.specialist_opinion import (
    GuidelineCitation,
    OpinionUpdate,
    SpecialistOpinion,
    Specialty,
)
from tools.ct_quant.schema import CTQuantRecord

NonBlank = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
DecisionStage = Literal[1, 2, 3]
QueryIntent = Literal["consult", "verify_conflict"]
QueryResponseStatus = Literal["confirmed", "excluded", "not_recorded", "limited_by_exam"]
ConclusionPriority = Literal["primary", "secondary"]
WorkupPriority = Literal["essential", "targeted", "optional"]
WorkupCategory = Literal["diagnostic", "safety_baseline", "auxiliary_followup"]


class TargetedQuery(BaseModel, extra="forbid"):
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
            "" if self.target_specialty == "radiology" else self.objective_context.strip(),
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
    is_core: bool = Field(description="首次登记时是否影响主诊断成立，后续原样沿用。当前紧急程度与风险写在 current_impact。")
    topic: NonBlank = Field(description="分歧初次登记的原题，后续原样沿用。")
    current_topic: NonBlank | None = Field(
        default=None, exclude_if=lambda v: v is None,
        description="原题有部位等事实错误时填写更正后的同一分歧题目，summary 说明依据。省略沿用，填原题撤回更正。",
    )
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

    @property
    def clinical_topic(self) -> str:
        return self.current_topic or self.topic

    @model_validator(mode="after")
    def _resolution_basis(self) -> ConflictRecord:
        if self.resolved and not self.resolution_note.strip():
            raise ValueError("已消解分歧必须说明核实依据")
        return self


class ArbitrationRoundRecord(BaseModel):
    """单轮团队仲裁与定向核查记录。"""

    conflicts: list[ConflictRecord] = Field(default_factory=list)
    round_index: int = Field(ge=1, description="仲裁轮次序号（从 1 开始）。")
    opinion_updates: dict[Specialty, SpecialistOpinion] = Field(default_factory=dict)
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


class ClinicalJudgment(BaseModel, extra="forbid"):
    """会诊结论的内容。证据来源由各组按相应契约提交。"""

    diagnosis: NonBlank = Field(
        description="单一疾病或表型的规范名称。把病程变化、并存过程和依据另列。"
    )
    rationale: NonBlank = Field(
        description="用完整、平实的临床中文句子阐述支撑该结论的多学科依据。"
    )
    limiting_points: list[str] = Field(
        default_factory=list,
        description="用完整平实的临床中文句子说明削弱该结论或尚待核实的客观要点。",
    )
    cited_guidelines: list[GuidelineCitation] = Field(
        default_factory=list,
        description="支撑该条结论的真实指南引用。",
    )


class ClinicalConclusion(ClinicalJudgment):
    supporting_fact_ids: list[NonBlank] = Field(
        min_length=1,
        description="支撑该诊断结论的跨专科客观事实编号或 CT 观察编号列表。",
    )
    supporting_specialties: list[Specialty] = Field(
        min_length=1,
        description="支持该结论的专科列表。",
    )


class DiagnosticConclusion(ClinicalConclusion):
    priority: ConclusionPriority = Field(
        description="主次定位：primary（主要结论）或 secondary（次要观点/重要待排方向）。"
    )


class EstablishedPhenotype(ClinicalConclusion):
    """独立于病因归属的肺部病变判断。"""

    priority: Literal["phenotype"] = "phenotype"
    diagnosis: NonBlank = Field(description="已成立的肺部病变名称，含有依据的性质和类型。")


class EvidenceSynthesis(BaseModel, extra="forbid"):
    """全局证据合并产出：核销假缺失并锁定全局真缺失。"""

    established_phenotype: EstablishedPhenotype | None = Field(
        default=None, description="各科核对后有直接患者证据且处理了关键反证的肺部病变。即使病因或模式未定也独立记录，证据不足时留空。"
    )
    working_diagnosis: DiagnosticConclusion | None = Field(
        default=None, description="有正向依据时写入主要 ILD 病因工作诊断并标为主诊断。尚无病因方向时省略此项，单列妨碍判断的依据。"
    )
    pattern_choice: Literal["P1", "P2", "P3"] | None = Field(default=None, description="选择初评完整候选编号。无候选或依据均被推翻时为空。")
    pattern_order: list[NonBlank] = Field(default_factory=list, description="完整候选编号的本版次序，首位为选择。")
    pattern_reason: str = Field(default="", description="维持、改排或无法确定的原因，说明实际复核对当前判断的影响。")
    pattern_withdrawals: dict[str, NonBlank] = Field(
        default_factory=dict, description="仅当初评全部候选均已失去依据时，逐个原编号说明其关键依据如何被撤回或推翻。"
    )
    pattern_fact_ids: list[NonBlank] = Field(default_factory=list, description="实际支持本次影像取舍的可见证据编号。")
    pattern_comparisons: list[PairComparison] = Field(default_factory=list, description="初评影像候选逐对比较，按 P 编号。")
    safety_holds: list[NonBlank] = Field(
        default_factory=list, description="尚未核实、足以阻止当前个体化给药的共同安全前提。仅限有明确依据的条件。"
    )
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

    def selected_pattern(self, radiology: SpecialistOpinion | None, facts=None):
        """始终从初评候选表按号取出完整模式。只读，不允许用全局枚举自由判型。"""
        options = radiology.pattern_map if radiology else {}
        if set(self.pattern_order) != set(options):
            raise ValueError("影像排序必须且只能包含初评候选编号")
        check_pairs(self.pattern_order, self.pattern_comparisons, facts)
        if any(pair.coexisting for pair in self.pattern_comparisons):
            raise ValueError("不能以并存为由合成未提名的影像模式")
        refs = set(self.pattern_fact_ids)
        if len(refs) != len(self.pattern_fact_ids):
            raise ValueError("影像判型引用不得重复")
        if facts is not None and not refs <= set(facts):
            raise ValueError("影像取舍引用了不可见的事实")
        if not options:
            if self.pattern_choice or refs or self.pattern_withdrawals:
                raise ValueError("无初评影像候选，不能选择模式")
            return None
        if not self.pattern_reason.strip():
            raise ValueError("须记录影像取舍或撤回的实际依据与原因")
        if not self.pattern_choice:
            if set(self.pattern_withdrawals) != set(options):
                raise ValueError("只要还有可选候选就须选定一个，全部失据须逐项说明")
            original = {fid for item in options.values() for fid in item.supporting_fact_ids
                        if CT_OBSERVATION_ID.fullmatch(fid)}
            if facts is not None and original.intersection(facts) and not refs:
                raise ValueError("已有图像依据仍在时，撤回全部候选须列出实际反证")
            return None
        if self.pattern_withdrawals:
            raise ValueError("保留影像首选与撤回全部候选不能同时成立")
        if self.pattern_order[0] != self.pattern_choice:
            raise ValueError("唯一影像选择须与本版排序第一位一致")
        if not any(CT_OBSERVATION_ID.fullmatch(fid) for fid in refs):
            raise ValueError("选择影像模式须有直接图像依据")
        if self.pattern_choice != "P1" and not any(
            CT_OBSERVATION_ID.fullmatch(fid)
            for pair in self.pattern_comparisons
            if pair.preferred == self.pattern_choice and "P1" in (pair.left, pair.right)
            for fid in pair.decisive
        ):
            raise ValueError("改动初评首选须在相对 P1 的区分依据中引用直接图像观察")
        return options[self.pattern_choice]


class MergedEvidenceSummary(EvidenceSynthesis):
    """合并判断和会诊前病历中已经送检的项目。"""

    pending_gaps: list[GlobalEvidenceGap] = Field(
        default_factory=list,
        description="已送检待回报的全局在途检查清单。",
    )


def workup_name(item: str, *, is_pending: bool) -> str:
    """将 T0 在途状态映射为统一的追踪动作。"""
    return f"追踪已送检结果：{item}" if is_pending else item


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


class GatingDraft(BaseModel, extra="forbid"):
    """主持人的阶段选择、候选排序和处置意见。"""

    admission: Stage3Assessment | None = None
    comparisons: list[PairComparison] = Field(default_factory=list, description="所有病因候选按原名逐对比较。")
    opposing_fact_ids: dict[str, list[NonBlank]] = Field(default_factory=dict, description="逐项病因的实际反证。")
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
        validate_diagnoses(self.final_stage, self.conclusions, self.comparisons, self.opposing_fact_ids, self.admission)
        return self


def reported_clinical_ids(views: CaseViews) -> set[str]:
    """个体化安全依据按临床视图和回报状态确定，不由事实编号的字母推断。"""
    return {fact.fact_id for view in (views.pulmonology_view, views.rheumatology_view)
            for fact in view.clinical_facts if fact.polarity != "pending"}


class SharedMDDState(BaseModel):
    """团队级动态共享状态板。"""

    case_id: CaseId
    ablation_mode: AblationMode = "full"
    base_anchors: BaseAnchors = Field(default_factory=BaseAnchors)
    source_facts: dict[str, str] = Field(default_factory=dict, exclude=True)
    pending_facts: dict[str, str] = Field(default_factory=dict, exclude=True)
    polarities: dict[str, str] = Field(default_factory=dict, exclude=True)
    clinical_fact_ids: set[str] = Field(default_factory=set, exclude=True)
    max_rounds: int | None = Field(default=None, ge=0)
    current_round: int = Field(default=0, ge=0)
    active_specialties: list[Specialty] = Field(default_factory=list)
    has_hrct: bool = False
    visual_review_scope: str | None = Field(default=None, exclude=True)
    ct_availability: str | None = Field(default=None, exclude=True)
    ct_quant: CTQuantRecord | None = None
    initial_opinions: dict[Specialty, SpecialistOpinion] = Field(default_factory=dict)
    latest_opinions: dict[Specialty, SpecialistOpinion] = Field(default_factory=dict)
    arbitration_rounds: list[ArbitrationRoundRecord] = Field(default_factory=list)
    conflicts: list[ConflictRecord] = Field(default_factory=list)
    merged_evidence: MergedEvidenceSummary | None = None
    gating_decision: GatingDecision | None = None
