"""团队编排共享状态板、受控解封复核、全局证据合并与门控裁决契约。"""

from __future__ import annotations

from decimal import Decimal
import re
from typing import Annotated, Literal, NamedTuple

from pydantic import BaseModel, Field, StringConstraints, model_validator

from schemas.case_views import CaseId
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
        default_factory=list, description="影像复核需要的共享板临床或病理事实编号，限与本问题直接有关的条目。"
    )
    clinical_hypothesis: NonBlank | None = Field(
        default=None, description="仅影像复核可选的待验证鉴别假设，不含来源、置信度或他科推理。"
    )
    quantitative_only: bool = Field(default=False, description="仅核对已测定量值，完全不涉及影像形态。")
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


class ArbitrationRoundRecord(BaseModel):
    """单轮团队仲裁与定向核查记录。"""

    conflicts: list[ConflictRecord] = Field(default_factory=list)
    round_index: int = Field(ge=1, description="仲裁轮次序号（从 1 开始）。")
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

    item: NonBlank = Field(description="建议补充的检查、追问病史或复核项目名称（简洁明确）。")
    priority: WorkupPriority = Field(
        description="优先级：essential（最小必要）/ targeted（针对性关键鉴别）/ optional（补充参考）。"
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


# 剂量只在结构化方案中生成，诊断叙述与安全核查不能另开方案。
TREATMENT_RECOMMENDATION_RE = re.compile(
    r"(?:建议|拟予|推荐|给予|启动|开始|调整|处方)[^。\n]{0,20}"
    r"(?:口服|静脉|泼尼松|甲泼尼龙|糖皮质激素|免疫抑制剂|吡非尼酮|尼达尼布|"
    r"环磷酰胺|硫唑嘌呤|吗替麦考酚酯|他克莫司|利妥昔单抗|抗纤维化药物|治疗方案)",
    re.IGNORECASE,
)
_NUM = r"\d+(?:\.\d+)?"
_RANGE_SEP = r"\s*(?:[~～\-–—]|至|到)\s*"
_UNIT = r"(?:(?:mg|mcg|[μµu]g|g|iu|ml)(?![a-z])|毫克|微克|克|片|粒|胶囊|毫升|单位)"
_NO_CONC = r"(?!\s*/\s*(?:dl|l|升)(?![a-z]))"
_DENOM = r"(?:\s*/\s*(?:kg|公斤|千克|m[²2]))?"
_DOSE_AMOUNT = (
    rf"(?<![\d.])(?:{_NUM}(?:\s*{_UNIT}{_NO_CONC}{_DENOM})?{_RANGE_SEP})?"
    rf"{_NUM}\s*{_UNIT}{_NO_CONC}{_DENOM}"
)
_DOSE_ENTRY_RE = re.compile(
    rf"(?<![\d.])"
    rf"(?:(?P<lo>{_NUM})(?:\s*(?P<lo_unit>{_UNIT}){_NO_CONC}(?P<lo_denom>{_DENOM}))?{_RANGE_SEP})?"
    rf"(?P<val>{_NUM})\s*(?P<unit>{_UNIT}){_NO_CONC}(?P<denom>{_DENOM})",
    re.I,
)
_PRESCRIPTION_UNIT = r"(?:(?:mg|mcg|[μµu]g|g|iu)(?![a-z])|毫克|微克|克|片|粒|胶囊|单位)"
_PRESCRIPTION_DOSE_AMOUNT = (
    rf"(?<![\d.])(?:{_NUM}(?:\s*{_PRESCRIPTION_UNIT}{_NO_CONC}{_DENOM})?{_RANGE_SEP})?"
    rf"{_NUM}\s*{_PRESCRIPTION_UNIT}{_NO_CONC}{_DENOM}"
)
# 非处方区禁令排除液体体积 ml/毫升，避免误杀 BALF 灌洗量或标本采样量。
DOSE_PATTERN = re.compile(
    _PRESCRIPTION_DOSE_AMOUNT + r"|(?:每日|每天|每周)\s*[一二三四两\d]+\s*次|\b(?:qd|bid|tid|qid)\b",
    re.I,
)
_HISTORICAL_OR_SAMPLING_RE = re.compile(
    r"(?:既往|曾(?:经)?(?:服|用|口服|静滴|静脉|予|行|接受)|入院前|外院|"
    r"目前正(?:在)?(?:服|用)|现(?:正)?(?:服|用)|已(?:停用|服用|使用)|病史|"
    r"灌洗|抽液|留取|胸水|痰液|血量)"
)
_NEW_PRESCRIPTION_VERB_RE = re.compile(
    r"(?:建议|拟予|推荐|给予|启动|开始|调整|处方|加用)"
)


def contains_unscoped_prescription(
    text: str,
    *,
    check_recommendation: bool = True,
) -> bool:
    """判定非处方叙述字段是否夹带新开处方或剂量（放行纯既往用药史与采样体积）。"""
    for clause in re.split(r"[。；;！!\n]+", text):
        part = clause.strip()
        if not part:
            continue
        if (
            _HISTORICAL_OR_SAMPLING_RE.search(part)
            and not _NEW_PRESCRIPTION_VERB_RE.search(part)
        ):
            continue
        if DOSE_PATTERN.search(part) or (
            check_recommendation and TREATMENT_RECOMMENDATION_RE.search(part)
        ):
            return True
    return False

_UNIT_MAP = {
    "mg": "mg",
    "毫克": "mg",
    "mcg": "mcg",
    "μg": "mcg",
    "µg": "mcg",
    "ug": "mcg",
    "微克": "mcg",
    "g": "g",
    "克": "g",
    "iu": "iu",
    "单位": "iu",
    "ml": "ml",
    "毫升": "ml",
}
_DENOM_MAP = {
    "kg": "/kg",
    "公斤": "/kg",
    "千克": "/kg",
    "m²": "/m2",
    "m2": "/m2",
}


def _fmt_decimal(d: Decimal) -> str:
    text = format(d, "f")
    return text.rstrip("0").rstrip(".") if "." in text else text


def _normalize_unit(unit: str, denom: str | None) -> str:
    u = unit.casefold()
    norm_u = _UNIT_MAP.get(u, u)
    if not denom:
        return norm_u
    d = re.sub(r"[\s/]+", "", denom).casefold()
    return norm_u + _DENOM_MAP.get(d, f"/{d}")


class _DoseSpan(NamedTuple):
    lo: Decimal
    hi: Decimal
    unit_key: str

    def format(self) -> str:
        if self.lo == self.hi:
            return f"{_fmt_decimal(self.lo)}{self.unit_key}"
        return f"{_fmt_decimal(self.lo)}~{_fmt_decimal(self.hi)}{self.unit_key}"


def _parse_dose_spans(text: str) -> list[_DoseSpan]:
    spans: list[_DoseSpan] = []
    for match in _DOSE_ENTRY_RE.finditer(text):
        val_d = Decimal(match.group("val"))
        right_unit_key = _normalize_unit(match.group("unit"), match.group("denom"))
        lo_raw = match.group("lo")
        if lo_raw is None:
            spans.append(_DoseSpan(val_d, val_d, right_unit_key))
            continue
        lo_d = Decimal(lo_raw)
        lo_unit_raw = match.group("lo_unit")
        if lo_unit_raw is not None:
            left_unit_key = _normalize_unit(lo_unit_raw, match.group("lo_denom"))
            if left_unit_key != right_unit_key:
                spans.append(_DoseSpan(lo_d, lo_d, left_unit_key))
                spans.append(_DoseSpan(val_d, val_d, right_unit_key))
                continue
        spans.append(_DoseSpan(min(lo_d, val_d), max(lo_d, val_d), right_unit_key))
    return spans


def _span_covered(span: _DoseSpan, excerpt_spans: list[_DoseSpan]) -> bool:
    return any(
        ex.unit_key == span.unit_key and ex.lo <= span.lo and span.hi <= ex.hi
        for ex in excerpt_spans
    )


def dose_amounts(text: str) -> set[str]:
    """保留剂量的规范化数值、单位与体重或体表面积分母，展开区间端点。"""
    result: set[str] = set()
    for span in _parse_dose_spans(text):
        result.add(f"{_fmt_decimal(span.lo)}{span.unit_key}")
        result.add(f"{_fmt_decimal(span.hi)}{span.unit_key}")
    return result


class MedicationPlan(BaseModel):
    """主持人定稿，临床报告按原值展示。"""

    drug: NonBlank = Field(description="药物通用名，外文指南请同时列出所引原文中的名称")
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
    dose_excerpt: NonBlank = Field(description="该片段直接支持剂量和给药安排的连续原文")

    @model_validator(mode="after")
    def _check_scope(self) -> MedicationPlan:
        names = [name.strip().casefold() for name in re.split(r"[（()）]", self.drug) if name.strip()]
        if not any(name in self.dose_excerpt.casefold() for name in names):
            raise ValueError("剂量原文须包含对应药名，外文通用名可以括注")
        if not _parse_dose_spans(self.dose):
            raise ValueError("剂量必须含数值与单位")
        excerpt_spans = _parse_dose_spans(self.dose_excerpt)
        unmatched: list[str] = []
        for field_name, value in (
            ("dose", self.dose),
            ("route", self.route),
            ("frequency", self.frequency),
            ("duration", self.duration),
            ("adjustment", self.adjustment),
        ):
            for span in _parse_dose_spans(value):
                if not _span_covered(span, excerpt_spans):
                    item = f"{field_name}={span.format()}"
                    if item not in unmatched:
                        unmatched.append(item)
        if unmatched:
            raise ValueError(
                f"起始及调整剂量须与所引原文一致，以下剂量未在 dose_excerpt 中找到对应原文：{', '.join(unmatched)}"
            )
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
        default=None, description="当前不需用药或缺乏可靠剂量依据时，明确暂不列出药物方案的原因及复评条件。"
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
        if bool(self.medications) == bool(self.withholding_reason):
            raise ValueError("请提供具体用药方案，或明确暂不提供方案的原因")
        ids = {c.chunk_id for c in self.cited_guidelines}
        if any(m.chunk_id not in ids for m in self.medications):
            raise ValueError("每项药物方案都须绑定已引用的用药指南")
        for text in (self.core_strategy, self.pre_treatment_safety, self.supportive_and_comorbidity_care,
                     self.monitoring_and_followup, self.withholding_reason):
            if text and contains_unscoped_prescription(text, check_recommendation=False):
                raise ValueError("给药细节请仅填入可追溯的药物方案")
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
        text_fields = [self.stage_rationale]
        for c in self.conclusions:
            text_fields.extend([c.diagnosis, c.rationale, *c.limiting_points])
        for w in self.recommended_workups:
            text_fields.extend([w.item, w.purpose, w.expected_impact, w.feasibility_note])
        if any(contains_unscoped_prescription(t) for t in text_fields):
            raise ValueError("诊断与检查建议不得夹带处方或剂量，请只在完整治疗方案中列出给药细节")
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
    gating_decision: GatingDecision | None = None
