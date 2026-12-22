"""机制 B：团队级可靠性感知对比证伪与 Shafer 折扣证据融合。"""

from __future__ import annotations

from collections.abc import Callable, Sequence
import json
from pathlib import Path
import re
from typing import Literal

from pydantic import BaseModel, Field
from pydantic_ai import Agent, ModelRetry, UsageLimits
from pydantic_ai.models import Model

from agents.radiology_agent.reading_sheet import format_reading_for_prompt
from agents.specialist_runtime import managed_specialist_model, validate_fact_ids
from configs.llm_config import LLMConfig, LLMParams
from llm.client import ProgressCallback, run_agent_sync
from mdd_orchestrator.boundary_probe import (
    are_etiologies_equivalent,
    are_etiologies_equivalent_batch,
    build_anchor_free_evidence_snapshot,
    does_diagnosis_match_imaging_pattern,
    normalize_etiology_label,
    normalize_pattern_label,
    run_boundary_probe,
    run_boundary_probes_batch,
    states_differ,
)
from mdd_orchestrator.chair import (
    DEBIAS_QUERY_RE,
    _allocate_unique_id,
    _raise_collected_retries,
    collect_board_fact_ids,
    normalize_non_radiology_query,
    validate_active_specialties,
)
from schemas.mdd_state import (
    ContrastivePivotRecord,
    DiagnosticAxisState,
    DiscountedFusionRecord,
    FalsificationResult,
    ObservedEvidenceItem,
    QueryResponse,
    SharedMDDState,
    TargetedQuery,
)
from schemas.radiology_reading import HRCTReadingRecord, HRCTSignKey
from schemas.specialist_opinion import SupportStrength
from tools.ct_quant.schema import format_quant_for_prompt
from tools.ct_reader.cache import CTObservationRecord

_PROMPT_PATH = Path(__file__).resolve().parent / "prompts" / "mechanism_b_plan.md"

_SUPPORT_MASS: dict[SupportStrength, float] = {
    "strong": 0.85,
    "moderate": 0.60,
    "weak": 0.30,
}

_DISTRIBUTION_SCALAR_KEYS: frozenset[HRCTSignKey] = frozenset({
    "craniocaudal",
    "symmetry",
    "axial",
    "subpleural_sparing",
})

_SIGN_NODE_GETTERS: dict[HRCTSignKey, Callable[[HRCTReadingRecord], BaseModel]] = {
    "reticulation": lambda r: r.fibrosis.reticulation,
    "traction_bronchiectasis": lambda r: r.fibrosis.traction_bronchiectasis,
    "honeycombing": lambda r: r.fibrosis.honeycombing,
    "architectural_distortion": lambda r: r.fibrosis.architectural_distortion,
    "lobar_volume_loss": lambda r: r.fibrosis.lobar_volume_loss,
    "ggo": lambda r: r.infiltrative_active.ggo,
    "consolidation": lambda r: r.infiltrative_active.consolidation,
    "nodules": lambda r: r.infiltrative_active.nodules,
    "mosaic_attenuation": lambda r: r.small_airway.mosaic_attenuation,
    "air_trapping": lambda r: r.small_airway.air_trapping,
    "three_density_sign": lambda r: r.small_airway.three_density_sign,
    "cysts": lambda r: r.cystic_emphysema.cysts,
    "emphysema_bullae": lambda r: r.cystic_emphysema.emphysema_bullae,
    "lymphadenopathy": lambda r: r.other_findings.lymphadenopathy,
    "pleural_effusion": lambda r: r.other_findings.pleural_effusion,
    "pleural_thickening": lambda r: r.other_findings.pleural_thickening,
    "pleural_calcification": lambda r: r.other_findings.pleural_calcification,
    "esophagus": lambda r: r.other_findings.esophagus,
}

_META_SUBFIELDS: frozenset[str] = frozenset({
    "status",
    "unassessable_reason",
    "supporting_fact_ids",
    "note",
})

_SIGN_TERMS: dict[HRCTSignKey, tuple[str, ...]] = {
    "subpleural_sparing": (
        r"\bsubpleural\s+sparing\b",
        r"\bspared\s+subpleural\b",
        "胸膜下豁免",
        "胸膜下区相对正常",
    ),
    "reticulation": (r"\breticulation\b", r"\breticular\b", "网状影", "网格影"),
    "traction_bronchiectasis": (
        r"\btraction\s+bronchi(?:ectasis|olectasis)\b",
        "牵拉性支气管扩张",
        "牵拉支扩",
    ),
    "honeycombing": (r"\bhoneycomb(?:ing|ed)?\b", "蜂窝样改变", "蜂窝影", "蜂窝"),
    "architectural_distortion": (
        r"\barchitectural\s+distortion\b",
        "结构扭曲",
    ),
    "lobar_volume_loss": (
        r"\b(?:lobar\s+)?volume\s+loss\b",
        "肺叶体积缩小",
        "肺叶容积缩小",
    ),
    "ggo": (r"\bground[\s-]glass(?:\s+opacit(?:y|ies))?\b", r"\bggo\b", "磨玻璃影", "磨玻璃"),
    "consolidation": (r"\bconsolidation\b", "实变"),
    "nodules": (r"\bnodules?\b", r"\bnodular\b", "结节影", "结节"),
    "mosaic_attenuation": (
        r"\bmosaic\s+(?:attenuation|perfusion)\b",
        "马赛克灌注",
        "马赛克样密度",
        "马赛克征",
    ),
    "air_trapping": (r"\bair\s+trapping\b", "空气潴留"),
    "three_density_sign": (
        r"\bthree[\s-]density\s+sign\b",
        r"\bheadcheese\s+sign\b",
        "三密度征",
    ),
    "cysts": (r"\bcysts?\b", "肺囊肿", "囊状影", "囊肿"),
    "emphysema_bullae": (
        r"\bemphysema\b",
        r"\bbull(?:a|ae|ous)\b",
        "肺气肿",
        "肺大疱",
    ),
    "lymphadenopathy": (
        r"\blymphadenopathy\b",
        r"\benlarged\s+lymph\s+nodes?\b",
        "淋巴结肿大",
    ),
    "pleural_effusion": (r"\bpleural\s+effusion\b", "胸腔积液"),
    "pleural_thickening": (r"\bpleural\s+thickening\b", "胸膜增厚"),
    "pleural_calcification": (
        r"\bpleural\s+calcification\b",
        r"\bcalcified\s+pleural\s+plaques?\b",
        "胸膜钙化",
    ),
    "pulmonary_artery": (
        r"\bpulmonary\s+artery\s+(?:enlargement|dilation|dilatation)\b",
        r"\bpa\s+enlargement\b",
        "肺动脉增宽",
        "肺动脉扩张",
    ),
    "esophagus": (
        r"\besophageal\s+(?:dilation|dilatation)\b",
        r"\bdilated\s+esophagus\b",
        "食管扩张",
    ),
}

_EN_NEG_PREFIX = r"\b(?:no|without|absent|negative\s+for|free\s+of)\s+(?:definite\s+|significant\s+|obvious\s+|clear\s+|evident\s+)?"
_EN_NEG_SUFFIX = r"\s+(?:is|are|was|were)?\s*(?:absent|not\s+(?:seen|present|identified|evident|appreciated|observed)|negative)\b"
_ZH_NEG_PREFIX = r"(?:无|未见|未发现|不伴|缺乏|除外)(?:明显|典型|明确|确切)?"
_ZH_NEG_SUFFIX = r"(?:阴性|未见|不存在|缺如)"


def _compile_polarity_patterns() -> dict[HRCTSignKey, tuple[re.Pattern[str], re.Pattern[str]]]:
    compiled: dict[HRCTSignKey, tuple[re.Pattern[str], re.Pattern[str]]] = {}
    for sign_key, terms in _SIGN_TERMS.items():
        en_terms = [t for t in terms if t.isascii()]
        zh_terms = [t for t in terms if not t.isascii()]
        neg_parts: list[str] = []
        pos_parts: list[str] = []
        if en_terms:
            en_alt = "(?:" + "|".join(en_terms) + ")"
            neg_parts.append(f"(?:{_EN_NEG_PREFIX}{en_alt}|{en_alt}{_EN_NEG_SUFFIX})")
            pos_parts.append(en_alt)
        if zh_terms:
            zh_alt = "(?:" + "|".join(zh_terms) + ")"
            neg_parts.append(f"(?:{_ZH_NEG_PREFIX}{zh_alt}|{zh_alt}{_ZH_NEG_SUFFIX})")
            pos_parts.append(zh_alt)
        compiled[sign_key] = (
            re.compile("|".join(neg_parts), re.I),
            re.compile("|".join(pos_parts), re.I),
        )
    return compiled


_SIGN_POLARITY_PATTERNS = _compile_polarity_patterns()

_CONFLICT_POLARITY_PENALTY = 0.70
_LIMITED_BY_EXAM_CAP = 0.35
_NOT_RECORDED_CAP = 0.50

_TERSE_NEG_RE = re.compile(
    r"^\s*(?:no|none|absent|negative)\b|\b(?:not\s+(?:seen|present|identified|evident|observed)|absent|negative)\b|未见|无明确|明确无|不存在|阴性",
    re.I,
)
_TERSE_POS_RE = re.compile(
    r"\b(?:yes|present|mild|moderate|severe|bilateral|unilateral|diffuse|subpleural|basal|lower|upper|focal|multifocal|extensive)\b|存在|可见|阳性|轻度|中度|重度",
    re.I,
)
_COMPARE_PROMPT_RE = re.compile(r"^\s*compare\s+.+\s+versus\s+", re.I)


class CandidatePivotDraft(BaseModel):
    """LLM 规划的候选承重证据及其去偏置核查草案。"""

    evidence: ObservedEvidenceItem
    cross_modal_tension: bool = Field(default=False)
    tension_summary: str = Field(default="")
    candidate_query: TargetedQuery | None = Field(default=None)


class DisputedAxisDraft(BaseModel):
    """存在跨模态竞争候选的诊断轴及对立候选列表。"""

    axis: Literal["imaging_pattern", "primary_etiology"]
    original_top: str = Field(
        description="简短规范标签，禁止附带括号注释、征象枚举或长句说明；imaging_pattern 轴优先使用 14 项 HRCTPattern 标准名称（如 UIP型、NSIP型、OP型、混合型）。"
    )
    alternative_candidates: list[str] = Field(
        default_factory=list,
        description="主要对立竞争候选的简短规范标签列表，禁止附带括号注释、征象枚举或长句说明。",
    )


_CLAUSE_PUNCT_RE = re.compile(r"[，；、,;]")
_HAS_PAREN_RE = re.compile(r"[（()）]")


def _is_overlong_axis_label(label: str) -> bool:
    cleaned = label.strip()
    if not cleaned:
        return True
    if len(cleaned) > 28:
        return True
    if _CLAUSE_PUNCT_RE.search(cleaned):
        return True
    if _HAS_PAREN_RE.search(cleaned) and len(cleaned) > 18:
        return True
    return False


class MechanismBPlanDraft(BaseModel):
    """机制 B 候选提取阶段的结构化输出。"""

    candidates: list[CandidatePivotDraft] = Field(default_factory=list)
    disputed_axes: list[DisputedAxisDraft] = Field(default_factory=list)


class MechanismBPlan(BaseModel):
    """机制 B 完成一阶对比探测与可靠度评分后的执行计划。"""

    baseline_state: DiagnosticAxisState
    candidate_evidence_count: int = 0
    pivots: list[ContrastivePivotRecord] = Field(default_factory=list)
    dispatched_queries: list[TargetedQuery] = Field(default_factory=list)
    disputed_axes: list[DisputedAxisDraft] = Field(default_factory=list)
    probes_used: int = 0
    query_to_evidence_id: dict[str, str] = Field(default_factory=dict)


def _has_cross_observation_conflict(
    sign_key: HRCTSignKey | None,
    raw_ct_observations: Sequence[CTObservationRecord],
) -> bool:
    if not sign_key or not raw_ct_observations:
        return False
    patterns = _SIGN_POLARITY_PATTERNS.get(sign_key)
    if patterns is None:
        return False
    neg_re, pos_re = patterns
    saw_pos = False
    saw_neg = False
    for rec in raw_ct_observations:
        text = (rec.text or "").strip()
        if not text:
            continue
        has_neg = bool(neg_re.search(text))
        stripped = neg_re.sub(" ", text) if has_neg else text
        has_pos = bool(pos_re.search(stripped))
        if has_neg or has_pos:
            if has_neg:
                saw_neg = True
            if has_pos:
                saw_pos = True
        elif (
            rec.kind == "probe"
            and rec.prompt
            and not _COMPARE_PROMPT_RE.search(rec.prompt)
            and pos_re.search(rec.prompt)
        ):
            # 视觉追问返回简短答复（如 "Bilateral; moderate." / "No; diffuse."）未重复征象名时，结合单征象 prompt 判极性
            if _TERSE_NEG_RE.search(text):
                saw_neg = True
            elif _TERSE_POS_RE.search(text):
                saw_pos = True
        if saw_pos and saw_neg:
            return True
    return False


def _count_node_subfield_detail(node: BaseModel) -> tuple[int, int]:
    """通用统计结构化征象节点的形态/程度/分布细分字段完整度（涵盖单值与列表字段）。"""
    total = 0
    specified = 0
    for field_name in type(node).model_fields:
        if field_name in _META_SUBFIELDS:
            continue
        total += 1
        val = getattr(node, field_name)
        if isinstance(val, list):
            if len(val) > 0:
                specified += 1
        elif val is not None and val != "not_specified" and str(val).strip() != "":
            specified += 1
    return specified, total


def _score_radiology_sign_from_reading(
    sign_key: HRCTSignKey | None,
    reading: HRCTReadingRecord | None,
) -> tuple[float, list[str]]:
    """对全部 23 项 HRCTSignKey 使用统一、无征象偏心的结构化完整度公式计分。"""
    if reading is None:
        return 0.50, ["缺少结构化阅片记录，无法核实征象细分形态"]
    if not sign_key:
        return 0.65, ["未绑定具体 HRCT 征象键名，按默认中等可靠度计"]

    if sign_key in _DISTRIBUTION_SCALAR_KEYS:
        val = getattr(reading.distribution, sign_key)
        if val == "unassessable":
            return 0.25, [f"{sign_key} 分布受限无法评估"]
        if val == "not_specified":
            return 0.35, [f"{sign_key} 分布未明确"]
        return 0.80, [f"{sign_key} 分布已明确记录为 {val}"]

    if sign_key == "pulmonary_artery":
        pa = reading.other_findings.pulmonary_artery
        statuses = (pa.mpa_enlarged, pa.pa_ao_ratio_enlarged)
        if "unassessable" in statuses:
            return 0.25, ["肺动脉径线评估受限无法判定"]
        if all(s == "not_reported" for s in statuses):
            return 0.35, ["肺动脉径线指标均未见报告"]
        if "not_reported" in statuses:
            return 0.60, ["肺动脉径线仅部分指标完成报告"]
        return 0.85, ["肺动脉主干及 PA/Ao 比值均已明确评估"]

    node = _SIGN_NODE_GETTERS[sign_key](reading)
    status = getattr(node, "status")
    if status == "unassessable":
        reason = getattr(node, "unassessable_reason", None)
        return 0.25, [f"{sign_key} 受限无法评估：{reason or '扫描条件受限'}"]
    if status == "not_reported":
        return 0.35, [f"{sign_key} 在阅片表中未见报告"]
    if status in {"absent", "normal"}:
        return 0.80, [f"{sign_key} 明确记录为 {status}"]

    specified, total = _count_node_subfield_detail(node)
    if total == 0:
        return 0.80, [f"{sign_key} 已明确记录为 {status}"]
    ratio = specified / total
    score = round(0.30 + 0.65 * ratio, 4)
    return score, [f"{sign_key} 细分形态字段已明确 {specified}/{total} 项"]


def compute_evidence_reliability(
    item: ObservedEvidenceItem,
    *,
    reading: HRCTReadingRecord | None,
    raw_ct_observations: Sequence[CTObservationRecord],
    pending_fact_ids: Sequence[str],
    recheck_responses: Sequence[QueryResponse] = (),
) -> tuple[float, list[str]]:
    """根据结构化元数据确定性计算单条证据的客观可靠度 alpha ∈ [0.25, 1.0]。"""
    reasons: list[str] = []
    if item.modality == "ct_quant":
        score = 0.92
        reasons.append("全分辨率 3D 定量分割实测结果")
    elif item.modality == "pathology":
        score = 0.95
        reasons.append("已回报书面组织病理报告")
    elif item.modality in {"clinical_lab", "clinical_history"}:
        pending_set = set(pending_fact_ids)
        if any(fid in pending_set for fid in item.supporting_fact_ids):
            score = 0.40
            reasons.append("引用事实包含在途待回报项")
        else:
            score = 0.90
            reasons.append("已核实的客观临床/化验记录")
    else:
        score, rad_reasons = _score_radiology_sign_from_reading(item.sign_key, reading)
        reasons.extend(rad_reasons)
        if _has_cross_observation_conflict(item.sign_key, raw_ct_observations):
            score *= _CONFLICT_POLARITY_PENALTY
            reasons.append("多次 CT 视觉观察对该征象存在前后矛盾")

    if recheck_responses:
        item_fids = set(item.supporting_fact_ids)
        for resp in recheck_responses:
            if resp.target_specialty != item.source_specialty:
                continue
            fids_overlap = (
                not item_fids
                or not resp.supporting_fact_ids
                or bool(item_fids & set(resp.supporting_fact_ids))
            )
            if not fids_overlap:
                continue
            if resp.status == "limited_by_exam":
                score = min(score, _LIMITED_BY_EXAM_CAP)
                reasons.append("定向复核明确报告检查条件受限（limited_by_exam）")
                break
            if resp.status == "not_recorded":
                score = min(score, _NOT_RECORDED_CAP)
                reasons.append("定向复核回报关键佐证或方法学复核未记录（not_recorded）")
                break

    bounded = round(max(0.25, min(1.0, score)), 4)
    return bounded, reasons


def shafer_discount(
    bba: dict[str, float],
    alpha: float,
) -> tuple[dict[str, float], float]:
    """精确执行 Shafer 可靠度折扣：m^alpha(A)=alpha*m(A), m^alpha(Omega)=(1-alpha)+alpha*m(Omega)。"""
    clamped = max(0.0, min(1.0, alpha))
    clean = {k: max(0.0, float(v)) for k, v in bba.items()}
    mass_sum = sum(clean.values())
    if mass_sum > 1.0:
        clean = {k: v / mass_sum for k, v in clean.items()}
        omega = 0.0
    else:
        omega = 1.0 - mass_sum
    discounted = {k: clamped * v for k, v in clean.items()}
    discounted_omega = (1.0 - clamped) + clamped * omega
    return discounted, discounted_omega


def dempster_combine(
    sources: Sequence[tuple[dict[str, float], float]],
) -> tuple[dict[str, float], float]:
    """在单元素候选集与全集不确定度 Omega 上执行精确 Dempster 正交融合。"""
    if not sources:
        return {}, 1.0

    fused_mass = dict(sources[0][0])
    fused_omega = float(sources[0][1])

    for next_mass, next_omega in sources[1:]:
        new_mass: dict[str, float] = {}
        keys = set(fused_mass) | set(next_mass)
        conflict = 0.0
        for a, ma in fused_mass.items():
            for b, mb in next_mass.items():
                if a != b:
                    conflict += ma * mb
        normalizer = 1.0 - conflict
        if normalizer <= 1e-9:
            return {k: 0.0 for k in keys}, 1.0
        for k in keys:
            mk_a = fused_mass.get(k, 0.0)
            mk_b = next_mass.get(k, 0.0)
            val = (mk_a * mk_b + mk_a * next_omega + fused_omega * mk_b) / normalizer
            if val > 0.0:
                new_mass[k] = val
        new_omega = (fused_omega * next_omega) / normalizer
        fused_mass = new_mass
        fused_omega = new_omega

    return {k: round(v, 4) for k, v in fused_mass.items()}, round(max(0.0, min(1.0, fused_omega)), 4)


def evaluate_discounted_fusion(
    axis: Literal["imaging_pattern", "primary_etiology"],
    *,
    original_top: str,
    alternative_candidates: Sequence[str],
    specialty_supports: dict[str, dict[str, SupportStrength]],
    specialty_alphas: dict[str, float],
    counterfactual_alternative: str | None = None,
    recheck_overturned: bool = False,
    confirm_threshold: float = 0.75,
    revision_margin: float = 0.05,
) -> DiscountedFusionRecord:
    """将各专科同轴直接支持强度经 Shafer 折扣与 Dempster 融合输出重称重结论（双轴对称）。"""
    norm_fn = normalize_pattern_label if axis == "imaging_pattern" else normalize_etiology_label
    orig_key = norm_fn(original_top)
    candidates = [original_top, *[c for c in alternative_candidates if norm_fn(c) != orig_key]]

    discounted_sources: dict[str, float] = {}
    orig_supporting_specs: list[str] = []
    bbas: list[tuple[dict[str, float], float]] = []
    for spec, supports in specialty_supports.items():
        if not supports:
            continue
        raw_bba: dict[str, float] = {}
        for label, strength in supports.items():
            key = norm_fn(label)
            if not key:
                continue
            mass = _SUPPORT_MASS[strength]
            raw_bba[key] = max(raw_bba.get(key, 0.0), mass)
        if not raw_bba:
            continue
        if orig_key in raw_bba:
            orig_supporting_specs.append(spec)
        alpha = specialty_alphas.get(spec, 0.90)
        discounted_sources[spec] = round(alpha, 4)
        bbas.append(shafer_discount(raw_bba, alpha))

    fused_beliefs, fused_uncertainty = dempster_combine(bbas)
    key_to_display: dict[str, str] = {orig_key: original_top}
    for cand in alternative_candidates:
        ck = norm_fn(cand)
        if ck and ck not in key_to_display:
            key_to_display[ck] = cand

    cf_clean = (counterfactual_alternative or "").strip()
    cf_key = norm_fn(cf_clean) if cf_clean else ""

    if not fused_beliefs:
        return DiscountedFusionRecord(
            axis=axis,
            candidates=candidates,
            original_top=original_top,
            fused_top=original_top,
            revised=False,
            fused_beliefs={},
            fused_uncertainty=fused_uncertainty,
            discounted_sources=discounted_sources,
            outcome="no_conflict",
            audit_note="未收集到可参与该轴直接融合的有效专科支持度。",
        )

    ranked = sorted(fused_beliefs.items(), key=lambda kv: kv[1], reverse=True)
    top_key, top_belief = ranked[0]
    orig_belief = fused_beliefs.get(orig_key, 0.0)
    orig_min_alpha = min(
        (specialty_alphas.get(s, 0.90) for s in orig_supporting_specs),
        default=1.0,
    )
    fused_top_display = key_to_display.get(top_key, top_key)

    if recheck_overturned:
        new_top = (
            fused_top_display
            if top_key != orig_key
            else (cf_clean if cf_key and cf_key != orig_key else "")
        )
        if new_top:
            return DiscountedFusionRecord(
                axis=axis,
                candidates=candidates,
                original_top=original_top,
                fused_top=new_top,
                revised=True,
                fused_beliefs=fused_beliefs,
                fused_uncertainty=fused_uncertainty,
                discounted_sources=discounted_sources,
                outcome="revised_by_recheck",
                audit_note=f"定向复核已直接修订原结论，转向支持 {new_top}。",
            )

    if (
        len(discounted_sources) >= 2
        and top_key != orig_key
        and orig_min_alpha < confirm_threshold
        and (top_belief - orig_belief) > revision_margin
    ):
        return DiscountedFusionRecord(
            axis=axis,
            candidates=candidates,
            original_top=original_top,
            fused_top=fused_top_display,
            revised=True,
            fused_beliefs=fused_beliefs,
            fused_uncertainty=fused_uncertainty,
            discounted_sources=discounted_sources,
            outcome="revised_by_discounting",
            audit_note=(
                f"原结论支撑支点复核后可靠度偏低（α={orig_min_alpha:.2f}），"
                f"经多源同轴 Shafer 折扣融合后 {fused_top_display}（{top_belief:.2f}）"
                f"高于原判断 {original_top}（{orig_belief:.2f}），剥夺低可靠标签强支持锁死。"
            ),
        )

    if (
        len(discounted_sources) == 1
        and orig_min_alpha < confirm_threshold
        and fused_uncertainty > orig_belief
    ):
        fallback_alt = ""
        if cf_key and cf_key != orig_key:
            fallback_alt = cf_clean
        elif axis == "imaging_pattern":
            for cand in alternative_candidates:
                if norm_fn(cand) and norm_fn(cand) != orig_key:
                    fallback_alt = cand
                    break
            if not fallback_alt:
                fallback_alt = "模式待定（需薄层原图复核）"
        if fallback_alt:
            return DiscountedFusionRecord(
                axis=axis,
                candidates=candidates,
                original_top=original_top,
                fused_top=fallback_alt,
                revised=True,
                fused_beliefs=fused_beliefs,
                fused_uncertainty=fused_uncertainty,
                discounted_sources=discounted_sources,
                outcome="revised_by_discounting",
                audit_note=(
                    f"该轴为单源独占评估且关键支点复核后可靠度偏低（α={orig_min_alpha:.2f}），"
                    f"Shafer 折扣后不确定度 Ω={fused_uncertainty:.2f} 高于原结论信念（{orig_belief:.2f}），"
                    f"解除对 {original_top} 的锁死并将竞争/待定候选 {fallback_alt} 纳入并列考量。"
                ),
            )

    if orig_min_alpha >= confirm_threshold:
        outcome: Literal[
            "revised_by_recheck",
            "revised_by_discounting",
            "retained_confirmed",
            "no_conflict",
        ] = "retained_confirmed"
        note = f"原结论支撑支点复核后可靠度达标（α={orig_min_alpha:.2f}），维持 {original_top}。"
    else:
        outcome = "no_conflict"
        note = f"折扣融合未达到改判阈值，维持原主导判断 {original_top}。"

    return DiscountedFusionRecord(
        axis=axis,
        candidates=candidates,
        original_top=original_top,
        fused_top=original_top,
        revised=False,
        fused_beliefs=fused_beliefs,
        fused_uncertainty=fused_uncertainty,
        discounted_sources=discounted_sources,
        outcome=outcome,
        audit_note=note,
    )


def _validate_candidate_query(
    query: TargetedQuery,
    *,
    state: SharedMDDState,
    active_set: set[str],
    clinical_ids: set[str],
) -> TargetedQuery:
    errors: list[str] = []
    if query.target_specialty not in active_set:
        errors.append(
            f"机制 B 核查目标专科 {query.target_specialty!r} 未参会（参会：{sorted(active_set)}）。"
        )
    if query.target_specialty == "radiology" and not state.has_hrct:
        errors.append("当前病例缺图，禁止向影像科派发机制 B 核查。")
    try:
        validate_active_specialties(
            query.source_specialties,
            active_set,
            field_label=f"机制 B 核查 {query.query_id} 的 source_specialties ",
        )
    except ModelRetry as exc:
        errors.append(exc.message)
    if query.target_specialty == "radiology":
        try:
            validate_fact_ids(
                query.context_fact_ids,
                clinical_ids,
                context_label="已引用的临床及病理事实",
            )
        except ModelRetry as exc:
            errors.append(exc.message)
        for text in (query.question, query.clinical_hypothesis or ""):
            if DEBIAS_QUERY_RE.search(text):
                errors.append("机制 B 影像核查问题须保持中立，去除他科判断、置信度或要求改判的措辞。")
                break
        if query.clinical_hypothesis and not query.context_fact_ids:
            errors.append("请为影像复核的鉴别假设提供直接相关的临床事实编号。")
        _raise_collected_retries(errors)
        return query.model_copy(update={"intent": "verify_conflict", "objective_context": ""})
    _raise_collected_retries(errors)
    return normalize_non_radiology_query(query).model_copy(update={"intent": "verify_conflict"})


def plan_mechanism_b_falsification(
    state: SharedMDDState,
    *,
    reading: HRCTReadingRecord | None,
    raw_ct_observations: Sequence[CTObservationRecord],
    model: Model | None = None,
    config: LLMConfig | LLMParams | None = None,
    max_pivots: int = 5,
    max_queries: int = 2,
    reliability_threshold: float = 0.70,
    on_progress: ProgressCallback | None = None,
) -> MechanismBPlan:
    """提取候选承重证据，运行一阶对比边界探测并确定需拦截派发的低可靠支点核查。"""
    active_set = set(state.active_specialties)
    board_fact_ids = collect_board_fact_ids(state)
    clinical_ids = {fid for fid in board_fact_ids if not fid.startswith("CT") and fid != "Q1"}

    payload: dict[str, object] = {
        "case_id": state.case_id,
        "max_pivots": max_pivots,
        "active_specialties": list(state.active_specialties),
        "has_hrct": state.has_hrct,
        "latest_opinions": {
            spec: op.model_dump(exclude={"case_id", "specialty"}, exclude_none=True)
            for spec, op in state.latest_opinions.items()
        },
        "board_clinical_fact_ids": sorted(clinical_ids),
    }
    if state.ct_quant is not None:
        payload["ct_quant_summary"] = format_quant_for_prompt(state.ct_quant)
    if reading is not None:
        payload["hrct_reading_record"] = format_reading_for_prompt(reading)

    system_prompt = _PROMPT_PATH.read_text(encoding="utf-8").strip()

    with managed_specialist_model("chair", model, config) as (
        resolved_model,
        params,
    ):
        plan_params = params.model_copy(update={"reasoning_effort": "low"})
        agent: Agent[None, MechanismBPlanDraft] = Agent(
            model=resolved_model,
            output_type=MechanismBPlanDraft,
            system_prompt=system_prompt,
            retries=plan_params.max_retries,
        )

        @agent.output_validator
        def _validate_draft(draft: MechanismBPlanDraft) -> MechanismBPlanDraft:
            errors: list[str] = []
            cleaned: list[CandidatePivotDraft] = []
            seen_eids: set[str] = set()
            seen_qids: set[str] = set()
            for idx, cand in enumerate(draft.candidates[:max_pivots], start=1):
                eid = _allocate_unique_id(
                    cand.evidence.evidence_id,
                    seen_eids,
                    prefix="E",
                    start_index=idx,
                )
                evidence = cand.evidence.model_copy(update={"evidence_id": eid})
                if evidence.source_specialty not in active_set:
                    errors.append(f"候选证据来源专科 {evidence.source_specialty!r} 未参会。")
                try:
                    validate_fact_ids(
                        evidence.supporting_fact_ids,
                        board_fact_ids,
                        context_label="共享状态板",
                    )
                except ModelRetry as exc:
                    errors.append(exc.message)
                query = cand.candidate_query
                if query is not None:
                    qid = _allocate_unique_id(
                        query.query_id,
                        seen_qids,
                        prefix="B",
                        start_index=idx,
                    )
                    try:
                        query = _validate_candidate_query(
                            query.model_copy(update={"query_id": qid}),
                            state=state,
                            active_set=active_set,
                            clinical_ids=clinical_ids,
                        )
                    except ModelRetry as exc:
                        errors.append(exc.message)
                cleaned.append(cand.model_copy(update={"evidence": evidence, "candidate_query": query}))
            for axis_draft in draft.disputed_axes:
                for label in (axis_draft.original_top, *axis_draft.alternative_candidates):
                    if _is_overlong_axis_label(label):
                        errors.append(
                            f"disputed_axes（{axis_draft.axis}）中的标签 {label!r} 过长或包含解释性括号/子句，"
                            "请仅输出简短标准诊断或影像模式名称（如 UIP型、NSIP型、抗合成酶综合征相关ILD），去掉括号解释。"
                        )
            _raise_collected_retries(errors)
            return draft.model_copy(update={"candidates": cleaned})

        run_result = run_agent_sync(
            agent,
            json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
            model_settings=plan_params.model_settings(),
            usage_limits=UsageLimits(request_limit=max(2, plan_params.max_retries + 2)),
            on_progress=on_progress,
            label="chair:mechanism_b:plan",
        )
        draft = run_result.output

        if not draft.candidates:
            return MechanismBPlan(
                baseline_state=DiagnosticAxisState(
                    rationale="未提取到可供证伪探测的候选承重证据。"
                ),
                candidate_evidence_count=0,
                disputed_axes=list(draft.disputed_axes),
                probes_used=0,
            )

        snapshot = build_anchor_free_evidence_snapshot(state)
        baseline_state = run_boundary_probe(
            snapshot,
            perturbation_kind="baseline",
            perturbation_description="无扰动基线：仅根据证据快照给出核心影像模式与慢性/主要 ILD 病因。",
            model=resolved_model,
            config=params,
            label="chair:mechanism_b:probe_baseline",
            on_progress=on_progress,
        )
        perturbations = [
            (
                "remove_observed",
                f"反事实删改：假设以下已观测证据被推翻或移除，严禁继续依赖该证据进行推断：{cand.evidence.statement}",
                f"chair:mechanism_b:probe_{cand.evidence.evidence_id}",
            )
            for cand in draft.candidates
        ]
        perturbed_states = run_boundary_probes_batch(
            snapshot,
            perturbations,
            model=model,
            config=config,
            on_progress=on_progress,
        )
        probes_used = 1 + len(perturbed_states)

        pivots: list[ContrastivePivotRecord] = []
        dispatched: list[TargetedQuery] = []
        query_to_eid: dict[str, str] = {}

        risk_candidates: list[tuple[float, CandidatePivotDraft, ContrastivePivotRecord]] = []
        for cand, p_state in zip(draft.candidates, perturbed_states):
            flipped_axes = states_differ(
                baseline_state,
                p_state,
                check_pattern=state.has_hrct,
                check_etiology=True,
                semantic_check=True,
                model=resolved_model,
                config=params,
                on_progress=on_progress,
            )
            reliability, rel_reasons = compute_evidence_reliability(
                cand.evidence,
                reading=reading,
                raw_ct_observations=raw_ct_observations,
                pending_fact_ids=state.pending_fact_ids,
            )
            rec = ContrastivePivotRecord(
                evidence=cand.evidence,
                flipped=bool(flipped_axes),
                flipped_axes=flipped_axes,
                baseline_state=baseline_state,
                perturbed_state=p_state,
                reliability_before=reliability,
                reliability_reasons=rel_reasons,
                cross_modal_tension=cand.cross_modal_tension,
                tension_summary=cand.tension_summary,
            )
            pivots.append(rec)
            if rec.flipped and (rec.reliability_before < reliability_threshold or rec.cross_modal_tension):
                risk_score = (1.0 - rec.reliability_before) + (0.35 if rec.cross_modal_tension else 0.0)
                risk_candidates.append((risk_score, cand, rec))

    risk_candidates.sort(key=lambda item: item[0], reverse=True)
    recheck_eids: set[str] = set()
    for _, cand, rec in risk_candidates:
        if len(dispatched) >= max_queries:
            break
        if cand.candidate_query is None:
            continue
        dispatched.append(cand.candidate_query)
        query_to_eid[cand.candidate_query.query_id] = rec.evidence.evidence_id
        recheck_eids.add(rec.evidence.evidence_id)

    final_pivots = [
        p.model_copy(update={"recheck_dispatched": p.evidence.evidence_id in recheck_eids})
        for p in pivots
    ]
    return MechanismBPlan(
        baseline_state=baseline_state,
        candidate_evidence_count=len(draft.candidates),
        pivots=final_pivots,
        dispatched_queries=dispatched,
        disputed_axes=list(draft.disputed_axes),
        probes_used=probes_used,
        query_to_evidence_id=query_to_eid,
    )


def _collect_direct_axis_supports(
    state: SharedMDDState,
    *,
    axis: Literal["imaging_pattern", "primary_etiology"],
    original_top: str,
    alternatives: Sequence[str],
    updated_reading: HRCTReadingRecord | None = None,
    semantic_check: bool = False,
    model: Model | None = None,
    config: LLMConfig | LLMParams | None = None,
    batch_model: Model | None = None,
    batch_config: LLMConfig | LLMParams | None = None,
    on_progress: ProgressCallback | None = None,
) -> dict[str, dict[str, SupportStrength]]:
    """采集各专科直接投票：imaging_pattern 轴仅采信拥有 CT 一手观测权的影像科（防回音室投票）。"""
    norm_fn = normalize_pattern_label if axis == "imaging_pattern" else normalize_etiology_label
    target_labels = [original_top, *alternatives]
    supports: dict[str, dict[str, SupportStrength]] = {}

    if axis == "imaging_pattern":
        eligible_items = (
            [("radiology", state.latest_opinions["radiology"])]
            if "radiology" in state.latest_opinions
            else []
        )
    else:
        eligible_items = list(state.latest_opinions.items())

    # 先完成零 LLM 的字面匹配，收集需语义判定的唯一 (diagnosis, target_label) 对
    pending_etiology_pairs: list[tuple[str, str]] = []
    literal_hits: dict[str, dict[str, SupportStrength]] = {}
    deferred_matches: list[tuple[str, str, str, SupportStrength]] = []

    for spec, opinion in eligible_items:
        spec_map: dict[str, SupportStrength] = {}
        for diff in opinion.differential_diagnoses:
            diag = diff.diagnosis
            norm_diag = norm_fn(diag)
            if not norm_diag:
                continue
            for label in target_labels:
                norm_label = norm_fn(label)
                if not norm_label:
                    continue
                if norm_diag == norm_label:
                    prev = spec_map.get(label)
                    if prev is None or _SUPPORT_MASS[diff.support_strength] > _SUPPORT_MASS[prev]:
                        spec_map[label] = diff.support_strength
                elif semantic_check:
                    if axis == "primary_etiology":
                        pending_etiology_pairs.append((diag, label))
                        deferred_matches.append((spec, diag, label, diff.support_strength))
                    elif does_diagnosis_match_imaging_pattern(
                        diag,
                        label,
                        model=model,
                        config=config,
                        on_progress=on_progress,
                    ):
                        prev = spec_map.get(label)
                        if prev is None or _SUPPORT_MASS[diff.support_strength] > _SUPPORT_MASS[prev]:
                            spec_map[label] = diff.support_strength
        if spec_map:
            literal_hits[spec] = spec_map

    supports.update(literal_hits)
    if axis == "primary_etiology" and deferred_matches:
        verdicts = are_etiologies_equivalent_batch(
            pending_etiology_pairs,
            model=batch_model,
            config=batch_config,
            on_progress=on_progress,
        )
        for spec, diag, label, strength in deferred_matches:
            if verdicts.get((diag, label), False):
                spec_map = supports.setdefault(spec, {})
                prev = spec_map.get(label)
                if prev is None or _SUPPORT_MASS[strength] > _SUPPORT_MASS[prev]:
                    spec_map[label] = strength

    if (
        axis == "imaging_pattern"
        and "radiology" not in supports
        and updated_reading is not None
        and "radiology" in state.latest_opinions
    ):
        reading_pat = updated_reading.pattern_synthesis.primary_pattern
        norm_reading_pat = normalize_pattern_label(reading_pat)
        matched_label: str | None = None
        if norm_reading_pat:
            for label in target_labels:
                norm_label = normalize_pattern_label(label)
                if not norm_label:
                    continue
                if norm_reading_pat == norm_label or (
                    semantic_check
                    and does_diagnosis_match_imaging_pattern(
                        reading_pat,
                        label,
                        model=model,
                        config=config,
                        on_progress=on_progress,
                    )
                ):
                    matched_label = label
                    break
        if matched_label is not None:
            rad_op = state.latest_opinions["radiology"]
            strength: SupportStrength = (
                rad_op.differential_diagnoses[0].support_strength
                if rad_op.differential_diagnoses
                else "moderate"
            )
            supports["radiology"] = {matched_label: strength}
    return supports


def _effective_reliability(pivot: ContrastivePivotRecord) -> float:
    return pivot.reliability_after if pivot.reliability_after is not None else pivot.reliability_before


def _find_counterfactual_alternative(
    pivots: Sequence[ContrastivePivotRecord],
    *,
    axis: Literal["imaging_pattern", "primary_etiology"],
    original_top: str,
    confirm_threshold: float,
) -> str | None:
    norm_fn = normalize_pattern_label if axis == "imaging_pattern" else normalize_etiology_label
    norm_orig = norm_fn(original_top)
    candidates = [
        p
        for p in pivots
        if axis in p.flipped_axes and _effective_reliability(p) < confirm_threshold
    ]
    candidates.sort(key=_effective_reliability)
    for pivot in candidates:
        alt = (
            pivot.perturbed_state.imaging_pattern
            if axis == "imaging_pattern"
            else pivot.perturbed_state.primary_etiology
        )
        alt_clean = (alt or "").strip()
        if alt_clean and norm_fn(alt_clean) != norm_orig:
            return alt_clean
    return None


def finalize_mechanism_b_falsification(
    plan: MechanismBPlan,
    *,
    updated_state: SharedMDDState,
    updated_reading: HRCTReadingRecord | None,
    raw_ct_observations: Sequence[CTObservationRecord],
    responses: Sequence[QueryResponse],
    model: Model | None = None,
    config: LLMConfig | LLMParams | None = None,
    semantic_check: bool = True,
    on_progress: ProgressCallback | None = None,
    confirm_threshold: float = 0.75,
) -> FalsificationResult:
    """复核完成后重算支点可靠度，并在双轴与全专科上对称执行 Shafer 折扣融合。"""
    resp_by_qid = {r.query_id: r for r in responses}
    eid_to_responses: dict[str, list[QueryResponse]] = {}
    for qid, eid in plan.query_to_evidence_id.items():
        if qid in resp_by_qid:
            eid_to_responses.setdefault(eid, []).append(resp_by_qid[qid])

    updated_pivots: list[ContrastivePivotRecord] = []
    downgraded_pivots: list[str] = []

    for pivot in plan.pivots:
        if pivot.recheck_dispatched:
            rel_after, reasons_after = compute_evidence_reliability(
                pivot.evidence,
                reading=updated_reading,
                raw_ct_observations=raw_ct_observations,
                pending_fact_ids=updated_state.pending_fact_ids,
                recheck_responses=eid_to_responses.get(pivot.evidence.evidence_id, ()),
            )
            updated_pivots.append(
                pivot.model_copy(
                    update={
                        "reliability_after": rel_after,
                        "reliability_reasons": [*pivot.reliability_reasons, *reasons_after],
                    }
                )
            )
            if rel_after < 0.70:
                downgraded_pivots.append(pivot.evidence.statement)
        else:
            updated_pivots.append(pivot)

    specialty_alphas: dict[str, float] = {}
    for spec in updated_state.active_specialties:
        rechecked = [
            p.reliability_after
            for p in updated_pivots
            if p.recheck_dispatched and p.reliability_after is not None and p.evidence.source_specialty == spec
        ]
        prior = [
            p.reliability_before
            for p in updated_pivots
            if p.evidence.source_specialty == spec
        ]
        if rechecked:
            specialty_alphas[spec] = min(rechecked)
        elif prior:
            specialty_alphas[spec] = min(prior)
        else:
            specialty_alphas[spec] = 0.90

    fusion_records: list[DiscountedFusionRecord] = []
    revised_directives: list[str] = []

    def _run_fusion_axes(
        active_model: Model | None,
        active_config: LLMConfig | LLMParams | None,
    ) -> None:
        for axis_draft in plan.disputed_axes:
            axis = axis_draft.axis
            norm_fn = normalize_pattern_label if axis == "imaging_pattern" else normalize_etiology_label
            norm_orig = norm_fn(axis_draft.original_top)

            supports = _collect_direct_axis_supports(
                updated_state,
                axis=axis,
                original_top=axis_draft.original_top,
                alternatives=axis_draft.alternative_candidates,
                updated_reading=updated_reading,
                semantic_check=semantic_check,
                model=active_model,
                config=active_config,
                batch_model=model,
                batch_config=config,
                on_progress=on_progress,
            )
            counterfactual_alt = _find_counterfactual_alternative(
                updated_pivots,
                axis=axis,
                original_top=axis_draft.original_top,
                confirm_threshold=confirm_threshold,
            )

            recheck_overturned = False
            if axis == "imaging_pattern":
                if updated_reading is not None:
                    reading_pat = normalize_pattern_label(updated_reading.pattern_synthesis.primary_pattern)
                    if reading_pat and reading_pat != norm_orig:
                        recheck_overturned = True
                else:
                    rad_op = updated_state.latest_opinions.get("radiology")
                    if rad_op and rad_op.differential_diagnoses:
                        top_rad_pat = normalize_pattern_label(rad_op.differential_diagnoses[0].diagnosis)
                        if top_rad_pat and top_rad_pat != norm_orig:
                            recheck_overturned = True
            else:
                rechecked_specs = {
                    p.evidence.source_specialty
                    for p in updated_pivots
                    if p.recheck_dispatched
                    and axis in p.flipped_axes
                    and p.evidence.source_specialty != "radiology"
                }
                for spec in rechecked_specs:
                    spec_op = updated_state.latest_opinions.get(spec)
                    if not spec_op or not spec_op.differential_diagnoses:
                        continue
                    top_diag = spec_op.differential_diagnoses[0].diagnosis
                    if normalize_etiology_label(top_diag) and normalize_etiology_label(top_diag) != norm_orig:
                        if not semantic_check or not are_etiologies_equivalent(
                            top_diag,
                            axis_draft.original_top,
                            model=active_model,
                            config=active_config,
                            on_progress=on_progress,
                        ):
                            recheck_overturned = True
                            break

            rad_conflict_and_limited = any(
                p.evidence.source_specialty == "radiology"
                and p.recheck_dispatched
                and _has_cross_observation_conflict(p.evidence.sign_key, raw_ct_observations)
                and any(
                    r.status == "limited_by_exam"
                    for r in eid_to_responses.get(p.evidence.evidence_id, ())
                )
                for p in updated_pivots
            )
            if axis == "imaging_pattern" and rad_conflict_and_limited and not recheck_overturned:
                # 影像前后观测矛盾且复核受检查条件限制时，强制解除单一模式锁死
                recheck_overturned = True
                if not counterfactual_alt:
                    counterfactual_alt = next(
                        (c for c in axis_draft.alternative_candidates if norm_fn(c) and norm_fn(c) != norm_orig),
                        "模式待定（需薄层原图复核）",
                    )

            record = evaluate_discounted_fusion(
                axis,
                original_top=axis_draft.original_top,
                alternative_candidates=axis_draft.alternative_candidates,
                specialty_supports=supports,
                specialty_alphas=specialty_alphas,
                counterfactual_alternative=counterfactual_alt,
                recheck_overturned=recheck_overturned,
                confirm_threshold=confirm_threshold,
            )
            fusion_records.append(record)
            if record.revised:
                if axis == "imaging_pattern":
                    revised_directives.append(
                        f"经机制 B 复核与可靠度折扣融合，影像模式不得再以强支持锁死为「{record.original_top}」，"
                        f"应修正或并列考量「{record.fused_top}」，并注明原支撑征象缺乏充分形态细节确认、建议薄层原图人工复核。"
                    )
                else:
                    revised_directives.append(
                        f"经机制 B 复核与可靠度折扣融合，主要病因不得再以强支持锁死为「{record.original_top}」，"
                        f"应修正或并列考量「{record.fused_top}」，并注明原支撑证据可靠度不足。"
                    )

    if semantic_check and plan.disputed_axes:
        with managed_specialist_model("chair", model, config) as (
            resolved_model,
            resolved_params,
        ):
            _run_fusion_axes(resolved_model, resolved_params)
    else:
        _run_fusion_axes(model, config)

    return FalsificationResult(
        triggered=bool(plan.dispatched_queries),
        baseline_state=plan.baseline_state,
        candidate_evidence_count=plan.candidate_evidence_count,
        pivots=updated_pivots,
        dispatched_queries=list(plan.dispatched_queries),
        responses=list(responses),
        fusion_records=fusion_records,
        downgraded_pivots=downgraded_pivots,
        revised_directives=revised_directives,
        probes_used=plan.probes_used,
    )
