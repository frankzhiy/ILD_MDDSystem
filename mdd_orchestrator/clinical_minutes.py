"""临床纪要投影。只展示团队终判的影像模式，原始署名、依据和条件留在科研记录。"""

from itertools import groupby
import re

from agents.specialist_runtime import collect_opinion_fact_ids
from schemas.comparison import pattern_mentions
from schemas.mdd_decision import MDDDecision
from schemas.mdd_state import workup_name
from schemas.radiology_reading import CT_OBSERVATION_ID
from schemas.specialist_opinion import SpecialistOpinion, Specialty


# 独立编号和纯引用列表。保留 HRCT、FEV1 等缩写，以及 CT 后直接相连的测量和时间。
_CODE = rf"(?:{CT_OBSERVATION_ID.pattern}|Q1|[SHVPELRB][1-9]\d*|v[1-9]\d*\.[1-9]\d*)"
_IDS = re.compile(_CODE)
_LIST = rf"{_CODE}(?:[ \t]*[、,，/和与及至–-][ \t]*{_CODE})*"
_REFERENCE = re.compile(
    rf"[（(【\[]\s*(?:见|依据|来源[：:]?)?\s*(?P<note>{_LIST})\s*[）)】\]]"
    rf"|(?<![A-Za-z0-9_])(?P<inline>{_LIST})(?![A-Za-z0-9_]|\.\d)"
)
_MEASUREMENT = re.compile(
    r"\s*(?:[-–~～至/]\s*\d|年|个月|月|日|天|周|小时|分钟|秒|次|层|排|期|相|毫米|厘米|mm|cm|%|％)"
)
_CUE = re.compile(r"(?:依据|记录|原文|资料|证据|编号|参见|据|结合|对照|来自|参照|源于)[：:]?\s*$")
_PREDICATE = re.compile(r"\s*(?:定量|测量)?(?:提示|支持|证实|记载|记录|显示|描述|记为|所见|所示|记有|未记|中记载|示)")


def readable_sources(text: str, cited: set[str]) -> str:
    """保留所见原文。只在引文位置处理短编号，避免误改肺段、心音、维生素等名称。"""
    def replace(match: re.Match) -> str:
        note = match["note"]
        ids = _IDS.findall(note or match["inline"])
        left, right = text[:match.start()], text[match.end():]
        if _MEASUREMENT.match(right):
            return match[0]
        cue = _CUE.search(left)
        predicate = _PREDICATE.match(right)
        has_ct = any(CT_OBSERVATION_ID.fullmatch(value) for value in ids)
        if not (note or cue or predicate or has_ct):
            return match[0]
        # P2、S1 等同时可能是心音、肺段等术语。仅明确的引用位置才转写。
        if re.match(r"\s*(?:段|肺段|亢进|减弱|增强|椎体|椎间|导联|受体|拮抗剂)", right):
            return match[0]
        if re.search(r"(?:维生素|心音|椎体|肺段|导联|版本|软件)\s*$", left):
            return match[0]
        labels = []
        for value in ids:
            if CT_OBSERVATION_ID.fullmatch(value):
                label = "影像观察"
            elif value == "Q1":
                label = "影像测量"
            elif value.startswith("v"):
                if not re.search(r"(?:复核|核查|行动|回执|活动)(?:编号)?\s*$", left):
                    return match[0]
                label = "结果"
            elif value in cited:
                label = "病历记录"
            else:
                return match[0]
            labels.append(label)
        if note and left.rstrip() and not cue and not predicate and left.rstrip()[-1] not in "。；，、：":
            return ""
        unique = list(dict.fromkeys(labels))
        if len(unique) == 1 and len(set(ids)) > 1:
            return "多项" + unique[0]
        return "、".join(unique)

    return _REFERENCE.sub(replace, text)


def clinical_opinions(
    decision: MDDDecision, opinions: dict[Specialty, SpecialistOpinion],
) -> dict[Specialty, SpecialistOpinion]:
    """纪要中的形态结论只取团队定稿。影像科列末次署名的客观所见，完整原文保留在科研记录。"""
    opinion = opinions.get("radiology")
    if opinion is None:
        return opinions
    selected = opinion.pattern_map.get(decision.pattern_choice)
    cited = set(decision.pattern_fact_ids or selected.supporting_fact_ids) if selected else set()
    # 按与最终选择的关联优先显示。只取整条原文，避免截去否定词、条件或适用范围。
    ordered = sorted(opinion.objective_findings, key=lambda item: cited.isdisjoint(item.supporting_fact_ids))
    phrases = (item.statement.rstrip("。") for item in ordered)
    facts = list(dict.fromkeys(text for text in phrases if text and not pattern_mentions(text)))
    if facts:
        summary = "。".join(facts[:2]) + "。"
    elif not opinion.pattern_candidates and not pattern_mentions(opinion.clinical_summary):
        summary = opinion.clinical_summary
    else:
        summary = "影像所见及技术局限详见阅片记录。"
    has_image = opinion.pattern_candidates or any(
        CT_OBSERVATION_ID.fullmatch(fid) for item in ordered for fid in item.supporting_fact_ids
    )
    if has_image and not decision.pattern_choice:
        summary = "影像模式未定。" + summary
    return {**opinions, "radiology": opinion.model_copy(update={"clinical_summary": summary})}


def clinical_projection(decision: MDDDecision, cited: set[str]) -> MDDDecision:
    """相邻同类安排的时机和安全条件完全相同才合写。在途项目和逐药用法始终保留原文。"""
    pending = {workup_name(g.item, is_pending=True) for g in decision.pending_gaps}
    workups = []
    for _, group in groupby(decision.recommended_workups, key=lambda w: (
        w.urgent, w.priority, w.category, w.feasibility_note,
    )):
        items = list(group)
        if len(items) == 1 or any(item.item in pending for item in items):
            workups.extend(items)
        else:
            names = "、".join(item.item for item in items)
            workups.append(items[0].model_copy(update={"item": names}))
    workups = [w.model_copy(update={"feasibility_note": readable_sources(w.feasibility_note, cited)}) for w in workups]
    tx = decision.treatment_guidance
    if tx:
        # 只处理依据说明。保留通用名、剂量、用法、频次、疗程、调整条件和全部安全缺项。
        meds = [m.model_copy(update={
            "rationale": readable_sources(m.rationale, cited),
            "safety_assessment": readable_sources(m.safety_assessment, cited) if m.safety_assessment else None,
        }) for m in tx.medications]
        tx = tx.model_copy(update={
            "medications": meds, "core_strategy": readable_sources(tx.core_strategy, cited),
            "pre_treatment_safety": readable_sources(tx.pre_treatment_safety, cited),
        })
    return decision.model_copy(update={"recommended_workups": workups, "treatment_guidance": tx})


def clinical_sources(decision: MDDDecision, opinions: dict[Specialty, SpecialistOpinion]) -> set[str]:
    ids = {fid for op in opinions.values() for fid in collect_opinion_fact_ids(op)}
    ids.update(fid for diagnosis in decision.conclusions for fid in diagnosis.supporting_fact_ids)
    if decision.treatment_guidance:
        ids.update(fid for med in decision.treatment_guidance.medications for fid in med.supporting_fact_ids)
    return ids
