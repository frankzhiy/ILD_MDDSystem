"""影像科完整 HRCT 结构化阅片记录的独立后置回填、代码直填、记忆格式化与表单渲染。"""

from __future__ import annotations

from collections.abc import Sequence

from pydantic_ai import Agent, ModelRetry, UsageLimits
from pydantic_ai.models import Model

from configs.llm_config import LLMParams
from llm.client import ProgressCallback, run_agent_sync
from schemas.case_views import RadiologyView, anonymous_case_id
from schemas.radiology_reading import (
    FindingStatus,
    HRCTPattern,
    HRCTReadingAssessment,
    HRCTReadingRecord,
    HRCTScanInfo,
    ScanPhaseAnnotation,
    SubfieldYesNo,
    SubpleuralSparingStatus,
    collect_reading_fact_ids,
)
from schemas.mdd_state import QueryResponse, TargetedQuery
from schemas.specialist_opinion import SpecialistOpinion
from tools.ct_input import DicomSeriesInfo
from tools.ct_metadata import format_scan_metadata_for_agent
from tools.ct_quant.schema import (
    CTQuantRecord,
    format_quant_for_prompt,
    vessel_discrepancy_warning,
)
from tools.ct_reader.cache import CTObservationRecord
from tools.ct_reader.dicom import CTSeriesInfo

# 原表第 5 页前 9 项冒号后的经典形态提示（仅用于面向人类医生的表单渲染，禁止写入 LLM 提示词）
PATTERN_PROTOTYPE_HINTS: dict[HRCTPattern, str] = {
    "UIP型": "胸膜下、基底段为主的蜂窝+网状影+牵拉性支扩",
    "可能UIP型": "胸膜下、基底段为主的网状影+牵拉性支扩",
    "NSIP型": "弥漫 GGO+细网状影，胸膜下豁免常见",
    "BIP型": "马赛克灌注+三密度征+支气管血管周围 GGO/网状影",
    "OP型": "实变+反晕征，游走性或多灶性，支气管血管周围及或胸膜下分布",
    "DAD型": "弥漫 GGO+实变，伴早期纤维化（牵拉性支扩）",
    "PPFE型": "上叶胸膜下致密实变+胸膜增厚+肺容积缩小",
    "LIP型": "弥漫薄壁囊肿+GGO+淋巴管周分布",
    "RB-ILD/AMP型": "小叶中心性 GGO 结节（RB-ILD）或弥漫 GGO 伴囊肿（AMP）",
}

_ALL_PATTERNS: tuple[HRCTPattern, ...] = (
    "UIP型",
    "可能UIP型",
    "NSIP型",
    "BIP型",
    "OP型",
    "DAD型",
    "PPFE型",
    "LIP型",
    "RB-ILD/AMP型",
    "结节病模式",
    "LAM模式",
    "LCH模式",
    "混合型",
    "无法归类",
)

_STATUS_LABELS: dict[FindingStatus, str] = {
    "present": "有",
    "absent": "明确无",
    "not_reported": "未见报告",
    "unassessable": "受限无法评估",
}

_SUBFIELD_YN_LABELS: dict[SubfieldYesNo, str] = {
    "yes": "是",
    "no": "否",
    "not_specified": "未细化",
}

_PHASE_LABELS: dict[ScanPhaseAnnotation, str] = {
    "annotated_present": "已提供",
    "not_annotated": "未提供",
}

_QUALITY_OPTIONS: tuple[tuple[str, str], ...] = (
    ("excellent", "优"),
    ("good", "良"),
    ("poor", "差（存在运动伪影/剂量不足）"),
    ("not_specified", "未明确"),
    ("unassessable", "受限无法评估"),
)

_CRANIOCAUDAL_OPTIONS: tuple[tuple[str, str], ...] = (
    ("upper_predominant", "上叶为主（尖段、后段、前段）"),
    ("mid_predominant", "中肺野为主（舌段/中叶、下叶背段）"),
    ("lower_predominant", "下叶为主（基底段）"),
    ("craniocaudal_gradient", "梯度优势（从上到下梯度分布）"),
    ("diffuse_no_predominance", "弥漫分布，无明确优势"),
    ("other", "其他"),
    ("not_specified", "未明确"),
    ("unassessable", "受限无法评估"),
)

_SYMMETRY_OPTIONS: tuple[tuple[str, str], ...] = (
    ("symmetric", "基本对称"),
    ("asymmetric_left", "不对称 · 左肺为主"),
    ("asymmetric_right", "不对称 · 右肺为主"),
    ("asymmetric_unspecified", "不对称 · 侧别未明示"),
    ("not_specified", "未明确"),
    ("unassessable", "受限无法评估"),
)

_AXIAL_OPTIONS: tuple[tuple[str, str], ...] = (
    ("subpleural_predominant", "胸膜下为主（累及外周 1-2 cm 肺实质）"),
    ("peribronchovascular_predominant", "支气管血管周围为主（中心性明显）"),
    ("diffuse_random", "弥漫随机分布（无明确轴向优势）"),
    ("mixed", "混合分布（如胸膜下+支气管血管周围）"),
    ("other", "其他"),
    ("not_specified", "未明确"),
    ("unassessable", "受限无法评估"),
)

_SUBPLEURAL_SPARING_OPTIONS: tuple[tuple[SubpleuralSparingStatus, str], ...] = (
    ("yes", "是：胸膜下区相对正常，与内部病变形成分界"),
    ("no", "否：胸膜下区受累"),
    ("not_specified", "未明确"),
    ("unassessable", "受限无法评估"),
)

_RETIC_TYPE = {"fine": "细网状", "coarse": "粗网状", "mixed": "混合", "not_specified": "未细化"}
_RETIC_DIST = {"subpleural": "胸膜下", "peribronchovascular": "支气管血管周", "diffuse": "弥漫"}
_TB_SEV = {
    "mild": "轻度（管壁轻微不规则）",
    "moderate": "中度（明确扩张）",
    "severe": "重度（囊状扩张）",
    "not_specified": "未细化",
}
_TB_DIST = {
    "peripheral": "外周为主",
    "focal": "局灶性",
    "diffuse": "弥漫",
    "with_bronchial_distortion": "伴支气管扭曲",
}
_HC_MORPH = {
    "clustered_2_3_layers": "簇状囊腔（2-3层）",
    "multilayer_ge_3_layers": "多层囊腔（≥3层）",
    "not_specified": "未细化",
}
_HC_WALL = {"thick_ge_1mm": "清晰厚壁（≥1 mm）", "thin": "薄壁", "not_specified": "未细化"}
_HC_DIST = {
    "subpleural": "胸膜下",
    "peribronchovascular": "支气管血管周分布",
    "basal": "基底段",
    "upper": "上肺",
    "mid": "中肺",
    "diffuse": "弥漫",
}
_HC_SIZE = {"uniform_3_10mm": "一致（3-10 mm）", "variable": "大小不一", "not_specified": "未细化"}
_AD_MANIF = {
    "fissure_displacement": "叶间裂移位",
    "fissure_traction": "肺裂牵拉",
    "hilar_displacement": "肺门移位",
    "bronchovascular_crowding": "支气管束聚集",
}
_AD_SEV = {
    "mild": "轻度（叶间裂轻度凹陷）",
    "moderate": "中度（肺叶变形）",
    "severe": "重度（肺叶毁损）",
    "not_specified": "未细化",
}
_LOBE_LAT = {"left": "左肺", "right": "右肺", "bilateral": "双肺", "not_specified": "未细化"}
_GGO_DENS = {"faint": "淡薄", "dense": "致密", "not_specified": "未细化"}
_GGO_MARGIN = {"well_defined": "清晰", "ill_defined": "模糊", "not_specified": "未细化"}
_GGO_DIST = {"diffuse": "弥漫", "geographic": "地图样", "centrilobular": "小叶中心性"}
_CONS_MORPH = {
    "patchy": "斑片状",
    "nodular": "结节状",
    "mass_like": "团块状",
    "reversed_halo": "反晕征（周围实变、中心 GGO）",
}
_CONS_DIST = {"subpleural": "胸膜下", "peribronchovascular": "支气管血管周围", "random": "随机"}
_NOD_DIST = {
    "centrilobular": "小叶中心性（气道）",
    "perilymphatic_subpleural": "胸膜下及间质分布（淋巴道）",
    "random": "随机",
}
_NOD_MORPH = {"ground_glass": "磨玻璃结节", "solid": "实性结节", "tree_in_bud": "树芽征"}
_MOSAIC_TYPE = {
    "vascular": "血管性（血管变细）",
    "air_trapping": "空气潴留性（呼气相明显）",
    "not_specified": "未细化",
}
_MOSAIC_DIST = {"diffuse": "弥漫", "patchy": "片状", "lobular": "小叶性"}
_AIRTRAP_SEV = {
    "mild_lt_25pct": "轻度（<25%肺野）",
    "moderate_25_50pct": "中度（25-50%）",
    "severe_gt_50pct": "重度（>50%）",
    "not_specified": "未细化",
}
_CYST_SHAPE = {"round": "圆形", "irregular": "不规则形", "not_specified": "未细化"}
_CYST_WALL = {"thin_le_2mm": "薄壁（≤2 mm）", "thick": "厚壁", "not_specified": "未细化"}
_CYST_DIST = {
    "diffuse": "弥漫",
    "random": "随机",
    "subpleural_peribronchovascular": "胸膜下/支气管血管周围",
    "upper_predominant": "上叶为主",
}
_CYST_SIZE = {"uniform_2_10mm": "均匀（2-10 mm）", "variable": "大小不一", "not_specified": "未细化"}
_EMPH_TYPE = {"centrilobular": "小叶中心型", "paraseptal": "间隔旁型", "panlobular": "全小叶型"}
_EMPH_DIST = {"upper_predominant": "上叶为主", "diffuse": "弥漫"}
_LYMPH_LOC = {"unilateral_hilar": "单侧肺门", "bilateral_hilar": "双侧肺门", "mediastinal": "纵隔"}
_EFF_AMT = {"small": "少量", "moderate": "中量", "large": "大量", "not_specified": "未细化"}
_PLEURA_EXT = {"focal": "局灶", "diffuse": "弥漫", "not_specified": "未细化"}
_ESOPH_STATUS = {
    "normal": "明确无异常",
    "not_reported": "未见报告",
    "dilated": "扩张",
    "unassessable": "受限无法评估",
}

_BACKFILL_SYSTEM_PROMPT = """请根据提供的 CT 视觉观察记录、三维定量测量（若有）、本轮定向核查问答（若有）以及影像科已经确立的评估结论，客观回填结构化 HRCT 阅片表单供临床医生核对。

回填原则（四态口径、复核一致性与受限原因规范）：
1. 主要征象四态必须严格区分：
   - **有（present）**：观察记录或影像结论明确报告阳性；
   - **明确无（absent）**：仅当观察记录明确声明未见该征象，且不存在层厚、伪影、坠积效应或扫描条件限制时才可填 `absent`；
   - **未见报告（not_reported）**：本次薄层胸部 CT 本身可看清、且观察已覆盖相关解剖区或问句，但报告中未报及阳性也未逐条明说阴性（如吸气相上的磨玻璃影、实变、马赛克灌注、三密度征、囊肿、胸膜钙化等）；
   - **受限无法评估（unassessable）**：确实存在扫描条件、检查序列或信息边界限制而无法可靠区分或排除（如无呼气相无法评估空气潴留、序列未标注时相无法评定吸气质量、仅报支扩但无法确认是否属牵拉性质、或因厚层/坠积性密度增高/含气减少/伪影等无法可靠区分实变等征象）。禁止把常规薄层吸气 CT 本可观察但未报阳性的征象误填为“受限无法评估”。
2. 凡观察记录、影像意见或本轮复核答复（特别是状态为 `limited_by_exam` 的答复）明确指出因厚层（如 5 mm）、坠积性密度增高、含气减少、无呼气相或非增强等限制无法可靠区分或排除某征象时，必须将该征象填为 `unassessable` 并写清 `unassessable_reason`，**严禁**沿用初评的 `absent` 或 `not_reported`。
3. 存在既往结构化阅片记录与本轮复核问答时，凡复核答复修正或对既有征象提出受限不确定性的项目，必须以最新复核答复为准覆盖更新；未涉及的项目沿用既有依据。
4. 肺动脉增宽与 PA/Ao 比值增高由影像科结合三维定量 2D/3D 测量值、患者性别、扫描层厚及视觉观察综合判定；当 2D/3D 测量差异明显或测量条件受限时，不得草率标为 `absent`。
5. 仅当某项主要征象、分布项或吸气质量标为“受限无法评估（unassessable）”时，必须用一句简短客观的临床中文填写 `unassessable_reason`（吸气质量则填在 `inspiratory_quality_note`），其余状态一律留空。
6. 当某项主要征象并非“有”时，其下所有细分属性必须留空；若主要征象为“有”但某细分单选属性未描述（如蜂窝层数、囊壁厚度、网状影粗细），对应细分属性填 `not_specified`（未细化）；病变分布或吸气质量若仅未在观察中明确描述（而非客观条件限制），选 `not_specified`（未明确）。
7. 综合模式识别及主要/次要考虑模式必须与影像科已确立的评估结论保持一致，不得另行改判模式。
8. 所有说明与理由文字使用自然流畅的临床中文，不要把 `Q1`、`CT1`–`CT5` 等内部编号写入文字中（溯源仅用实际返回的编号）。"""

_LIMITED_FINDING_CHECKS: tuple[tuple[str, tuple[str, ...], str], ...] = (
    ("实变", ("infiltrative_active", "consolidation"), "实变"),
    ("磨玻璃", ("infiltrative_active", "ggo"), "磨玻璃影（GGO）"),
    ("ggo", ("infiltrative_active", "ggo"), "磨玻璃影（GGO）"),
    ("蜂窝", ("fibrosis", "honeycombing"), "蜂窝样改变"),
    ("牵拉性支扩", ("fibrosis", "traction_bronchiectasis"), "牵拉性支气管/细支气管扩张"),
    ("牵拉性支气管", ("fibrosis", "traction_bronchiectasis"), "牵拉性支气管/细支气管扩张"),
    ("空气潴留", ("small_airway", "air_trapping"), "空气潴留"),
    ("马赛克", ("small_airway", "mosaic_attenuation"), "马赛克衰减/灌注"),
)


def _find_limited_absent_conflicts(
    output: HRCTReadingAssessment,
    recheck_queries: Sequence[TargetedQuery],
    recheck_responses: Sequence[QueryResponse],
) -> list[str]:
    query_by_id = {q.query_id: q for q in recheck_queries}
    conflicts: list[str] = []
    seen_labels: set[str] = set()
    for resp in recheck_responses:
        if resp.status != "limited_by_exam":
            continue
        query = query_by_id.get(resp.query_id)
        combined = f"{query.question if query is not None else ''} {resp.answer}".casefold()
        for keyword, (section_attr, field_attr), label in _LIMITED_FINDING_CHECKS:
            if label in seen_labels or keyword not in combined:
                continue
            status = getattr(getattr(output, section_attr), field_attr).status
            if status == "absent":
                conflicts.append(label)
                seen_labels.add(label)
    return conflicts


def _format_recheck_qa_for_backfill(
    queries: Sequence[TargetedQuery],
    responses: Sequence[QueryResponse],
) -> str:
    query_by_id = {q.query_id: q for q in queries}
    lines: list[str] = []
    for resp in responses:
        query = query_by_id.get(resp.query_id)
        q_text = query.question if query is not None else "（未附原问题）"
        refs = ", ".join(resp.supporting_fact_ids) if resp.supporting_fact_ids else "无"
        lines.append(
            f"- [{resp.query_id}] 状态: {resp.status}\n"
            f"  问题: {q_text}\n"
            f"  答复: {resp.answer}\n"
            f"  依据编号: {refs}"
        )
    return "\n".join(lines)


def _box(checked: bool, label: str) -> str:
    return f"[{'x' if checked else ' '}] {label}"


def _boxes_single(options: Sequence[tuple[str, str]], selected: str | None) -> str:
    return "  ".join(_box(selected == key, label) for key, label in options)


def _boxes_multi(options: Sequence[tuple[str, str]], selected: Sequence[str]) -> str:
    chosen = set(selected)
    return "  ".join(_box(key in chosen, label) for key, label in options)


def _selected_or_not_specified(value: str | None) -> str:
    return value if value is not None else "not_specified"


def _status_boxes(status: FindingStatus) -> str:
    return _boxes_single(
        [
            ("absent", "明确无"),
            ("not_reported", "未见报告"),
            ("present", "有"),
            ("unassessable", "受限无法评估"),
        ],
        status,
    )


def _format_reason(reason: str | None) -> str:
    return f"（受限原因：{reason.strip()}）" if reason and reason.strip() else ""


def _map_single(mapping: dict[str, str], value: str | None) -> str:
    if value is None:
        return "未细化"
    return mapping.get(value, value)


def _map_multi(mapping: dict[str, str], values: Sequence[str]) -> str:
    if not values:
        return "未细化"
    return "、".join(mapping.get(v, v) for v in values)


def _append_unique(items: Sequence[str], extra: str) -> list[str]:
    result = list(items)
    if extra and extra not in result:
        result.append(extra)
    return result


def _parse_thickness(thickness: str | None) -> float | None:
    if not thickness:
        return None
    try:
        return float(thickness)
    except ValueError:
        return None


def build_scan_info(
    case_id: str,
    view: RadiologyView,
    series: CTSeriesInfo | None,
) -> HRCTScanInfo:
    """从基础人口学锚点与 CT 序列元信息确定性构建患者及扫描技术块。"""
    anchors = view.base_anchors
    if series is None:
        return HRCTScanInfo(
            case_id=case_id,
            sex=anchors.sex,
            age=anchors.age,
        )

    if isinstance(series, DicomSeriesInfo):
        p = series.parameters
        device = f"{p.manufacturer} {p.model}".strip() or None
        kernel = f"{p.kernel}（{p.kernel_type}）" if p.kernel else p.kernel_type
        available = [p, *series.alternatives]
        expiratory: ScanPhaseAnnotation = (
            "annotated_present"
            if any("呼气" in item.acquisition for item in available)
            else "not_annotated"
        )
        prone: ScanPhaseAnnotation = (
            "annotated_present"
            if any("俯卧" in item.acquisition for item in available)
            else "not_annotated"
        )
        return HRCTScanInfo(
            case_id=case_id,
            sex=anchors.sex,
            age=anchors.age,
            exam_date=series.study_date or None,
            device=device,
            detector_rows=p.detector_rows,
            position_and_technique=f"{p.plane}，{p.acquisition}，{p.frames} 帧",
            slice_thickness_mm=p.thickness_mm,
            slice_spacing_mm=p.spacing_mm,
            reconstruction_kernel=kernel,
            expiratory_phase=expiratory,
            prone_scan=prone,
        )

    return HRCTScanInfo(
        case_id=case_id,
        sex=anchors.sex,
        age=anchors.age,
        exam_date=series.study_date or None,
        device=None,
        detector_rows=None,
        position_and_technique=f"{series.label}，{series.frames} 帧",
        slice_thickness_mm=_parse_thickness(series.thickness),
        slice_spacing_mm=None,
        reconstruction_kernel=series.kernel or None,
        expiratory_phase="not_annotated",
        prone_scan="not_annotated",
    )


def finalize_reading_record(
    assessment: HRCTReadingAssessment,
    *,
    case_id: str,
    view: RadiologyView,
    series: CTSeriesInfo | None,
    quant_record: CTQuantRecord | None,
) -> HRCTReadingRecord:
    """将代码确定的扫描技术信息与 Q1 肺动脉客观实测备注合并到结构化阅片记录中（不覆写判定状态）。"""
    scan_info = build_scan_info(case_id, view, series)
    other = assessment.other_findings
    if quant_record is not None:
        v = quant_record.vessels
        discrepancy_note = vessel_discrepancy_warning(v)
        mpa_note = (
            f"三维定量实测主肺动脉 3D 内切径 {v.mpa_diameter_3d_mm:.1f} mm"
            f"（2D 截面 {v.mpa_diameter_2d_mm:.1f} mm，z={v.slice_z}）"
        )
        if discrepancy_note is not None:
            mpa_note += f"；{discrepancy_note}"
        pa_ao_note = (
            f"三维定量实测 PA/Ao 比值 3D={v.pa_ao_ratio_3d:.2f}"
            f"（2D={v.pa_ao_ratio_2d:.2f}）"
        )
        updated_pa = other.pulmonary_artery.model_copy(
            update={
                "mpa_measured_note": mpa_note,
                "pa_ao_measured_note": pa_ao_note,
                "supporting_fact_ids": _append_unique(
                    other.pulmonary_artery.supporting_fact_ids,
                    quant_record.obs_id,
                ),
            }
        )
        other = other.model_copy(update={"pulmonary_artery": updated_pa})

    return HRCTReadingRecord(
        scan_info=scan_info,
        inspiratory_quality=assessment.inspiratory_quality,
        inspiratory_quality_note=assessment.inspiratory_quality_note,
        distribution=assessment.distribution,
        fibrosis=assessment.fibrosis,
        infiltrative_active=assessment.infiltrative_active,
        small_airway=assessment.small_airway,
        cystic_emphysema=assessment.cystic_emphysema,
        other_findings=other,
        pattern_synthesis=assessment.pattern_synthesis,
    )


def backfill_hrct_reading(
    *,
    case_id: str,
    view: RadiologyView,
    series: CTSeriesInfo | None,
    ct_trace: Sequence[CTObservationRecord],
    quant_record: CTQuantRecord | None,
    opinion: SpecialistOpinion,
    model: Model,
    params: LLMParams,
    prior_reading: HRCTReadingRecord | None = None,
    recheck_queries: Sequence[TargetedQuery] = (),
    recheck_responses: Sequence[QueryResponse] = (),
    on_progress: ProgressCallback | None = None,
) -> HRCTReadingRecord:
    """独立后置表单回填：仅将实际观察、定量测量、复核答复与影像结论客观映射到医生审阅表单。"""
    valid_ids = {rec.obs_id for rec in ct_trace}
    if quant_record is not None:
        valid_ids.add(quant_record.obs_id)

    agent: Agent[None, HRCTReadingAssessment] = Agent(
        model=model,
        output_type=HRCTReadingAssessment,
        system_prompt=_BACKFILL_SYSTEM_PROMPT,
        retries=params.max_retries,
    )

    @agent.output_validator
    def _validate_reading(output: HRCTReadingAssessment) -> HRCTReadingAssessment:
        unknown_ids = sorted(set(collect_reading_fact_ids(output)) - valid_ids)
        if unknown_ids:
            raise ModelRetry(
                f"回填表单引用了不存在的事实编号: {unknown_ids}。"
                f"仅允许引用真实出现过的编号: {sorted(valid_ids)}。"
            )
        if recheck_responses:
            conflicts = _find_limited_absent_conflicts(
                output, recheck_queries, recheck_responses
            )
            if conflicts:
                raise ModelRetry(
                    f"本轮复核答复存在检查条件受限（limited_by_exam），涉及征象 {conflicts} "
                    "无法可靠区分或排除，禁止标为 absent（明确无）。"
                    "请更正为 unassessable（受限无法评估）并填写简短客观的 unassessable_reason。"
                )
        return output

    parts = [
        f"case_id: {anonymous_case_id(case_id)}",
        f"scan_metadata:\n{format_scan_metadata_for_agent(series, quant_record)}",
    ]
    obs_block = "\n\n".join(f"[{rec.obs_id}]\n{rec.text}" for rec in ct_trace)
    parts.append(f"ct_observations:\n{obs_block}")
    if quant_record is not None:
        parts.append(f"ct_quant_measurements:\n{format_quant_for_prompt(quant_record)}")
    if prior_reading is not None:
        parts.append(f"prior_hrct_reading_record:\n{format_reading_for_prompt(prior_reading)}")
    if recheck_responses:
        parts.append(
            f"recheck_qa:\n{_format_recheck_qa_for_backfill(recheck_queries, recheck_responses)}"
        )
    parts.append(f"radiology_opinion:\n{opinion.model_dump_json(indent=2)}")

    run_result = run_agent_sync(
        agent,
        "\n\n".join(parts),
        model_settings=params.model_settings(),
        usage_limits=UsageLimits(request_limit=3),
        on_progress=on_progress,
        label="radiology:reading_sheet",
    )
    return finalize_reading_record(
        run_result.output,
        case_id=case_id,
        view=view,
        series=series,
        quant_record=quant_record,
    )


def _format_refs(fact_ids: Sequence[str]) -> str:
    return f" [依据: {', '.join(fact_ids)}]" if fact_ids else ""


def format_reading_for_prompt(record: HRCTReadingRecord) -> str:
    """将完整 HRCTReadingRecord 格式化为供影像 Pass 2 与追问助手读取的内部记忆文本。"""
    s = record.scan_info
    d = record.distribution
    f = record.fibrosis
    inf = record.infiltrative_active
    sa = record.small_airway
    ce = record.cystic_emphysema
    ot = record.other_findings
    ps = record.pattern_synthesis

    qual_label = dict(_QUALITY_OPTIONS).get(record.inspiratory_quality, record.inspiratory_quality)
    cran_label = dict(_CRANIOCAUDAL_OPTIONS).get(d.craniocaudal, d.craniocaudal)
    if d.craniocaudal == "other" and d.craniocaudal_other:
        cran_label = f"其他（{d.craniocaudal_other}）"
    sym_label = dict(_SYMMETRY_OPTIONS).get(d.symmetry, d.symmetry)
    ax_label = dict(_AXIAL_OPTIONS).get(d.axial, d.axial)
    if d.axial == "other" and d.axial_other:
        ax_label = f"其他（{d.axial_other}）"

    subpleural_label = dict(_SUBPLEURAL_SPARING_OPTIONS).get(
        d.subpleural_sparing, d.subpleural_sparing
    )
    lines = [
        "【一、患者基础锚点与扫描技术参数】",
        f"- 病例标识: {s.case_id} | 性别: {s.sex or '未提供'} | 年龄: {s.age or '未提供'} | 检查日期: {s.exam_date or '未提供'}",
        f"- 设备: {s.device or '未提供'} | 排数: {s.detector_rows or '未标注'} | 重建核: {s.reconstruction_kernel or '未标注'}",
        f"- 扫描技术: {s.position_and_technique} | 层厚: {s.slice_thickness_mm if s.slice_thickness_mm is not None else '未知'} mm | 层间距: {s.slice_spacing_mm if s.slice_spacing_mm is not None else '未知'} mm",
        "【二、影像学技术评估】",
        f"- 吸气相质量: {qual_label}" + (f"（{record.inspiratory_quality_note}）" if record.inspiratory_quality_note else ""),
        f"- 呼气相: {_PHASE_LABELS[s.expiratory_phase]}",
        f"- 俯卧位扫描: {_PHASE_LABELS[s.prone_scan]}",
        "【三、肺部病变分布与定位】",
        f"- 上下轴分布: {cran_label}{_format_refs(d.supporting_fact_ids)}",
        f"- 左右对称性: {sym_label}",
        f"- 轴向分布: {ax_label}",
        f"- 胸膜下豁免: {subpleural_label}" + _format_reason(d.unassessable_reason),
        "【四、关键影像征象详述】",
        "（1）纤维化相关征象：",
        f"  - 网状影: {_STATUS_LABELS[f.reticulation.status]}"
        + (
            f"（类型: {_map_single(_RETIC_TYPE, f.reticulation.reticulation_type)}；"
            f"分布: {_map_multi(_RETIC_DIST, f.reticulation.distribution)}）"
            if f.reticulation.status == "present"
            else _format_reason(f.reticulation.unassessable_reason)
        )
        + _format_refs(f.reticulation.supporting_fact_ids),
        f"  - 牵拉性支气管/细支气管扩张: {_STATUS_LABELS[f.traction_bronchiectasis.status]}"
        + (
            f"（程度: {_map_single(_TB_SEV, f.traction_bronchiectasis.severity)}；"
            f"分布: {_map_multi(_TB_DIST, f.traction_bronchiectasis.distribution)}）"
            if f.traction_bronchiectasis.status == "present"
            else _format_reason(f.traction_bronchiectasis.unassessable_reason)
        )
        + _format_refs(f.traction_bronchiectasis.supporting_fact_ids),
        f"  - 蜂窝样改变: {_STATUS_LABELS[f.honeycombing.status]}"
        + (
            f"（形态: {_map_single(_HC_MORPH, f.honeycombing.morphology)}；"
            f"囊壁: {_map_single(_HC_WALL, f.honeycombing.wall)}；"
            f"分布: {_map_multi(_HC_DIST, f.honeycombing.distribution)}；"
            f"大小: {_map_single(_HC_SIZE, f.honeycombing.size)}）"
            if f.honeycombing.status == "present"
            else _format_reason(f.honeycombing.unassessable_reason)
        )
        + _format_refs(f.honeycombing.supporting_fact_ids),
        f"  - 结构扭曲: {_STATUS_LABELS[f.architectural_distortion.status]}"
        + (
            f"（表现: {_map_multi(_AD_MANIF, f.architectural_distortion.manifestations)}；"
            f"程度: {_map_single(_AD_SEV, f.architectural_distortion.severity)}）"
            if f.architectural_distortion.status == "present"
            else _format_reason(f.architectural_distortion.unassessable_reason)
        )
        + _format_refs(f.architectural_distortion.supporting_fact_ids),
        f"  - 肺叶体积缩小: {_STATUS_LABELS[f.lobar_volume_loss.status]}"
        + (
            f"（侧别: {_map_single(_LOBE_LAT, f.lobar_volume_loss.laterality)}）"
            if f.lobar_volume_loss.status == "present"
            else _format_reason(f.lobar_volume_loss.unassessable_reason)
        )
        + _format_refs(f.lobar_volume_loss.supporting_fact_ids),
        "（2）浸润/活动性病变征象：",
        f"  - 磨玻璃影（GGO）: {_STATUS_LABELS[inf.ggo.status]}"
        + (
            f"（密度: {_map_single(_GGO_DENS, inf.ggo.density)}；"
            f"边界: {_map_single(_GGO_MARGIN, inf.ggo.margin)}；"
            f"分布: {_map_multi(_GGO_DIST, inf.ggo.distribution)}；"
            f"合并细网状影: {_SUBFIELD_YN_LABELS[inf.ggo.with_fine_reticulation] if inf.ggo.with_fine_reticulation else '未细化'}）"
            if inf.ggo.status == "present"
            else _format_reason(inf.ggo.unassessable_reason)
        )
        + _format_refs(inf.ggo.supporting_fact_ids),
        f"  - 实变: {_STATUS_LABELS[inf.consolidation.status]}"
        + (
            f"（形态: {_map_multi(_CONS_MORPH, inf.consolidation.morphology)}；"
            f"分布: {_map_multi(_CONS_DIST, inf.consolidation.distribution)}；"
            f"空气支气管征: {_SUBFIELD_YN_LABELS[inf.consolidation.air_bronchogram] if inf.consolidation.air_bronchogram else '未细化'}）"
            if inf.consolidation.status == "present"
            else _format_reason(inf.consolidation.unassessable_reason)
        )
        + _format_refs(inf.consolidation.supporting_fact_ids),
        f"  - 结节影: {_STATUS_LABELS[inf.nodules.status]}"
        + (
            f"（分布: {_map_multi(_NOD_DIST, inf.nodules.distribution)}；"
            f"形态: {_map_multi(_NOD_MORPH, inf.nodules.morphology)}）"
            if inf.nodules.status == "present"
            else _format_reason(inf.nodules.unassessable_reason)
        )
        + _format_refs(inf.nodules.supporting_fact_ids),
        "（3）小气道与空气潴留征象：",
        f"  - 马赛克灌注: {_STATUS_LABELS[sa.mosaic_attenuation.status]}"
        + (
            f"（类型: {_map_single(_MOSAIC_TYPE, sa.mosaic_attenuation.mosaic_type)}；"
            f"分布: {_map_multi(_MOSAIC_DIST, sa.mosaic_attenuation.distribution)}）"
            if sa.mosaic_attenuation.status == "present"
            else _format_reason(sa.mosaic_attenuation.unassessable_reason)
        )
        + _format_refs(sa.mosaic_attenuation.supporting_fact_ids),
        f"  - 空气潴留: {_STATUS_LABELS[sa.air_trapping.status]}"
        + (
            f"（呼气相确认: {_SUBFIELD_YN_LABELS[sa.air_trapping.expiratory_confirmed] if sa.air_trapping.expiratory_confirmed else '未细化'}；"
            f"程度: {_map_single(_AIRTRAP_SEV, sa.air_trapping.severity)}）"
            if sa.air_trapping.status == "present"
            else _format_reason(sa.air_trapping.unassessable_reason)
        )
        + _format_refs(sa.air_trapping.supporting_fact_ids),
        f"  - 三密度征: {_STATUS_LABELS[sa.three_density_sign.status]}"
        + _format_reason(sa.three_density_sign.unassessable_reason)
        + _format_refs(sa.three_density_sign.supporting_fact_ids),
        "（4）囊性/空洞性病变：",
        f"  - 囊肿: {_STATUS_LABELS[ce.cysts.status]}"
        + (
            f"（形态: {_map_single(_CYST_SHAPE, ce.cysts.shape)}；"
            f"壁: {_map_single(_CYST_WALL, ce.cysts.wall)}；"
            f"分布: {_map_multi(_CYST_DIST, ce.cysts.distribution)}；"
            f"大小: {_map_single(_CYST_SIZE, ce.cysts.size)}）"
            if ce.cysts.status == "present"
            else _format_reason(ce.cysts.unassessable_reason)
        )
        + _format_refs(ce.cysts.supporting_fact_ids),
        f"  - 肺气肿/肺大疱: {_STATUS_LABELS[ce.emphysema_bullae.status]}"
        + (
            f"（类型: {_map_multi(_EMPH_TYPE, ce.emphysema_bullae.emphysema_types)}；"
            f"分布: {_map_multi(_EMPH_DIST, ce.emphysema_bullae.distribution)}）"
            if ce.emphysema_bullae.status == "present"
            else _format_reason(ce.emphysema_bullae.unassessable_reason)
        )
        + _format_refs(ce.emphysema_bullae.supporting_fact_ids),
        "（5）其他相关征象：",
        f"  - 淋巴结肿大: {_STATUS_LABELS[ot.lymphadenopathy.status]}"
        + (
            f"（部位: {_map_multi(_LYMPH_LOC, ot.lymphadenopathy.locations)}）"
            if ot.lymphadenopathy.status == "present"
            else _format_reason(ot.lymphadenopathy.unassessable_reason)
        )
        + _format_refs(ot.lymphadenopathy.supporting_fact_ids),
        f"  - 胸腔积液: {_STATUS_LABELS[ot.pleural_effusion.status]}"
        + (
            f"（量: {_map_single(_EFF_AMT, ot.pleural_effusion.amount)}）"
            if ot.pleural_effusion.status == "present"
            else _format_reason(ot.pleural_effusion.unassessable_reason)
        )
        + _format_refs(ot.pleural_effusion.supporting_fact_ids),
        f"  - 胸膜增厚: {_STATUS_LABELS[ot.pleural_thickening.status]}"
        + (
            f"（范围: {_map_single(_PLEURA_EXT, ot.pleural_thickening.extent)}）"
            if ot.pleural_thickening.status == "present"
            else _format_reason(ot.pleural_thickening.unassessable_reason)
        )
        + _format_refs(ot.pleural_thickening.supporting_fact_ids),
        f"  - 胸膜钙化: {_STATUS_LABELS[ot.pleural_calcification.status]}"
        + _format_reason(ot.pleural_calcification.unassessable_reason)
        + _format_refs(ot.pleural_calcification.supporting_fact_ids),
        f"  - 主肺动脉直径增宽: {_STATUS_LABELS[ot.pulmonary_artery.mpa_enlarged]}"
        + (f"（{ot.pulmonary_artery.mpa_measured_note}）" if ot.pulmonary_artery.mpa_measured_note else "")
        + _format_refs(ot.pulmonary_artery.supporting_fact_ids),
        f"  - 肺动脉/主动脉比值增宽: {_STATUS_LABELS[ot.pulmonary_artery.pa_ao_ratio_enlarged]}"
        + (f"（{ot.pulmonary_artery.pa_ao_measured_note}）" if ot.pulmonary_artery.pa_ao_measured_note else "")
        + _format_reason(ot.pulmonary_artery.unassessable_reason),
        f"  - 食管: {_ESOPH_STATUS[ot.esophagus.status]}"
        + (f"（{ot.esophagus.note}）" if ot.esophagus.note else "")
        + _format_reason(ot.esophagus.unassessable_reason)
        + _format_refs(ot.esophagus.supporting_fact_ids),
        "【五、综合模式识别与鉴别提示】",
        f"- 主要考虑模式: {ps.primary_pattern}"
        + (f"（{' + '.join(ps.primary_mixed_components)}）" if ps.primary_mixed_components else "")
        + f" | 主要鉴别方向: {'、'.join(ps.primary_differentials) or '待临床结合'}",
    ]
    if ps.secondary_pattern:
        lines.append(
            f"- 次要考虑模式: {ps.secondary_pattern}"
            + (f"（{' + '.join(ps.secondary_mixed_components)}）" if ps.secondary_mixed_components else "")
            + f" | 次要鉴别方向: {'、'.join(ps.secondary_differentials) or '无'}"
        )
    if ps.summary_rationale:
        lines.append(f"- 模式收敛依据: {ps.summary_rationale}{_format_refs(ps.supporting_fact_ids)}")
    return "\n".join(lines)


def format_reading_markdown(record: HRCTReadingRecord) -> str:
    """将 HRCTReadingRecord 渲染为带勾选框的完整结构化 HRCT 阅片表单（不含诊断信心）。"""
    s = record.scan_info
    d = record.distribution
    f = record.fibrosis
    inf = record.infiltrative_active
    sa = record.small_airway
    ce = record.cystic_emphysema
    ot = record.other_findings
    ps = record.pattern_synthesis

    lines: list[str] = [
        "### 间质性肺疾病高分辨率 CT 影像结构化报告（完整内部阅片表单）",
        "",
        "#### 一、患者基本信息与扫描参数",
        f"- **病例 ID**：`{s.case_id}`",
        f"- **性别**：{_boxes_single([('男', '男'), ('女', '女')], s.sex)}　**年龄**：{s.age or '未提供'}",
        f"- **检查日期**：{s.exam_date or '未提供'}",
        f"- **检查设备**：{s.device or '未提供'}　**CT 排数**：{s.detector_rows or '未标注'}",
        (
            f"- **扫描技术**：{s.position_and_technique}；"
            f"重建核：{s.reconstruction_kernel or '未标注'}；"
            f"层厚：{s.slice_thickness_mm if s.slice_thickness_mm is not None else '未知'} mm，"
            f"层间隔：{s.slice_spacing_mm if s.slice_spacing_mm is not None else '未知'} mm"
        ),
        "",
        "#### 二、影像学技术评估",
        f"- **吸气相质量**：{_boxes_single(_QUALITY_OPTIONS, record.inspiratory_quality)}"
        + (f"（说明：{record.inspiratory_quality_note}）" if record.inspiratory_quality_note else ""),
        f"- **呼气相**：{_boxes_single([('annotated_present', '已提供'), ('not_annotated', '未提供')], s.expiratory_phase)}",
        f"- **俯卧位扫描**：{_boxes_single([('annotated_present', '已提供'), ('not_annotated', '未提供')], s.prone_scan)}",
        "",
        "#### 三、肺部病变影像表现描述",
        "##### 1. 病变分布与定位",
        f"- **上下轴分布（头-足方向）**：{_boxes_single(_CRANIOCAUDAL_OPTIONS, d.craniocaudal)}"
        + (f"（具体：{d.craniocaudal_other}）" if d.craniocaudal == "other" and d.craniocaudal_other else ""),
        f"- **左右对称性**：{_boxes_single(_SYMMETRY_OPTIONS, d.symmetry)}",
        f"- **轴向分布（胸膜至肺门方向）**：{_boxes_single(_AXIAL_OPTIONS, d.axial)}"
        + (f"（具体：{d.axial_other}）" if d.axial == "other" and d.axial_other else ""),
        f"- **胸膜下豁免**：{_boxes_single(_SUBPLEURAL_SPARING_OPTIONS, d.subpleural_sparing)}"
        + _format_reason(d.unassessable_reason),
        "",
        "##### 2. 关键影像征象详述",
        "**（1）纤维化相关征象**",
        f"- **网状影（Reticulation）**：{_status_boxes(f.reticulation.status)}"
        + _format_reason(f.reticulation.unassessable_reason),
    ]
    if f.reticulation.status == "present":
        lines.append(
            f"  - 类型：{_boxes_single(list(_RETIC_TYPE.items()), _selected_or_not_specified(f.reticulation.reticulation_type))} ｜ "
            f"分布：{_boxes_multi(list(_RETIC_DIST.items()), f.reticulation.distribution)}"
        )

    lines.append(
        f"- **牵拉性支气管扩张/细支气管扩张**：{_status_boxes(f.traction_bronchiectasis.status)}"
        + _format_reason(f.traction_bronchiectasis.unassessable_reason)
    )
    if f.traction_bronchiectasis.status == "present":
        lines.append(
            f"  - 程度：{_boxes_single(list(_TB_SEV.items()), _selected_or_not_specified(f.traction_bronchiectasis.severity))} ｜ "
            f"分布：{_boxes_multi(list(_TB_DIST.items()), f.traction_bronchiectasis.distribution)}"
        )

    lines.append(
        f"- **蜂窝样改变（Honeycombing）**：{_status_boxes(f.honeycombing.status)}"
        + _format_reason(f.honeycombing.unassessable_reason)
    )
    if f.honeycombing.status == "present":
        lines.append(
            f"  - 形态：{_boxes_single(list(_HC_MORPH.items()), _selected_or_not_specified(f.honeycombing.morphology))} ｜ "
            f"囊壁：{_boxes_single(list(_HC_WALL.items()), _selected_or_not_specified(f.honeycombing.wall))}"
        )
        lines.append(
            f"  - 分布：{_boxes_multi(list(_HC_DIST.items()), f.honeycombing.distribution)} ｜ "
            f"大小：{_boxes_single(list(_HC_SIZE.items()), _selected_or_not_specified(f.honeycombing.size))}"
        )

    lines.append(
        f"- **结构扭曲（Architectural distortion）**：{_status_boxes(f.architectural_distortion.status)}"
        + _format_reason(f.architectural_distortion.unassessable_reason)
    )
    if f.architectural_distortion.status == "present":
        lines.append(
            f"  - 表现：{_boxes_multi(list(_AD_MANIF.items()), f.architectural_distortion.manifestations)} ｜ "
            f"程度：{_boxes_single(list(_AD_SEV.items()), _selected_or_not_specified(f.architectural_distortion.severity))}"
        )

    lines.append(
        f"- **肺叶体积缩小**：{_status_boxes(f.lobar_volume_loss.status)}"
        + _format_reason(f.lobar_volume_loss.unassessable_reason)
    )
    if f.lobar_volume_loss.status == "present":
        lines.append(
            f"  - 侧别：{_boxes_single(list(_LOBE_LAT.items()), _selected_or_not_specified(f.lobar_volume_loss.laterality))}"
        )

    lines.extend(["", "**（2）浸润/活动性病变征象**"])
    lines.append(
        f"- **磨玻璃影（GGO）**：{_status_boxes(inf.ggo.status)}"
        + _format_reason(inf.ggo.unassessable_reason)
    )
    if inf.ggo.status == "present":
        lines.append(
            f"  - 密度：{_boxes_single(list(_GGO_DENS.items()), _selected_or_not_specified(inf.ggo.density))} ｜ "
            f"边界：{_boxes_single(list(_GGO_MARGIN.items()), _selected_or_not_specified(inf.ggo.margin))}"
        )
        lines.append(
            f"  - 分布：{_boxes_multi(list(_GGO_DIST.items()), inf.ggo.distribution)} ｜ "
            f"合并细网状影：{_boxes_single(list(_SUBFIELD_YN_LABELS.items()), _selected_or_not_specified(inf.ggo.with_fine_reticulation))}"
        )

    lines.append(
        f"- **实变（Consolidation）**：{_status_boxes(inf.consolidation.status)}"
        + _format_reason(inf.consolidation.unassessable_reason)
    )
    if inf.consolidation.status == "present":
        lines.append(
            f"  - 形态：{_boxes_multi(list(_CONS_MORPH.items()), inf.consolidation.morphology)} ｜ "
            f"分布：{_boxes_multi(list(_CONS_DIST.items()), inf.consolidation.distribution)}"
        )
        lines.append(
            f"  - 含空气支气管征：{_boxes_single(list(_SUBFIELD_YN_LABELS.items()), _selected_or_not_specified(inf.consolidation.air_bronchogram))}"
        )

    lines.append(
        f"- **结节影**：{_status_boxes(inf.nodules.status)}"
        + _format_reason(inf.nodules.unassessable_reason)
    )
    if inf.nodules.status == "present":
        lines.append(
            f"  - 分布：{_boxes_multi(list(_NOD_DIST.items()), inf.nodules.distribution)} ｜ "
            f"形态：{_boxes_multi(list(_NOD_MORPH.items()), inf.nodules.morphology)}"
        )

    lines.extend(["", "**（3）小气道与空气潴留征象**"])
    lines.append(
        f"- **马赛克灌注（Mosaic attenuation）**：{_status_boxes(sa.mosaic_attenuation.status)}"
        + _format_reason(sa.mosaic_attenuation.unassessable_reason)
    )
    if sa.mosaic_attenuation.status == "present":
        lines.append(
            f"  - 类型：{_boxes_single(list(_MOSAIC_TYPE.items()), _selected_or_not_specified(sa.mosaic_attenuation.mosaic_type))} ｜ "
            f"分布：{_boxes_multi(list(_MOSAIC_DIST.items()), sa.mosaic_attenuation.distribution)}"
        )

    lines.append(
        f"- **空气潴留（Air trapping）**：{_status_boxes(sa.air_trapping.status)}"
        + _format_reason(sa.air_trapping.unassessable_reason)
    )
    if sa.air_trapping.status == "present":
        lines.append(
            f"  - 呼气相确认：{_boxes_single(list(_SUBFIELD_YN_LABELS.items()), _selected_or_not_specified(sa.air_trapping.expiratory_confirmed))} ｜ "
            f"程度：{_boxes_single(list(_AIRTRAP_SEV.items()), _selected_or_not_specified(sa.air_trapping.severity))}"
        )

    lines.append(
        f"- **三密度征（Three-density sign）**：{_status_boxes(sa.three_density_sign.status)}"
        + _format_reason(sa.three_density_sign.unassessable_reason)
    )

    lines.extend(["", "**（4）囊性/空洞性病变**"])
    lines.append(
        f"- **囊肿（Cysts）**：{_status_boxes(ce.cysts.status)}"
        + _format_reason(ce.cysts.unassessable_reason)
    )
    if ce.cysts.status == "present":
        lines.append(
            f"  - 形态：{_boxes_single(list(_CYST_SHAPE.items()), _selected_or_not_specified(ce.cysts.shape))} ｜ "
            f"壁：{_boxes_single(list(_CYST_WALL.items()), _selected_or_not_specified(ce.cysts.wall))}"
        )
        lines.append(
            f"  - 分布：{_boxes_multi(list(_CYST_DIST.items()), ce.cysts.distribution)} ｜ "
            f"大小：{_boxes_single(list(_CYST_SIZE.items()), _selected_or_not_specified(ce.cysts.size))}"
        )

    lines.append(
        f"- **肺气肿/肺大疱**：{_status_boxes(ce.emphysema_bullae.status)}"
        + _format_reason(ce.emphysema_bullae.unassessable_reason)
    )
    if ce.emphysema_bullae.status == "present":
        lines.append(
            f"  - 类型：{_boxes_multi(list(_EMPH_TYPE.items()), ce.emphysema_bullae.emphysema_types)} ｜ "
            f"分布：{_boxes_multi(list(_EMPH_DIST.items()), ce.emphysema_bullae.distribution)}"
        )

    lines.extend(["", "**（5）其他相关征象**"])
    lines.append(
        f"- **淋巴结肿大**：{_status_boxes(ot.lymphadenopathy.status)}"
        + _format_reason(ot.lymphadenopathy.unassessable_reason)
    )
    if ot.lymphadenopathy.status == "present":
        lines.append(
            f"  - 部位：{_boxes_multi(list(_LYMPH_LOC.items()), ot.lymphadenopathy.locations)}"
        )

    lines.append(
        f"- **胸腔积液**：{_status_boxes(ot.pleural_effusion.status)}"
        + (
            f"（积液量：{_boxes_single(list(_EFF_AMT.items()), _selected_or_not_specified(ot.pleural_effusion.amount))}）"
            if ot.pleural_effusion.status == "present"
            else _format_reason(ot.pleural_effusion.unassessable_reason)
        )
    )
    lines.append(
        f"- **胸膜增厚**：{_status_boxes(ot.pleural_thickening.status)}"
        + (
            f"（范围：{_boxes_single(list(_PLEURA_EXT.items()), _selected_or_not_specified(ot.pleural_thickening.extent))}）"
            if ot.pleural_thickening.status == "present"
            else _format_reason(ot.pleural_thickening.unassessable_reason)
        )
    )
    lines.append(
        f"- **胸膜钙化**：{_status_boxes(ot.pleural_calcification.status)}"
        + _format_reason(ot.pleural_calcification.unassessable_reason)
    )
    lines.append(
        f"- **主肺动脉直径增宽**：{_status_boxes(ot.pulmonary_artery.mpa_enlarged)}"
        + (f"（{ot.pulmonary_artery.mpa_measured_note}）" if ot.pulmonary_artery.mpa_measured_note else "")
    )
    lines.append(
        f"- **肺动脉/主动脉比值增宽**：{_status_boxes(ot.pulmonary_artery.pa_ao_ratio_enlarged)}"
        + (f"（{ot.pulmonary_artery.pa_ao_measured_note}）" if ot.pulmonary_artery.pa_ao_measured_note else "")
        + _format_reason(ot.pulmonary_artery.unassessable_reason)
    )
    lines.append(
        f"- **食管**：{_boxes_single(list(_ESOPH_STATUS.items()), ot.esophagus.status)}"
        + (f"（{ot.esophagus.note}）" if ot.esophagus.note else "")
        + _format_reason(ot.esophagus.unassessable_reason)
    )

    lines.extend(["", "##### 3. 综合模式识别（基于上述征象）"])
    for pat in _ALL_PATTERNS:
        hint = PATTERN_PROTOTYPE_HINTS.get(pat)
        label = f"{pat}：{hint}" if hint else pat
        if pat == "混合型" and ps.primary_pattern == "混合型" and ps.primary_mixed_components:
            label = f"混合型：{' + '.join(ps.primary_mixed_components)}"
        lines.append(f"- {_box(ps.primary_pattern == pat, label)}")

    lines.extend(["", "#### 四、主要考虑模式与鉴别提示"])
    primary_desc = ps.primary_pattern
    if ps.primary_mixed_components:
        primary_desc += f"（{' + '.join(ps.primary_mixed_components)}）"
    lines.append(
        f"1. **主要考虑模式**：{primary_desc} ｜ **主要鉴别诊断**：{'；'.join(ps.primary_differentials) or '待临床结合'}"
    )
    if ps.secondary_pattern:
        sec_desc = ps.secondary_pattern
        if ps.secondary_mixed_components:
            sec_desc += f"（{' + '.join(ps.secondary_mixed_components)}）"
        lines.append(
            f"2. **次要考虑模式**：{sec_desc} ｜ **主要鉴别诊断**：{'；'.join(ps.secondary_differentials) or '无'}"
        )
    if ps.summary_rationale:
        lines.append(f"- **综合判断依据**：{ps.summary_rationale}")

    return "\n".join(lines)
