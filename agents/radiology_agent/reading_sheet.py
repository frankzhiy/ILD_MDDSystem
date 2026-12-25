"""报告阶段回填客观观察，写入最终选定的模式并渲染医生阅片表。"""

from __future__ import annotations

from collections.abc import Sequence
import json
import re

from pydantic_ai import Agent, ModelRetry, UsageLimits
from pydantic_ai.models import Model

from configs.llm_config import LLMParams
from llm.client import ProgressCallback, run_agent_sync
from agents.specialist_runtime import fact_choices, reference_choices
from schemas.case_views import RadiologyView, normalize_case_id
from schemas.radiology_reading import (
    FindingStatus,
    HRCTPatternSynthesis,
    HRCTReadingAssessment,
    HRCTReadingRecord,
    HRCTScanInfo,
    PatternCandidate,
    SubfieldYesNo,
    SubpleuralSparingStatus,
    collect_reading_fact_ids,
    validate_pattern_candidates,
)
from schemas.mdd_state import QueryResponse, TargetedQuery
from schemas.specialist_opinion import SpecialistOpinion
from tools.ct_input import DicomSeriesInfo
from tools.ct_metadata import (
    VIEW_LABELS,
    ct_view_status,
    format_observations,
    format_scan_metadata_for_agent,
    is_usable_observation,
)
from tools.ct_quant.schema import (
    CTQuantRecord,
    format_quant_for_prompt,
    vessel_discrepancy_warning,
)
from tools.ct_reader.cache import CTObservationRecord
from tools.ct_reader.dicom import CTSeriesInfo

_SUBFIELD_YN_LABELS: dict[SubfieldYesNo, str] = {
    "yes": "是",
    "no": "否",
    "not_specified": "未细化",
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

_BACKFILL_SYSTEM_PROMPT = """将本次图像观察、三维测量和定向复核结果整理为医生可逐项核对的 HRCT 阅片记录。只整理技术条件与客观所见，模式由程序从已定稿的结论写入。记录每项判断的实际来源，临床说明使用自然中文，编号单独溯源。

先分清来源。原始图像观察和三维测量记录实际所见，复核答复可澄清原始记录的适用范围。复核可以修订判断，新增所见则需要对应的原始观察。核对文末的对照表，直接按同一行引用的原始记录判断每个事实有无出处。征象定义、空间关系、相对分布和时间变化各自需要对应记录。原句混入病因解释、判断或未经证实的细节时，列出差异，给出可据实引用的客观所见和局限。

先核对所见的解剖范围与成像条件，再区分记录状态。明确观察到的征象记为有。相关区域能够可靠评价且明确未见时才记为明确无。能够评价但材料中没有肯定或否定描述时记为未见报告。采集、显示或证据本身不足以分辨目标征象时记为受限无法评估。只为受限的项目简述直接原因，局部限制仅作用于它所影响的判断。以本次目录和实际观察为准。标注不明、疑似或尚未调阅均不能写成未提供。确认时相相关所见时引用对应序列的观察。

主要征象存在时再记录其细分特征，未描述的属性保留为未细化。主要征象未确立时留空下属属性。分布与吸气质量同样区分未明确和客观受限。血管径线与比值结合实际测量方法、扫描条件、患者特征和图像形态综合判断。不同测量口径明显不一致时，保留影响判读的差异。

如有复核答复，按部位和征象对照初评与复核的原始观察，保留修正依据和仍未澄清的限制。"""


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
    ct_trace: Sequence[CTObservationRecord] = (),
) -> HRCTScanInfo:
    """从基础人口学锚点与 CT 序列元信息确定性构建患者及扫描技术块。"""
    anchors = view.base_anchors
    views = {
        "inspiratory_phase": ct_view_status(series, "吸气相", ct_trace)[0],
        "expiratory_phase": ct_view_status(series, "呼气相", ct_trace)[0],
        "supine_scan": ct_view_status(series, "仰卧位", ct_trace)[0],
        "prone_scan": ct_view_status(series, "俯卧位", ct_trace)[0],
    }
    if series is None:
        return HRCTScanInfo(case_id=case_id, sex=anchors.sex, age=anchors.age, **views)
    if isinstance(series, DicomSeriesInfo):
        p = series.parameters
        device = f"{p.manufacturer} {p.model}".strip() or None
        kernel = f"{p.kernel}（{p.kernel_type}）" if p.kernel else p.kernel_type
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
            **views,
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
        **views,
    )


def finalize_reading_record(
    assessment: HRCTReadingAssessment,
    *,
    case_id: str,
    view: RadiologyView,
    series: CTSeriesInfo | None,
    quant_record: CTQuantRecord | None,
    ct_trace: Sequence[CTObservationRecord] = (),
    final_candidate: PatternCandidate | None,
    final_fact_ids: list[str] | None = None,
) -> HRCTReadingRecord:
    """将代码确定的扫描技术信息与 Q1 肺动脉客观实测备注合并到结构化阅片记录中（不覆写判定状态）。"""
    scan_info = build_scan_info(case_id, view, series, ct_trace)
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

    quality = assessment.inspiratory_quality
    quality_note = assessment.inspiratory_quality_note
    if scan_info.inspiratory_phase == "not_provided":
        quality, quality_note = "unassessable", "本次未提供吸气相序列。"
    airway = assessment.small_airway
    trapping = airway.air_trapping
    if trapping.expiratory_confirmed == "yes":
        _, exp_refs = ct_view_status(series, "呼气相", ct_trace)
        if scan_info.expiratory_phase != "reviewed" or not any(
            getattr(r, "series_ref", None) in exp_refs and is_usable_observation(r)
            and r.obs_id in trapping.supporting_fact_ids for r in ct_trace
        ):
            # 保留原征象判断，撤去没有对应影像依据的时相确认。
            airway = airway.model_copy(update={
                "air_trapping": trapping.model_copy(update={"expiratory_confirmed": "not_specified"}),
            })
    return HRCTReadingRecord(
        scan_info=scan_info,
        inspiratory_quality=quality,
        inspiratory_quality_note=quality_note,
        distribution=assessment.distribution,
        fibrosis=assessment.fibrosis,
        infiltrative_active=assessment.infiltrative_active,
        small_airway=airway,
        cystic_emphysema=assessment.cystic_emphysema,
        other_findings=other,
        pattern_synthesis=HRCTPatternSynthesis.from_candidate(final_candidate, final_fact_ids),
        clarifications=assessment.clarifications,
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
    final_candidate: PatternCandidate | None,
    final_fact_ids: list[str] | None = None,
    recheck_queries: Sequence[TargetedQuery] = (),
    recheck_responses: Sequence[QueryResponse] = (),
    on_progress: ProgressCallback | None = None,
) -> HRCTReadingRecord:
    """独立后置表单回填：仅将实际观察、定量测量、复核答复与影像结论客观映射到医生审阅表单。"""
    valid_ids = {rec.obs_id for rec in ct_trace if is_usable_observation(rec)}
    if quant_record is not None:
        valid_ids.add(quant_record.obs_id)

    if final_candidate is not None:
        if final_candidate not in opinion.pattern_candidates:
            raise ValueError("最终影像模式须来自初评候选")
        validate_pattern_candidates([final_candidate], valid_ids)

    findings = {
        str(i): {
            "待核对的表述": f.statement,
            "引用": f.supporting_fact_ids,
        }
        for i, f in enumerate(opinion.objective_findings, 1)
    }
    agent: Agent[None, HRCTReadingAssessment] = Agent(
        model=model,
        output_type=HRCTReadingAssessment,
        capabilities=[
            fact_choices(valid_ids),
            reference_choices("finding_number", choices=findings),
        ],
        system_prompt=_BACKFILL_SYSTEM_PROMPT,
        retries=params.max_retries,
    )

    @agent.output_validator
    def _validate_reading(output: HRCTReadingAssessment) -> HRCTReadingAssessment:
        reason = output.small_airway.air_trapping.unassessable_reason or ""
        if re.search(r"未提供呼气相|呼气相(?:序列|图像)?未提供", reason):
            phase, _ = ct_view_status(series, "呼气相", ct_trace)
            if phase != "not_provided":
                raise ModelRetry(f"本次呼气相{VIEW_LABELS[phase]}，请按实际观察说明受限原因。")
        numbers = [n.finding_number for n in output.clarifications]
        if len(numbers) != len(set(numbers)) or set(numbers) - findings.keys():
            raise ModelRetry("核对表每个编号最多出现一次，只能引用本次所见。")
        unknown_ids = sorted(set(collect_reading_fact_ids(output)) - valid_ids)
        if unknown_ids:
            raise ModelRetry(
                f"回填表单引用了不存在的事实编号: {unknown_ids}。"
                f"仅允许引用真实出现过的编号: {sorted(valid_ids)}。"
            )
        return output

    parts = [
        f"case_id: {normalize_case_id(case_id)}",
        f"scan_metadata:\n{format_scan_metadata_for_agent(series, quant_record, ct_trace)}",
    ]
    obs_block = format_observations(ct_trace)
    parts.append(f"ct_observations:\n{obs_block}")
    if quant_record is not None:
        parts.append(f"ct_quant_measurements:\n{format_quant_for_prompt(quant_record)}")
    if recheck_responses:
        parts.append(
            f"recheck_qa:\n{_format_recheck_qa_for_backfill(recheck_queries, recheck_responses)}"
        )
    parts.append("所见与原始记录对照表\n" + json.dumps(findings, ensure_ascii=False, separators=(",", ":")))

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
        ct_trace=ct_trace,
        final_candidate=final_candidate, final_fact_ids=final_fact_ids,
    )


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
        "### 间质性肺疾病高分辨率 CT 影像结构化报告（医生审阅）",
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
        f"- **吸气相**：{VIEW_LABELS[s.inspiratory_phase]}",
        f"- **呼气相**：{VIEW_LABELS[s.expiratory_phase]}",
        f"- **仰卧位扫描**：{VIEW_LABELS[s.supine_scan]}",
        f"- **俯卧位扫描**：{VIEW_LABELS[s.prone_scan]}",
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

    pattern = ps.primary_pattern or "未定"
    if ps.primary_mixed_components:
        pattern += "（" + " + ".join(ps.primary_mixed_components) + "）"
    lines.extend(["", "#### 四、影像模式", f"- **主导模式**　{pattern}"])
    return "\n".join(lines)
