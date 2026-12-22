"""临床会诊纪要纯代码确定性渲染与产物落盘。"""

from __future__ import annotations

from pathlib import Path
import re

from mdd_orchestrator.html_renderer import render_mdd_html
from mdd_orchestrator.treatment import treatment_lines
from schemas.mdd_decision import MDDDecision, MDDTrace
from schemas.mdd_state import (
    ConclusionPriority,
    RecommendedWorkup,
    WorkupCategory,
    WorkupPriority,
)
from schemas.specialist_opinion import SpecialistOpinion, Specialty, SupportStrength
from tools.ct_metadata import format_scan_metadata

_REPO_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_OUTPUT_ROOT = _REPO_ROOT / "outputs" / "mdd"

_SPECIALTY_LABELS: dict[Specialty, str] = {
    "radiology": "影像科",
    "pulmonology": "呼吸科",
    "rheumatology": "风湿免疫科",
    "pathology": "病理科",
}

_STAGE_SHORT_LABELS: dict[int, str] = {
    1: "材料不足，暂缓初级判断并补查",
    2: "初步判断与下一步检查",
    3: "明确诊断与完整治疗方案",
}

_CONCLUSION_PRIORITY_LABELS: dict[ConclusionPriority, str] = {
    "primary": "主要结论",
    "secondary": "次要观点",
}

_STRENGTH_LABELS: dict[SupportStrength, str] = {
    "strong": "强支持",
    "moderate": "中等支持",
    "weak": "弱支持",
}

_WORKUP_PRIORITY_LABELS: dict[WorkupPriority, str] = {
    "essential": "最小必要",
    "targeted": "针对性鉴别",
    "optional": "补充参考",
}

_WORKUP_PRIORITY_ORDER: dict[WorkupPriority, int] = {
    "essential": 0,
    "targeted": 1,
    "optional": 2,
}

_WORKUP_CATEGORY_SECTIONS: tuple[tuple[WorkupCategory, str], ...] = (
    ("diagnostic", "诊断鉴别与分流"),
    ("safety_baseline", "安全基线与合并症评估"),
    ("auxiliary_followup", "辅助评估与暂缓项"),
)


def _collect_cited_documents(
    decision_core: MDDDecision,
    latest_opinions: dict[Specialty, SpecialistOpinion],
) -> list[tuple[str, list[str]]]:
    """按定稿裁决优先、去重保序汇总全部真实采信指南文献及核心要点。"""
    ordered_docs: dict[str, list[str]] = {}

    def _add(doc_name: str, key_point: str) -> None:
        name = doc_name.strip()
        if not name:
            return
        points = ordered_docs.setdefault(name, [])
        clean_point = key_point.strip()
        if clean_point and clean_point not in points:
            points.append(clean_point)

    for cite in decision_core.stage_cited_guidelines:
        _add(cite.document_name, cite.key_point)
    for conclusion in decision_core.conclusions:
        for cite in conclusion.cited_guidelines:
            _add(cite.document_name, cite.key_point)
    for workup in decision_core.recommended_workups:
        for cite in workup.cited_guidelines:
            _add(cite.document_name, cite.key_point)
    if decision_core.treatment_guidance is not None:
        for cite in decision_core.treatment_guidance.cited_guidelines:
            _add(cite.document_name, cite.key_point)
    for opinion in latest_opinions.values():
        for cite in opinion.cited_guidelines:
            _add(cite.document_name, cite.key_point)

    return list(ordered_docs.items())


def _format_guideline_title(document_name: str) -> str:
    stem = re.sub(r"\.pdf$", "", document_name.strip(), flags=re.IGNORECASE)
    stem = re.sub(r"^\d+_", "", stem)
    stem = stem.replace("_", " ").strip()
    if stem.startswith("《") and stem.endswith("》"):
        return stem
    return f"《{stem}》"


def _render_workup_sections(workups: list[RecommendedWorkup]) -> str:
    """按临床目的分组渲染下一步检查，组内按优先级保序排列，每条可行性说明仅展示一次。"""
    if not workups:
        return "当前多学科证据链已满足诊断收敛条件，暂无需追加新的诊断性检查。"

    grouped: dict[WorkupCategory, list[RecommendedWorkup]] = {
        cat: [] for cat, _ in _WORKUP_CATEGORY_SECTIONS
    }
    for item in workups:
        grouped[item.category].append(item)

    blocks: list[str] = []
    for cat, title in _WORKUP_CATEGORY_SECTIONS:
        items = sorted(
            grouped[cat],
            key=lambda w: _WORKUP_PRIORITY_ORDER[w.priority],
        )
        if not items:
            continue
        lines: list[str] = [f"#### {title}"]
        for idx, workup in enumerate(items, start=1):
            lines.append(
                f"{idx}. **{workup.item}**（{_WORKUP_PRIORITY_LABELS[workup.priority]}）"
            )
            purpose_text = workup.purpose.strip()
            impact_text = workup.expected_impact.strip()
            if impact_text and impact_text != purpose_text:
                purpose_line = f"{purpose_text}；{impact_text}"
            else:
                purpose_line = purpose_text
            lines.append(f"   - **临床目的与分流意义**：{purpose_line}")
            if workup.feasibility_note.strip():
                lines.append(f"   - **可行性与安全前提**：{workup.feasibility_note.strip()}")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def generate_narrative_report(
    decision_core: MDDDecision,
    *,
    latest_opinions: dict[Specialty, SpecialistOpinion],
) -> str:
    """由代码确定性渲染贴近临床阅读习惯的中文会诊纪要（结论置顶 → 分栏检查 → 治疗方案 → 各专科意见 → 去重指南）。"""
    stage_label = _STAGE_SHORT_LABELS.get(decision_core.final_stage, "")
    stage_header = (
        f"**会诊决策深度**：Stage {decision_core.final_stage}（{stage_label}）"
        if stage_label
        else f"**会诊决策深度**：Stage {decision_core.final_stage}"
    )
    active_labels = "、".join(_SPECIALTY_LABELS.get(spec, spec) for spec in latest_opinions) or "无"

    sections: list[str] = [
        "# 间质性肺疾病多学科会诊纪要",
        f"**病例编号**：{decision_core.case_id} ｜ **参会专科**：{active_labels}\n\n{stage_header}",
        "---",
        "### 一、 会诊结论",
    ]

    if decision_core.conclusions:
        conclusion_blocks: list[str] = []
        for idx, item in enumerate(decision_core.conclusions, start=1):
            specs = "、".join(_SPECIALTY_LABELS.get(s, s) for s in item.supporting_specialties) or "多学科综合"
            header = (
                f"{idx}. **{item.diagnosis}**"
                f"（{_CONCLUSION_PRIORITY_LABELS[item.priority]} · {_STRENGTH_LABELS[item.support_strength]}"
                f"｜支持专科：{specs}）"
            )
            lines = [header, f"   {item.rationale.strip()}"]
            clean_limits = [p.strip() for p in item.limiting_points if p.strip()]
            if clean_limits:
                lines.append(f"   - **待核实与局限**：{'；'.join(clean_limits)}")
            conclusion_blocks.append("\n".join(lines))
        sections.append("\n".join(conclusion_blocks))
    else:
        sections.append("当前决策深度下暂不下达诊断结论，请优先完善下方最小必要补查。")

    sections.append(f"> **决策深度依据**：{decision_core.stage_rationale.strip()}")

    sections.extend([
        "---",
        "### 二、 下一步检查安排",
        _render_workup_sections(decision_core.recommended_workups),
    ])

    has_treatment = decision_core.treatment_guidance is not None
    if decision_core.treatment_guidance is not None:
        sections.extend([
            "---",
            "### 三、 治疗方案与用药指导",
            "\n\n".join(treatment_lines(decision_core.treatment_guidance)),
        ])

    spec_heading = "### 四、 各专科会诊意见" if has_treatment else "### 三、 各专科会诊意见"
    sections.extend(["---", spec_heading])
    if latest_opinions:
        specialty_lines = [
            f"- **{_SPECIALTY_LABELS.get(spec, spec)}**：{opinion.clinical_summary.strip()}"
            for spec, opinion in latest_opinions.items()
        ]
        sections.append("\n".join(specialty_lines))
    else:
        sections.append("本次会诊无专科意见记录。")

    guide_heading = "### 五、 参考指南" if has_treatment else "### 四、 参考指南"
    sections.extend(["---", guide_heading])
    cited_documents = _collect_cited_documents(decision_core, latest_opinions)
    if cited_documents:
        guideline_lines = [
            f"- **{_format_guideline_title(doc_name)}**："
            f"{'；'.join(points) if points else '参见原文检索片段。'}"
            for doc_name, points in cited_documents
        ]
        sections.append("\n".join(guideline_lines))
    else:
        sections.append("本次会诊未引用特定检索指南片段。")

    return "\n\n".join(sections)


_UNSAFE_FILENAME_RE = re.compile(r'[\\/:*?"<>|\s]+')


def _sanitize_filename_part(value: str) -> str:
    """清理文件名不安全字符与空白，防止路径分隔符污染。"""
    return _UNSAFE_FILENAME_RE.sub("_", value.strip()).strip("_")


def format_run_stem(trace: MDDTrace) -> str:
    """生成「病例编号_时间_模式_run_id」运行目录与 HTML 文件前缀。"""
    case_label = _sanitize_filename_part(trace.case_id) or "case"
    safe_mode = trace.ablation_mode.replace("+", "_")
    return f"{case_label}_{trace.timestamp}_{safe_mode}_{trace.run_id}"


def save_mdd_outputs(
    trace: MDDTrace,
    output_root: Path | None = None,
) -> Path:
    """将双层决策结果、全链路留痕与离线 HTML 报告按消融模式落盘至 outputs/mdd/<ablation_mode>/。"""
    root = output_root if output_root is not None else _DEFAULT_OUTPUT_ROOT
    stem = format_run_stem(trace)
    run_dir = root / trace.ablation_mode / stem
    run_dir.mkdir(parents=True, exist_ok=False)

    (run_dir / f"{stem}_decision.json").write_text(
        trace.decision.model_dump_json(indent=2),
        encoding="utf-8",
    )
    report = trace.decision.narrative_report_md
    if trace.ct_series is not None:
        report += "\n\n## CT 输入与选片记录\n\n" + format_scan_metadata(
            trace.ct_series, trace.raw_ct_observations, trace.ct_quant
        )
    (run_dir / f"{stem}.md").write_text(
        report + "\n",
        encoding="utf-8",
    )
    (run_dir / f"{stem}_trace.json").write_text(
        trace.model_dump_json(indent=2),
        encoding="utf-8",
    )
    (run_dir / f"{stem}.html").write_text(
        render_mdd_html(trace),
        encoding="utf-8",
    )
    return run_dir
