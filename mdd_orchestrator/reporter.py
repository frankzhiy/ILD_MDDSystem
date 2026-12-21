"""叙述性临床会诊纪要生成（防漂移校验）与产物落盘。"""

from __future__ import annotations

from collections.abc import Sequence
import json
from pathlib import Path
import re

from pydantic import BaseModel, ConfigDict, Field
from pydantic_ai import Agent, ModelRetry, UsageLimits
from pydantic_ai.models import Model

from agents.specialist_runtime import managed_specialist_model, resolve_effective_max_steps
from configs.llm_config import LLMConfig, LLMParams
from llm.client import ProgressCallback, run_agent_sync
from mdd_orchestrator.html_renderer import render_mdd_html
from mdd_orchestrator.treatment import treatment_lines
from schemas.mdd_decision import MDDDecision, MDDTrace
from schemas.mdd_state import (
    ArbitrationRoundRecord,
    ConclusionPriority,
    DiagnosticConclusion,
    MergedEvidenceSummary,
    WorkupPriority,
    contains_unscoped_prescription,
)
from schemas.specialist_opinion import SpecialistOpinion, Specialty
from tools.ct_metadata import format_scan_metadata

_REPO_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_OUTPUT_ROOT = _REPO_ROOT / "outputs" / "mdd"
_PROMPT_PATH = Path(__file__).resolve().parent / "prompts" / "narrative_report.md"

_STAGE_4_RE = re.compile(r"Stage\s*4\b", re.IGNORECASE)
_PLACEHOLDER_DATE_RE = re.compile(r"(?:202X|20XX|XXXX)\s*年|\[填写日期\]", re.IGNORECASE)
_HEADING_PREFIX_ONLY_RE = re.compile(r"^#{1,6}(?:\s+[一二三四五六七八九十\d]+[、.．])?$")
_LIST_ITEM_RE = re.compile(r"^\s*(?:[-*+]|\d+[.、)])\s+")
_HR_RE = re.compile(r"^(?:-{3,}|\*{3,}|_{3,})$")
_BARE_MARKER_RE = re.compile(r"^(?:#{1,6}|\*{1,2}|[-*+]|\d+\.)$")
_PRONOUN_EXCLUDE_RE = re.compile(
    r"(?<![不未尚无非难需待可])(?:已|已经|明确|基本|予以|完全|最终)?排除(?:了)?"
    r"(?:该诊断|此诊断|该结论|本诊断|上述诊断|该方向)"
)
_FABRICATED_PATHOLOGY_RE = re.compile(
    r"(?<![非未无不])(?:病理形态|病理学形态|组织病理(?:学)?(?:形态|证实|提示|倾向|显示|诊断)|病理(?:已)?证实|活检(?:已)?证实)"
)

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

_WORKUP_PRIORITY_LABELS: dict[WorkupPriority, str] = {
    "essential": "最小必要",
    "targeted": "针对性鉴别",
    "optional": "补充参考",
}


class GuidelineSummaryItem(BaseModel):
    """绑定原始指南文献名的单篇核心参考要点说明。"""

    document_name: str = Field(
        description="必须与 cited_documents_ordered 中某篇文献的 document_name 字段完全一致。",
    )
    summary: str = Field(
        description="该篇参考指南的核心参考要点说明（合并其全部 key_points，不含书名号前缀）。",
    )


class NarrativeDraft(BaseModel):
    """由 reporter 模型按锁定骨架槽位逐段润色输出的结构化文本。"""

    model_config = ConfigDict(extra="forbid")

    opening_overview: str = Field(
        description="会诊开篇总述（1 段流畅中文，交代本次评估背景、参会专科与总体决策考量）。"
    )
    synthesis_lead: str = Field(
        description="综合会诊意见引言（1 段流畅中文，概括主次结论关系与当前临床决策重心）。"
    )
    conclusion_narratives: list[str] = Field(
        default_factory=list,
        description="与定稿结论顺序和数量一一对应的临床叙述正文列表（不含序号与加粗标题前缀）。",
    )
    specialty_narratives: dict[Specialty, str] = Field(
        default_factory=dict,
        description="键为参会专科英文标识、值为该专科会诊发言润色正文（不含专科名称前缀）。",
    )
    workup_narratives: list[str] = Field(
        default_factory=list,
        description="与定稿检查建议顺序和数量一一对应的临床叙述正文列表（不含序号、项目名与优先级前缀，自然融入可行性与安全前提）。",
    )
    guideline_summaries: list[GuidelineSummaryItem] = Field(
        default_factory=list,
        description="逐篇绑定 cited_documents_ordered 原始 document_name 的参考指南要点说明列表。",
    )


def _join_wrapped_segment(prev: str, nxt: str) -> str:
    """智能拼接被异常硬断行的相邻文本片段。"""
    raw_prev = prev.rstrip()
    raw_nxt = nxt.lstrip()
    if not raw_prev:
        return raw_nxt
    if not raw_nxt:
        return raw_prev
    if re.fullmatch(r"(?:#{1,6}|[-*+]|\d+\.)", raw_prev):
        return f"{raw_prev} {raw_nxt}"
    if raw_prev.endswith("**") and len(raw_prev) <= 4:
        return f"{raw_prev}{raw_nxt}"
    has_leading_ws = len(nxt) > len(raw_nxt)
    last_ch = raw_prev[-1]
    first_ch = raw_nxt[0]
    if last_ch.isascii() and last_ch.isalnum() and first_ch.isascii() and first_ch.isalnum():
        return f"{raw_prev} {raw_nxt}" if has_leading_ws else f"{raw_prev}{raw_nxt}"
    if prev.endswith(" ") or has_leading_ws:
        if last_ch in "（([【「/—-" or first_ch in "）)】」，。、：；！？":
            return f"{raw_prev}{raw_nxt}"
        if ord(last_ch) > 127 and ord(first_ch) > 127:
            return f"{raw_prev}{raw_nxt}"
        if last_ch.isascii() and first_ch.isascii():
            return f"{raw_prev} {raw_nxt}"
    return f"{raw_prev}{raw_nxt}"


def _is_block_boundary(line: str) -> bool:
    stripped = line.strip()
    if not stripped:
        return True
    if _HR_RE.match(stripped):
        return True
    if _BARE_MARKER_RE.match(stripped):
        return True
    if re.match(r"^#{1,6}(?:\s|$)", stripped):
        return True
    if stripped.startswith((">", "|")):
        return True
    if _LIST_ITEM_RE.match(line):
        return True
    return False


def _clean_wrapped_markdown(text: str) -> str:
    """修复模型输出中非法的词中硬换行、断裂标题和断裂表格行。"""
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    cleaned: list[str] = []
    idx = 0
    n = len(lines)

    while idx < n:
        line = lines[idx]
        stripped = line.strip()
        if not stripped:
            cleaned.append("")
            idx += 1
            continue

        # 若上一行是表格行，且当前行不以 | 开头却包含并结束于 |（如 "| :--- |\n :--- | :--- |"），并入上一表格行
        if (
            cleaned
            and cleaned[-1].lstrip().startswith("|")
            and not stripped.startswith("|")
            and stripped.endswith("|")
            and "|" in stripped
        ):
            cleaned[-1] = _join_wrapped_segment(cleaned[-1], line)
            idx += 1
            continue

        # 合并断裂的表格行（以 | 开头但未以 | 结尾）
        if stripped.startswith("|") and not stripped.endswith("|"):
            buf = stripped
            idx += 1
            while idx < n and lines[idx].strip():
                nxt = lines[idx]
                buf = _join_wrapped_segment(buf, nxt)
                idx += 1
                if buf.rstrip().endswith("|"):
                    break
            cleaned.append(buf)
            continue

        # 合并孤立标记或被截断的标题行（如 "#\n标题"、"### 二、\n 多学科讨论"）
        if _BARE_MARKER_RE.match(stripped) or _HEADING_PREFIX_ONLY_RE.match(stripped):
            buf = line.rstrip()
            idx += 1
            while idx < n and not lines[idx].strip():
                idx += 1
            if idx < n:
                buf = _join_wrapped_segment(buf, lines[idx])
                idx += 1
            # 若合并后成为列表项或普通行，留待后续自然处理；此处先写回并继续扫描续行
            while idx < n and not _is_block_boundary(lines[idx]):
                # 标题若已成完整句末或较长，仅在确为未闭合括号/顿号时继续合，避免把整段吸进标题
                if buf.lstrip().startswith("#") and not buf.rstrip().endswith(("（", "(", "、", "：", ":")):
                    break
                buf = _join_wrapped_segment(buf, lines[idx])
                idx += 1
            cleaned.append(buf)
            continue

        # 普通标题或列表项若末尾明显断在未闭合括号/连接符处，合并后续非边界续行
        buf = line.rstrip()
        idx += 1
        is_heading = bool(re.match(r"^#{1,6}\s+", stripped))
        is_list = bool(_LIST_ITEM_RE.match(line))
        if is_heading:
            while (
                idx < n
                and not _is_block_boundary(lines[idx])
                and not buf.endswith(("。", "！", "？", ".", "!", "?"))
                and (
                    buf.endswith(("（", "(", "、", "：", ":"))
                    or (buf.count("**") % 2 == 1)
                    or len(lines[idx].strip()) <= 12
                )
            ):
                buf = _join_wrapped_segment(buf, lines[idx])
                idx += 1
        elif not stripped.startswith((">", "|")) and not _HR_RE.match(stripped):
            # 普通段落或列表项：把紧跟的非块边界续行拼回同一逻辑句/列表项
            while idx < n and not _is_block_boundary(lines[idx]):
                # 若当前是独立元信息行（如 "**决策深度：** Stage 2"）且下一行也是独立加粗字段头，不合并
                nxt_stripped = lines[idx].strip()
                if (
                    not is_list
                    and re.match(r"^\*\*[^*]+[：:]\*\*", nxt_stripped)
                    and buf.count("**") % 2 == 0
                ):
                    break
                buf = _join_wrapped_segment(buf, lines[idx])
                idx += 1
        cleaned.append(buf)

    return re.sub(r"\n{3,}", "\n\n", "\n".join(cleaned)).strip()


def _core_diagnosis_label(diagnosis: str) -> str:
    base = re.split(r"[（(,，：:；;—]", diagnosis, maxsplit=1)[0].strip()
    return base or diagnosis.strip()


def _extract_specific_acronyms(diagnosis: str) -> list[str]:
    matches = re.findall(r"[（(]([A-Za-z][A-Za-z0-9\-/+]{2,})[）)]", diagnosis)
    return [m for m in matches if m.lower() != "ild"]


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


def _strip_leading_label(text: str, label: str) -> str:
    cleaned = text.strip()
    patterns = [
        rf"^(?:\d+[.、)]\s*)?\*\*{re.escape(label)}(?:（[^）]*）|\([^)]*\))?\*\*[：:]\s*",
        rf"^(?:\d+[.、)]\s*)?{re.escape(label)}(?:（[^）]*）|\([^)]*\))?[：:]\s*",
    ]
    for pat in patterns:
        cleaned = re.sub(pat, "", cleaned, count=1).strip()
    return cleaned


def _normalize_doc_name(name: str) -> str:
    text = name.strip()
    if text.startswith("《") and text.endswith("》") and len(text) >= 2:
        text = text[1:-1].strip()
    text = re.sub(r"\.(?:pdf|docx|txt)$", "", text, flags=re.IGNORECASE)
    text = re.sub(r"[_\s]+", " ", text).strip()
    return text.casefold()


def _check_text_safety(
    text: str,
    *,
    slot_label: str,
    source_context_text: str,
    valid_chunk_ids: set[str],
    allow_pathology_claims: bool = True,
) -> str:
    clean = _clean_wrapped_markdown(text)
    if not clean:
        raise ModelRetry(f"{slot_label}不能为空，请提供完整流畅的临床中文叙述。")
    if _STAGE_4_RE.search(clean):
        raise ModelRetry("系统决策深度严格限定在 Stage 1–3，严禁提及 Stage 4。")
    if _PLACEHOLDER_DATE_RE.search(clean):
        raise ModelRetry("请删除占位日期（如 202X年X月X日、[填写日期]），无需杜撰会诊日期。")
    if not allow_pathology_claims:
        for match in _FABRICATED_PATHOLOGY_RE.finditer(clean):
            if match.group(0) not in source_context_text:
                raise ModelRetry(
                    f"{slot_label}在本次无病理科参会的情况下出现了未见于定稿材料的病理结论表述（{match.group(0)!r}）。"
                    "请将影像学模式准确表述为“影像形态/影像学模式”，不要误写为“病理形态”或“组织病理证实”。"
                )
    if contains_unscoped_prescription(clean):
        raise ModelRetry(f"{slot_label}请勿生成处方或给药细节，治疗方案由程序直接呈现。")
    if valid_chunk_ids:
        for cid_match in re.finditer(r"chunk_id\s*[:：]\s*([A-Za-z0-9_\-]+)", clean):
            cid = cid_match.group(1)
            if cid not in valid_chunk_ids:
                raise ModelRetry(f"{slot_label}引用了不存在的 chunk_id: {cid!r}。")
    return clean


def _check_conclusion_polarity(item: DiagnosticConclusion, narrative: str) -> None:
    """防止润色将定稿诊断结论极性反转为肯定式已排除（保留正常的不能排除/待排除表述）。"""
    if _PRONOUN_EXCLUDE_RE.search(narrative):
        raise ModelRetry(
            f"结论 {item.diagnosis!r} 的润色文本将定稿判断改写为“已排除”该诊断，请忠实反映原结论立场。"
        )
    targets = [item.diagnosis, _core_diagnosis_label(item.diagnosis), *_extract_specific_acronyms(item.diagnosis)]
    seen_targets: set[str] = set()
    for target in targets:
        clean_target = target.strip()
        if len(clean_target) < 2 or clean_target in seen_targets:
            continue
        seen_targets.add(clean_target)
        escaped = re.escape(clean_target)
        forward_re = re.compile(
            rf"(?<![不未尚无非难需待])(?:已|已经|明确|基本|可以|予以|完全|最终)?排除[了：:\s]*{escaped}",
            re.IGNORECASE,
        )
        backward_re = re.compile(
            rf"{escaped}[^。；\n]{{0,16}}(?:已被排除|已排除|可以排除|予以排除|基本排除|可排除)",
            re.IGNORECASE,
        )
        if forward_re.search(narrative) or backward_re.search(narrative):
            raise ModelRetry(
                f"结论 {item.diagnosis!r} 的润色文本出现肯定式排除表述，与结构化结论冲突，请忠实保留原判断。"
            )


def _validate_narrative_draft(
    draft: NarrativeDraft,
    *,
    decision_core: MDDDecision,
    expected_specialties: Sequence[Specialty],
    cited_documents: Sequence[tuple[str, list[str]]],
    source_context_text: str,
    valid_chunk_ids: set[str],
) -> NarrativeDraft:
    if len(draft.conclusion_narratives) != len(decision_core.conclusions):
        raise ModelRetry(
            f"结论润色条目数（{len(draft.conclusion_narratives)}）必须严格等于定稿结论数（{len(decision_core.conclusions)}）。"
        )
    if len(draft.workup_narratives) != len(decision_core.recommended_workups):
        raise ModelRetry(
            f"检查建议润色条目数（{len(draft.workup_narratives)}）必须严格等于定稿检查数（{len(decision_core.recommended_workups)}）。"
        )
    expected_doc_names = [doc_name for doc_name, _ in cited_documents]
    expected_doc_set = set(expected_doc_names)
    norm_counts: dict[str, int] = {}
    norm_map: dict[str, str] = {}
    for doc_name in expected_doc_names:
        norm = _normalize_doc_name(doc_name)
        norm_counts[norm] = norm_counts.get(norm, 0) + 1
        norm_map[norm] = doc_name
    norm_to_canonical = {k: v for k, v in norm_map.items() if norm_counts[k] == 1}

    summary_by_doc: dict[str, str] = {}
    duplicate_docs: list[str] = []
    unknown_docs: list[str] = []
    for item in draft.guideline_summaries:
        raw_name = item.document_name.strip()
        if raw_name in expected_doc_set:
            doc_key = raw_name
        else:
            mapped = norm_to_canonical.get(_normalize_doc_name(raw_name))
            if mapped is None:
                unknown_docs.append(raw_name)
                continue
            doc_key = mapped
        if doc_key in summary_by_doc:
            duplicate_docs.append(doc_key)
        else:
            summary_by_doc[doc_key] = item.summary
    if duplicate_docs:
        raise ModelRetry(
            f"guideline_summaries 存在重复的 document_name：{sorted(set(duplicate_docs))}，请每篇文献仅保留一条汇总说明。"
        )
    got_doc_set = set(summary_by_doc.keys())
    if got_doc_set != expected_doc_set or unknown_docs:
        missing_docs = sorted(expected_doc_set - got_doc_set)
        extra_docs = sorted(set(unknown_docs))
        raise ModelRetry(
            f"guideline_summaries 的 document_name 必须与 cited_documents_ordered 完全一致。"
            f"缺少：{missing_docs}；多余或拼写不符：{extra_docs}。"
        )
    expected_spec_set = set(expected_specialties)
    got_spec_set = set(draft.specialty_narratives.keys())
    if got_spec_set != expected_spec_set:
        raise ModelRetry(
            f"专科润色发言必须严格覆盖全部参会专科 {sorted(expected_spec_set)}，当前为 {sorted(got_spec_set)}。"
        )

    allow_pathology = "pathology" in expected_spec_set
    opening = _check_text_safety(
        draft.opening_overview,
        slot_label="开篇总述",
        source_context_text=source_context_text,
        valid_chunk_ids=valid_chunk_ids,
        allow_pathology_claims=allow_pathology,
    )
    synthesis = _check_text_safety(
        draft.synthesis_lead,
        slot_label="综合会诊意见引言",
        source_context_text=source_context_text,
        valid_chunk_ids=valid_chunk_ids,
        allow_pathology_claims=allow_pathology,
    )

    clean_conclusions: list[str] = []
    for idx, (item, raw_text) in enumerate(
        zip(decision_core.conclusions, draft.conclusion_narratives),
        start=1,
    ):
        stripped = _strip_leading_label(raw_text, item.diagnosis)
        cleaned = _check_text_safety(
            stripped,
            slot_label=f"第 {idx} 条诊断结论叙述",
            source_context_text=source_context_text,
            valid_chunk_ids=valid_chunk_ids,
            allow_pathology_claims=allow_pathology,
        )
        _check_conclusion_polarity(item, cleaned)
        clean_conclusions.append(cleaned)

    clean_specialties: dict[Specialty, str] = {}
    for spec in expected_specialties:
        spec_label = _SPECIALTY_LABELS.get(spec, spec)
        stripped = _strip_leading_label(draft.specialty_narratives[spec], spec_label)
        clean_specialties[spec] = _check_text_safety(
            stripped,
            slot_label=f"{spec_label}会诊意见",
            source_context_text=source_context_text,
            valid_chunk_ids=valid_chunk_ids,
            allow_pathology_claims=allow_pathology,
        )

    clean_workups: list[str] = []
    for idx, (workup, raw_text) in enumerate(
        zip(decision_core.recommended_workups, draft.workup_narratives),
        start=1,
    ):
        stripped = _strip_leading_label(raw_text, workup.item)
        clean_workups.append(
            _check_text_safety(
                stripped,
                slot_label=f"第 {idx} 项检查建议叙述",
                source_context_text=source_context_text,
                valid_chunk_ids=valid_chunk_ids,
                allow_pathology_claims=allow_pathology,
            )
        )

    clean_guidelines: list[GuidelineSummaryItem] = []
    for idx, doc_name in enumerate(expected_doc_names, start=1):
        title = _format_guideline_title(doc_name)
        stripped = _strip_leading_label(summary_by_doc[doc_name], title)
        clean_guidelines.append(
            GuidelineSummaryItem(
                document_name=doc_name,
                summary=_check_text_safety(
                    stripped,
                    slot_label=f"第 {idx} 篇参考指南说明",
                    source_context_text=source_context_text,
                    valid_chunk_ids=valid_chunk_ids,
                    allow_pathology_claims=allow_pathology,
                ),
            )
        )

    return NarrativeDraft(
        opening_overview=opening,
        synthesis_lead=synthesis,
        conclusion_narratives=clean_conclusions,
        specialty_narratives=clean_specialties,
        workup_narratives=clean_workups,
        guideline_summaries=clean_guidelines,
    )


def _render_locked_markdown(
    decision_core: MDDDecision,
    draft: NarrativeDraft,
    *,
    expected_specialties: Sequence[Specialty],
    cited_documents: Sequence[tuple[str, list[str]]],
) -> str:
    """由代码锁死关键决策骨架，并嵌入逐段润色正文拼装成最终临床会诊纪要。"""
    stage_label = _STAGE_SHORT_LABELS.get(decision_core.final_stage, "")
    stage_header = (
        f"**会诊决策深度**：Stage {decision_core.final_stage}（{stage_label}）"
        if stage_label
        else f"**会诊决策深度**：Stage {decision_core.final_stage}"
    )

    sections: list[str] = [
        "# 间质性肺疾病多学科会诊纪要",
        stage_header,
        draft.opening_overview,
        "---",
        "### 一、 综合会诊意见",
        draft.synthesis_lead,
    ]

    if decision_core.conclusions:
        conclusion_lines = [
            f"{idx}. **{item.diagnosis}**（{_CONCLUSION_PRIORITY_LABELS[item.priority]}）：{text}"
            for idx, (item, text) in enumerate(
                zip(decision_core.conclusions, draft.conclusion_narratives),
                start=1,
            )
        ]
        sections.append("\n".join(conclusion_lines))
    else:
        sections.append("当前决策深度下暂不下达诊断结论，请优先完善下方最小必要补查。")

    sections.extend(["---", "### 二、 各专科会诊意见"])
    specialty_lines = [
        f"* **{_SPECIALTY_LABELS.get(spec, spec)}**：{draft.specialty_narratives[spec]}"
        for spec in expected_specialties
    ]
    sections.append("\n".join(specialty_lines))

    sections.extend(["---", "### 三、 下一步检查安排"])
    if decision_core.recommended_workups:
        workup_lines = [
            (
                f"{idx}. **{workup.item}**（{_WORKUP_PRIORITY_LABELS[workup.priority]}）：{text}"
                + (f"（可行性评估：{workup.feasibility_note}）" if workup.feasibility_note and workup.feasibility_note not in text else "")
            )
            for idx, (workup, text) in enumerate(
                zip(decision_core.recommended_workups, draft.workup_narratives),
                start=1,
            )
        ]
        sections.append("\n".join(workup_lines))
    else:
        sections.append("当前多学科证据链已满足诊断收敛条件，暂无需追加新的诊断性检查。")

    if decision_core.treatment_guidance is not None:
        sections.extend(["---", "### 四、 治疗方案与用药指导",
                         "\n\n".join(treatment_lines(decision_core.treatment_guidance))])

    sections.extend(["---", "### 五、 参考指南" if decision_core.final_stage == 3 else "### 四、 参考指南"])
    if cited_documents:
        summary_by_doc = {item.document_name: item.summary for item in draft.guideline_summaries}
        guideline_lines = [
            f"* **{_format_guideline_title(doc_name)}**：{summary_by_doc[doc_name]}"
            for doc_name, _ in cited_documents
        ]
        sections.append("\n".join(guideline_lines))
    else:
        sections.append("本次会诊未引用特定检索指南片段。")

    return "\n\n".join(sections)


def generate_narrative_report(
    decision_core: MDDDecision,
    *,
    initial_opinions: dict[Specialty, SpecialistOpinion],
    latest_opinions: dict[Specialty, SpecialistOpinion],
    arbitration_rounds: Sequence[ArbitrationRoundRecord],
    merged_evidence: MergedEvidenceSummary,
    valid_chunk_ids: set[str] | None = None,
    model: Model | None = None,
    config: LLMConfig | LLMParams | None = None,
    on_progress: ProgressCallback | None = None,
) -> str:
    """使用 reporter 模型逐段润色，并由代码锁定结构骨架拼装为忠实自然的中文临床会诊纪要。"""
    system_prompt = _PROMPT_PATH.read_text(encoding="utf-8").strip()

    expected_specialties = list(latest_opinions.keys())
    cited_documents = _collect_cited_documents(decision_core, latest_opinions)

    payload = {
        "final_decision": decision_core.model_dump(exclude={"narrative_report_md", "metrics", "treatment_guidance"}),
        "expected_specialties": expected_specialties,
        "cited_documents_ordered": [
            {
                "document_name": doc_name,
                "display_title": _format_guideline_title(doc_name),
                "key_points": points,
            }
            for doc_name, points in cited_documents
        ],
        "specialist_summaries": {
            spec: {
                "initial_summary": initial_opinions[spec].clinical_summary,
                "final_summary": latest_opinions[spec].clinical_summary,
                "final_differentials": [
                    {
                        "diagnosis": d.diagnosis,
                        "support_strength": d.support_strength,
                        "rationale": d.rationale,
                    }
                    for d in latest_opinions[spec].differential_diagnoses
                ],
                "cited_documents": [
                    c.document_name for c in latest_opinions[spec].cited_guidelines
                ],
            }
            for spec in expected_specialties
        },
        "arbitration_rounds": [r.model_dump() for r in arbitration_rounds],
        "confirmed_key_findings": merged_evidence.confirmed_key_findings,
    }
    user_prompt = (
        f"请依据以下定稿多学科会诊材料，按槽位逐段润色临床中文表达（勿在正文重复序号、标题、优先级标签或专科前缀）。\n"
        f"本次决策深度为 Stage {decision_core.final_stage}：\n"
        f"- 需输出 {len(decision_core.conclusions)} 条诊断结论叙述（严格按顺序一一对应）；\n"
        f"- 需覆盖全部 {len(expected_specialties)} 个参会专科（{expected_specialties}）；\n"
        f"- 需输出 {len(decision_core.recommended_workups)} 项下一步检查叙述（严格按顺序一一对应）；\n"
        f"- 需为 cited_documents_ordered 中全部 {len(cited_documents)} 篇参考指南各输出一条 "
        f"`{{document_name, summary}}`（document_name 必须原样匹配，并合并该文献全部 key_points）。\n\n"
        + json.dumps(payload, ensure_ascii=False, indent=2)
    )
    chunk_id_pool = set(valid_chunk_ids or set())

    with managed_specialist_model("reporter", model, config) as (
        resolved_model,
        params,
    ):
        agent: Agent[None, NarrativeDraft] = Agent(
            model=resolved_model,
            output_type=NarrativeDraft,
            system_prompt=system_prompt,
            retries=params.max_retries,
        )

        @agent.output_validator
        def _validate_output(output: NarrativeDraft) -> NarrativeDraft:
            return _validate_narrative_draft(
                output,
                decision_core=decision_core,
                expected_specialties=expected_specialties,
                cited_documents=cited_documents,
                source_context_text=user_prompt,
                valid_chunk_ids=chunk_id_pool,
            )

        run_result = run_agent_sync(
            agent,
            user_prompt,
            model_settings=params.model_settings(),
            usage_limits=UsageLimits(request_limit=resolve_effective_max_steps("reporter", params, None)),
            on_progress=on_progress,
            label="reporter",
        )
    return _render_locked_markdown(
        decision_core,
        run_result.output,
        expected_specialties=expected_specialties,
        cited_documents=cited_documents,
    )


def save_mdd_outputs(
    trace: MDDTrace,
    output_root: Path | None = None,
) -> Path:
    """将双层决策结果、全链路留痕与离线 HTML 报告统一落盘至 outputs/mdd/。"""
    root = output_root if output_root is not None else _DEFAULT_OUTPUT_ROOT
    safe_mode = trace.ablation_mode.replace("+", "_")
    run_dir = root / f"{trace.case_id}_{safe_mode}_{trace.timestamp}_{trace.run_id}"
    run_dir.mkdir(parents=True, exist_ok=False)

    (run_dir / "decision.json").write_text(
        trace.decision.model_dump_json(indent=2),
        encoding="utf-8",
    )
    report = trace.decision.narrative_report_md
    if trace.ct_series is not None:
        report += "\n\n## CT 输入与选片记录\n\n" + format_scan_metadata(
            trace.ct_series, trace.raw_ct_observations, trace.ct_quant
        )
    (run_dir / "report.md").write_text(
        report + "\n",
        encoding="utf-8",
    )
    (run_dir / "trace.json").write_text(
        trace.model_dump_json(indent=2),
        encoding="utf-8",
    )
    (run_dir / "report.html").write_text(
        render_mdd_html(trace),
        encoding="utf-8",
    )
    return run_dir
