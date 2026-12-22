"""临床会诊纪要撰写（gemini-4-neon 按锁定骨架润色、折叠指南渲染）与产物落盘。"""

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
    MergedEvidenceSummary,
    WorkupPriority,
)
from schemas.specialist_opinion import SpecialistOpinion, Specialty
from tools.ct_metadata import format_scan_metadata

_REPO_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_OUTPUT_ROOT = _REPO_ROOT / "outputs" / "mdd"
_PROMPT_PATH = Path(__file__).resolve().parent / "prompts" / "narrative_report.md"

_STAGE_4_RE = re.compile(r"Stage\s*4\b", re.IGNORECASE)
_PLACEHOLDER_DATE_RE = re.compile(r"(?:202X|20XX|XXXX)\s*年|\[填写日期\]", re.IGNORECASE)
_LIST_ITEM_RE = re.compile(r"^\s*(?:[-*+]|\d+[.、)])\s+")
_HR_RE = re.compile(r"^(?:-{3,}|\*{3,}|_{3,})$")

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


class NarrativeDraft(BaseModel):
    """由 reporter 模型按锁定骨架槽位逐段撰写的结构化临床文本（不含指南长摘要与治疗剂量）。"""

    model_config = ConfigDict(extra="forbid")

    opening_overview: str = Field(
        description="会诊开篇总述（1 段流畅中文，交代患者核心病情、参会专科与本次总体定性）。"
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
        description="键为参会专科英文标识、值为该专科会诊发言正文（不含专科名称前缀）。",
    )
    workup_narratives: list[str] = Field(
        default_factory=list,
        description="与定稿检查建议顺序和数量一一对应的临床叙述正文列表（不含序号、项目名与优先级前缀，自然融入可行性与安全前提，避免另起重复括号）。",
    )


def _clean_single_paragraph(text: str) -> str:
    """将意外硬断行整理为紧凑自然的单段中文临床文本。"""
    lines = [line.strip() for line in text.replace("\r\n", "\n").splitlines() if line.strip()]
    if not lines:
        return ""
    out = lines[0]
    for nxt in lines[1:]:
        if _HR_RE.match(nxt) or _LIST_ITEM_RE.match(nxt):
            out = f"{out} {nxt}"
            continue
        last_ch = out[-1]
        first_ch = nxt[0]
        if last_ch.isascii() and last_ch.isalnum() and first_ch.isascii() and first_ch.isalnum():
            out = f"{out} {nxt}"
        else:
            out = f"{out}{nxt}"
    return re.sub(r"[ \t]{2,}", " ", out).strip()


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


def _check_text_safety(
    text: str,
    *,
    slot_label: str,
    valid_chunk_ids: set[str],
) -> str:
    clean = _clean_single_paragraph(text)
    if not clean:
        raise ModelRetry(f"{slot_label}不能为空，请提供完整流畅的临床中文叙述。")
    if _STAGE_4_RE.search(clean):
        raise ModelRetry("系统决策深度严格限定在 Stage 1–3，严禁提及 Stage 4。")
    if _PLACEHOLDER_DATE_RE.search(clean):
        raise ModelRetry("请删除占位日期（如 202X年X月X日、[填写日期]），无需杜撰会诊日期。")
    if valid_chunk_ids:
        for cid_match in re.finditer(r"chunk_id\s*[:：]\s*([A-Za-z0-9_\-]+)", clean):
            cid = cid_match.group(1)
            if cid not in valid_chunk_ids:
                raise ModelRetry(f"{slot_label}引用了不存在的 chunk_id: {cid!r}。")
    return clean


def _validate_narrative_draft(
    draft: NarrativeDraft,
    *,
    decision_core: MDDDecision,
    expected_specialties: Sequence[Specialty],
    valid_chunk_ids: set[str],
) -> NarrativeDraft:
    if len(draft.conclusion_narratives) != len(decision_core.conclusions):
        raise ModelRetry(
            f"结论叙述条目数（{len(draft.conclusion_narratives)}）必须严格等于定稿结论数（{len(decision_core.conclusions)}）。"
        )
    if len(draft.workup_narratives) != len(decision_core.recommended_workups):
        raise ModelRetry(
            f"检查建议叙述条目数（{len(draft.workup_narratives)}）必须严格等于定稿检查数（{len(decision_core.recommended_workups)}）。"
        )
    expected_spec_set = set(expected_specialties)
    got_spec_set = set(draft.specialty_narratives.keys())
    if got_spec_set != expected_spec_set:
        raise ModelRetry(
            f"专科发言必须严格覆盖全部参会专科 {sorted(expected_spec_set)}，当前为 {sorted(got_spec_set)}。"
        )

    opening = _check_text_safety(
        draft.opening_overview,
        slot_label="开篇总述",
        valid_chunk_ids=valid_chunk_ids,
    )
    synthesis = _check_text_safety(
        draft.synthesis_lead,
        slot_label="综合会诊意见引言",
        valid_chunk_ids=valid_chunk_ids,
    )

    clean_conclusions = [
        _check_text_safety(
            _strip_leading_label(raw_text, item.diagnosis),
            slot_label=f"第 {idx} 条诊断结论叙述",
            valid_chunk_ids=valid_chunk_ids,
        )
        for idx, (item, raw_text) in enumerate(
            zip(decision_core.conclusions, draft.conclusion_narratives),
            start=1,
        )
    ]

    clean_specialties: dict[Specialty, str] = {}
    for spec in expected_specialties:
        spec_label = _SPECIALTY_LABELS.get(spec, spec)
        clean_specialties[spec] = _check_text_safety(
            _strip_leading_label(draft.specialty_narratives[spec], spec_label),
            slot_label=f"{spec_label}会诊意见",
            valid_chunk_ids=valid_chunk_ids,
        )

    clean_workups = [
        _check_text_safety(
            _strip_leading_label(raw_text, workup.item),
            slot_label=f"第 {idx} 项检查建议叙述",
            valid_chunk_ids=valid_chunk_ids,
        )
        for idx, (workup, raw_text) in enumerate(
            zip(decision_core.recommended_workups, draft.workup_narratives),
            start=1,
        )
    ]

    return NarrativeDraft(
        opening_overview=opening,
        synthesis_lead=synthesis,
        conclusion_narratives=clean_conclusions,
        specialty_narratives=clean_specialties,
        workup_narratives=clean_workups,
    )


def _render_collapsible_guidelines(
    cited_documents: Sequence[tuple[str, list[str]]],
) -> str:
    """将去重指南渲染为突出文献名称、默认折叠展开分点要点的 Markdown 块。"""
    if not cited_documents:
        return "本次会诊未引用特定检索指南片段。"
    blocks: list[str] = []
    for doc_name, points in cited_documents:
        title = _format_guideline_title(doc_name)
        if points:
            summary_line = f"<summary><strong>{title}</strong>（引用 {len(points)} 条要点）</summary>"
            bullets = "\n".join(f"- {pt}" for pt in points)
            blocks.append(f"<details>\n{summary_line}\n\n{bullets}\n\n</details>")
        else:
            summary_line = f"<summary><strong>{title}</strong></summary>"
            blocks.append(f"<details>\n{summary_line}\n\n- 参见原文检索片段。\n\n</details>")
    return "\n\n".join(blocks)


def _render_locked_markdown(
    decision_core: MDDDecision,
    draft: NarrativeDraft,
    *,
    expected_specialties: Sequence[Specialty],
    cited_documents: Sequence[tuple[str, list[str]]],
) -> str:
    """按经典临床会诊纪要骨架锁定标题与顺序，并嵌入润色正文与折叠指南清单。"""
    stage_label = _STAGE_SHORT_LABELS.get(decision_core.final_stage, "")
    stage_header = (
        f"**会诊决策深度**：Stage {decision_core.final_stage}（{stage_label}）"
        if stage_label
        else f"**会诊决策深度**：Stage {decision_core.final_stage}"
    )
    active_labels = "、".join(_SPECIALTY_LABELS.get(spec, spec) for spec in expected_specialties) or "无"

    sections: list[str] = [
        "# 间质性肺疾病多学科会诊纪要",
        f"**病例编号**：{decision_core.case_id} ｜ **参会专科**：{active_labels}",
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
            f"{idx}. **{workup.item}**（{_WORKUP_PRIORITY_LABELS[workup.priority]}）：{text}"
            for idx, (workup, text) in enumerate(
                zip(decision_core.recommended_workups, draft.workup_narratives),
                start=1,
            )
        ]
        sections.append("\n".join(workup_lines))
    else:
        sections.append("当前多学科证据链已满足诊断收敛条件，暂无需追加新的诊断性检查。")

    has_treatment = decision_core.treatment_guidance is not None
    if decision_core.treatment_guidance is not None:
        sections.extend([
            "---",
            "### 四、 治疗方案与用药指导",
            "\n\n".join(treatment_lines(decision_core.treatment_guidance)),
        ])

    sections.extend([
        "---",
        "### 五、 参考指南" if has_treatment else "### 四、 参考指南",
        _render_collapsible_guidelines(cited_documents),
    ])

    return "\n\n".join(sections)


def generate_narrative_report(
    decision_core: MDDDecision,
    *,
    initial_opinions: dict[Specialty, SpecialistOpinion],
    latest_opinions: dict[Specialty, SpecialistOpinion],
    arbitration_rounds: Sequence[ArbitrationRoundRecord] = (),
    merged_evidence: MergedEvidenceSummary | None = None,
    valid_chunk_ids: set[str] | None = None,
    model: Model | None = None,
    config: LLMConfig | LLMParams | None = None,
    on_progress: ProgressCallback | None = None,
) -> str:
    """使用 reporter 模型（默认 gemini-4-neon）按经典锁定骨架撰写中文临床会诊纪要。"""
    system_prompt = _PROMPT_PATH.read_text(encoding="utf-8").strip()

    expected_specialties = list(latest_opinions.keys())
    cited_documents = _collect_cited_documents(decision_core, latest_opinions)

    payload = {
        "final_decision": decision_core.model_dump(
            exclude={"narrative_report_md", "metrics", "treatment_guidance"}
        ),
        "expected_specialties": expected_specialties,
        "specialist_summaries": {
            spec: {
                "initial_summary": initial_opinions[spec].clinical_summary if spec in initial_opinions else "",
                "final_summary": latest_opinions[spec].clinical_summary,
                "final_differentials": [
                    {
                        "diagnosis": d.diagnosis,
                        "support_strength": d.support_strength,
                        "rationale": d.rationale,
                    }
                    for d in latest_opinions[spec].differential_diagnoses
                ],
            }
            for spec in expected_specialties
        },
        "arbitration_rounds": [
            {
                "round_index": r.round_index,
                "round_source": r.round_source,
                "consensus_points": r.consensus_points,
                "identified_conflicts": r.identified_conflicts,
                "chair_notes": r.chair_notes,
            }
            for r in arbitration_rounds
        ],
        "confirmed_key_findings": (
            merged_evidence.confirmed_key_findings if merged_evidence is not None else []
        ),
    }
    user_prompt = (
        f"请依据以下定稿多学科会诊材料，按槽位逐段撰写流畅自然的中文临床会诊纪要（勿在正文重复序号、标题、优先级标签或专科前缀，勿重复搬运可行性括号，勿写治疗剂量与指南长摘要）。\n"
        f"本次决策深度为 Stage {decision_core.final_stage}：\n"
        f"- 需输出 {len(decision_core.conclusions)} 条诊断结论叙述（严格按顺序一一对应）；\n"
        f"- 需覆盖全部 {len(expected_specialties)} 个参会专科（{expected_specialties}）；\n"
        f"- 需输出 {len(decision_core.recommended_workups)} 项下一步检查叙述（严格按顺序一一对应，自然融入各自 feasibility_note 可行性与安全前提）。\n\n"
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
                valid_chunk_ids=chunk_id_pool,
            )

        run_result = run_agent_sync(
            agent,
            user_prompt,
            model_settings=params.model_settings(),
            usage_limits=UsageLimits(
                request_limit=resolve_effective_max_steps("reporter", params, None)
            ),
            on_progress=on_progress,
            label="reporter",
        )
    return _render_locked_markdown(
        decision_core,
        run_result.output,
        expected_specialties=expected_specialties,
        cited_documents=cited_documents,
    )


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
