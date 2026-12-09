"""叙述性临床会诊纪要生成（防漂移校验）与产物落盘。"""

from __future__ import annotations

from collections.abc import Sequence
import json
from pathlib import Path
import re

from pydantic_ai import Agent, ModelRetry
from pydantic_ai.models import Model

from agents.specialist_runtime import resolve_specialist_model
from configs.llm_config import LLMConfig, LLMParams
from mdd_orchestrator.html_renderer import render_mdd_html
from schemas.mdd_decision import MDDDecision, MDDTrace
from schemas.mdd_state import (
    ArbitrationRoundRecord,
    DiagnosticConclusion,
    MergedEvidenceSummary,
)
from schemas.specialist_opinion import SpecialistOpinion, Specialty

_REPO_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_OUTPUT_ROOT = _REPO_ROOT / "outputs" / "mdd"
_PROMPT_PATH = Path(__file__).resolve().parent / "prompts" / "narrative_report.md"

_TREATMENT_RECOMMENDATION_RE = re.compile(
    r"(?:建议|拟予|推荐|给予|启动|开始|调整|处方)[^。\n]{0,20}"
    r"(?:口服|静脉|泼尼松|甲泼尼龙|糖皮质激素|免疫抑制剂|吡非尼酮|尼达尼布|"
    r"环磷酰胺|硫唑嘌呤|吗替麦考酚酯|他克莫司|利妥昔单抗|抗纤维化药物|治疗方案)",
    re.IGNORECASE,
)
_DOSAGE_RE = re.compile(r"\b\d+(?:\.\d+)?\s*(?:mg/d|mg/kg|qd|bid|tid)\b", re.IGNORECASE)
_STAGE_4_RE = re.compile(r"Stage\s*4\b", re.IGNORECASE)
_PLACEHOLDER_DATE_RE = re.compile(r"(?:202X|20XX|XXXX)\s*年|\[填写日期\]", re.IGNORECASE)
_HEADING_PREFIX_ONLY_RE = re.compile(r"^#{1,6}(?:\s+[一二三四五六七八九十\d]+[、.．])?$")
_LIST_ITEM_RE = re.compile(r"^\s*(?:[-*+]|\d+[.、)])\s+")
_HR_RE = re.compile(r"^(?:-{3,}|\*{3,}|_{3,})$")
_BARE_MARKER_RE = re.compile(r"^(?:#{1,6}|\*{1,2}|[-*+]|\d+\.)$")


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


def _normalize_clinical_text(text: str) -> str:
    collapsed = re.sub(r"\s+", "", text).lower()
    return collapsed.replace("间质性肺疾病", "间质性肺病")


def _core_diagnosis_label(diagnosis: str) -> str:
    base = re.split(r"[（(,，：:；;—]", diagnosis, maxsplit=1)[0].strip()
    return base or diagnosis.strip()


def _extract_specific_acronyms(diagnosis: str) -> list[str]:
    matches = re.findall(r"[（(]([A-Za-z][A-Za-z0-9\-/+]{2,})[）)]", diagnosis)
    return [m.lower() for m in matches if m.lower() != "ild"]


def _is_conclusion_covered(
    diagnosis: str,
    *,
    normalized_report: str,
    lowered_report: str,
) -> bool:
    norm_full = _normalize_clinical_text(diagnosis)
    norm_core = _normalize_clinical_text(_core_diagnosis_label(diagnosis))
    if norm_full in normalized_report or norm_core in normalized_report:
        return True
    return any(acronym in lowered_report for acronym in _extract_specific_acronyms(diagnosis))


def _validate_narrative_report(
    report_md: str,
    *,
    final_stage: int,
    conclusions: Sequence[DiagnosticConclusion],
    source_context_text: str,
    valid_chunk_ids: set[str],
) -> str:
    clean = _clean_wrapped_markdown(report_md)
    if len(clean) < 80:
        raise ModelRetry("会诊纪要内容过短，请完整撰写包含结论、依据、过程与缺口的临床 Markdown 纪要。")

    if _STAGE_4_RE.search(clean):
        raise ModelRetry("系统决策深度严格限定在 Stage 1–3，严禁提及 Stage 4 或治疗方案。")

    if _PLACEHOLDER_DATE_RE.search(clean):
        raise ModelRetry("请删除占位日期（如 202X年X月X日、[填写日期]），无需杜撰会诊日期。")

    if not re.search(rf"Stage\s*{final_stage}\b", clean, re.IGNORECASE):
        raise ModelRetry(
            f"会诊纪要必须明确标示最终决策深度为 Stage {final_stage}，不得省略或改写。"
        )

    lowered = clean.lower()
    normalized = _normalize_clinical_text(clean)
    missing_diagnoses = [
        item.diagnosis
        for item in conclusions
        if not _is_conclusion_covered(
            item.diagnosis,
            normalized_report=normalized,
            lowered_report=lowered,
        )
    ]
    if missing_diagnoses:
        raise ModelRetry(
            f"会诊纪要遗漏了结构化结论中的以下观点：{missing_diagnoses}。"
            "请原样保留上述诊断名称（含括号内缩写），完整呈现全部主次结论。"
        )

    for match in _TREATMENT_RECOMMENDATION_RE.finditer(clean):
        if match.group(0) not in source_context_text:
            raise ModelRetry(
                f"会诊纪要越界出现了治疗或处方建议（{match.group(0)!r}）。"
                "本系统仅覆盖诊断评估与进一步检查建议，请删除所有治疗处方建议。"
            )

    for match in _DOSAGE_RE.finditer(clean):
        if match.group(0) not in source_context_text:
            raise ModelRetry(
                f"会诊纪要出现了未在既往病史记录中出现过的给药剂量（{match.group(0)!r}），请移除。"
            )

    if valid_chunk_ids:
        for cid_match in re.finditer(r"chunk_id\s*[:：]\s*([A-Za-z0-9_\-]+)", clean):
            cid = cid_match.group(1)
            if cid not in valid_chunk_ids:
                raise ModelRetry(f"会诊纪要引用了不存在的 chunk_id: {cid!r}。")

    return clean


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
) -> str:
    """使用 reporter 模型将定稿决策渲染为忠实、自然的中文临床会诊纪要。"""
    resolved_model, params = resolve_specialist_model("reporter", model, config)
    system_prompt = _PROMPT_PATH.read_text(encoding="utf-8").strip()

    payload = {
        "final_decision": decision_core.model_dump(exclude={"narrative_report_md"}),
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
            for spec in latest_opinions
        },
        "arbitration_rounds": [r.model_dump() for r in arbitration_rounds],
        "confirmed_key_findings": merged_evidence.confirmed_key_findings,
    }
    conclusion_names = [c.diagnosis for c in decision_core.conclusions]
    names_hint = (
        f"并在流畅自然的临床段落中准确涵盖以下核心观点名称：{json.dumps(conclusion_names, ensure_ascii=False)}；\n"
        if conclusion_names
        else ""
    )
    user_prompt = (
        f"请依据以下定稿多学科会诊材料，在不遗漏任何结论、专科具体发现、逐项检查建议（含目的与预期分流影响）及参考指南的前提下，"
        f"进行自然流畅的临床中文语言润色并输出《间质性肺疾病多学科会诊纪要》（Markdown）。\n"
        f"请在文中明确标示本次决策深度为 Stage {decision_core.final_stage}，"
        f"定稿共含 {len(decision_core.conclusions)} 条主次结论与 {len(decision_core.recommended_workups)} 项下一步检查建议，"
        f"请严格按主次分点逐条一一对应列出（不合并、不删减条目），"
        f"{names_hint}"
        + json.dumps(payload, ensure_ascii=False, indent=2)
    )
    chunk_id_pool = set(valid_chunk_ids or set())

    agent: Agent[None, str] = Agent(
        model=resolved_model,
        output_type=str,
        system_prompt=system_prompt,
        retries=params.max_retries,
    )

    @agent.output_validator
    def _validate_output(output: str) -> str:
        return _validate_narrative_report(
            output,
            final_stage=decision_core.final_stage,
            conclusions=decision_core.conclusions,
            source_context_text=user_prompt,
            valid_chunk_ids=chunk_id_pool,
        )

    run_result = agent.run_sync(
        user_prompt,
        model_settings=params.model_settings(),
    )
    return _clean_wrapped_markdown(run_result.output)


def save_mdd_outputs(
    trace: MDDTrace,
    output_root: Path | None = None,
) -> Path:
    """将双层决策结果、全链路留痕与离线 HTML 报告统一落盘至 outputs/mdd/。"""
    root = output_root if output_root is not None else _DEFAULT_OUTPUT_ROOT
    safe_mode = trace.ablation_mode.replace("+", "_")
    run_dir = root / f"{trace.case_id}_{safe_mode}_{trace.timestamp}"
    run_dir.mkdir(parents=True, exist_ok=True)

    (run_dir / "decision.json").write_text(
        trace.decision.model_dump_json(indent=2),
        encoding="utf-8",
    )
    (run_dir / "report.md").write_text(
        trace.decision.narrative_report_md + "\n",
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
