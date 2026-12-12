"""离线自包含会诊产物 HTML 渲染器（支持临床盲评视图与科研审计视图切换）。"""

from __future__ import annotations

from collections.abc import Sequence
import html
import re

from schemas.mdd_decision import MDDTrace
from schemas.mdd_state import (
    ConflictRecord,
    DiagnosticConclusion,
    GlobalEvidenceGap,
    QueryResponseStatus,
    RecommendedWorkup,
)
from schemas.specialist_opinion import GuidelineCitation, SpecialistOpinion, Specialty
from tools.ct_metadata import format_scan_metadata
from tools.ct_quant.schema import format_quant_for_prompt
from tools.ragflow.retrieve import RetrievedChunk

_SPECIALTY_LABELS: dict[Specialty, str] = {
    "radiology": "影像科",
    "pulmonology": "呼吸科",
    "rheumatology": "风湿免疫科",
    "pathology": "病理科",
}

_STAGE_LABELS: dict[int, tuple[str, str, str]] = {
    1: ("Stage 1 · 证据不足拒诊", "stage-1", "核心证据缺失或存在根本冲突，暂不下达诊断，给出最小必要补查"),
    2: ("Stage 2 · 初步鉴别与下一步检查", "stage-2", "已建立候选鉴别方向，需补齐关键检查以完成诊断分流"),
    3: ("Stage 3 · MDD 明确诊断", "stage-3", "多学科证据已闭环，满足当前诊断充分条件"),
}

_STRENGTH_LABELS: dict[str, str] = {
    "strong": "强支持",
    "moderate": "中等支持",
    "weak": "弱支持",
}

_WORKUP_PRIORITY_LABELS: dict[str, tuple[str, str]] = {
    "essential": ("最小必要", "pill-red"),
    "targeted": ("针对性鉴别", "pill-blue"),
    "optional": ("补充参考", "pill-gray"),
}

_RESPONSE_STATUS_LABELS: dict[QueryResponseStatus, tuple[str, str]] = {
    "confirmed": ("已证实", "pill-green"),
    "excluded": ("已排除", "pill-blue"),
    "not_recorded": ("病历未见记录", "pill-amber"),
    "limited_by_exam": ("检查条件受限", "pill-gray"),
}

_BOLD_RE = re.compile(r"\*\*(.+?)\*\*")
_ITALIC_RE = re.compile(r"(?<!\*)\*(?!\*)(.+?)(?<!\*)\*(?!\*)")
_CODE_RE = re.compile(r"`([^`]+)`")


def _esc(text: object) -> str:
    return html.escape(str(text), quote=True)


def _format_inline_md(text: str) -> str:
    escaped = _esc(text)
    escaped = _CODE_RE.sub(r"<code>\1</code>", escaped)
    escaped = _BOLD_RE.sub(r"<strong>\1</strong>", escaped)
    escaped = _ITALIC_RE.sub(r"<em>\1</em>", escaped)
    return escaped


def _markdown_to_html(md_text: str) -> str:
    """将受控 Markdown 文本确定性转换为安全 HTML（零外部依赖）。"""
    lines = md_text.splitlines()
    blocks: list[str] = []
    idx = 0
    n = len(lines)

    while idx < n:
        line = lines[idx]
        stripped = line.strip()
        if not stripped:
            idx += 1
            continue

        # Horizontal rule
        if re.match(r"^(?:-{3,}|\*{3,}|_{3,})$", stripped):
            blocks.append("<hr>")
            idx += 1
            continue

        # Headings (h1-h6); consume lone '#' without stalling
        heading_match = re.match(r"^(#{1,6})(?:\s+(.*))?$", stripped)
        if heading_match:
            level = len(heading_match.group(1))
            text_part = (heading_match.group(2) or "").strip()
            if text_part:
                blocks.append(f"<h{level}>{_format_inline_md(text_part)}</h{level}>")
            idx += 1
            continue

        # Blockquote
        if stripped.startswith(">"):
            quote_lines: list[str] = []
            while idx < n and lines[idx].strip().startswith(">"):
                quote_lines.append(lines[idx].strip().lstrip(">").strip())
                idx += 1
            inner = "<br>".join(_format_inline_md(q) for q in quote_lines if q)
            blocks.append(f"<blockquote>{inner}</blockquote>")
            continue

        # Table
        if "|" in stripped and idx + 1 < n and re.match(r"^\|?[\s:\-|]+\|?$", lines[idx + 1].strip()):
            header_cells = [c.strip() for c in stripped.strip("|").split("|")]
            idx += 2
            body_rows: list[list[str]] = []
            while idx < n and "|" in lines[idx].strip() and lines[idx].strip():
                row_cells = [c.strip() for c in lines[idx].strip().strip("|").split("|")]
                body_rows.append(row_cells)
                idx += 1
            ths = "".join(f"<th>{_format_inline_md(c)}</th>" for c in header_cells)
            trs = "".join(
                "<tr>" + "".join(f"<td>{_format_inline_md(c)}</td>" for c in row) + "</tr>"
                for row in body_rows
            )
            blocks.append(f"<table><thead><tr>{ths}</tr></thead><tbody>{trs}</tbody></table>")
            continue

        # Unordered list
        if re.match(r"^[-*]\s+", stripped):
            items: list[str] = []
            while idx < n and re.match(r"^[-*]\s+", lines[idx].strip()):
                items.append(re.sub(r"^[-*]\s+", "", lines[idx].strip()))
                idx += 1
            lis = "".join(f"<li>{_format_inline_md(it)}</li>" for it in items)
            blocks.append(f"<ul>{lis}</ul>")
            continue

        # Ordered list
        if re.match(r"^\d+\.\s+", stripped):
            items = []
            while idx < n and re.match(r"^\d+\.\s+", lines[idx].strip()):
                items.append(re.sub(r"^\d+\.\s+", "", lines[idx].strip()))
                idx += 1
            lis = "".join(f"<li>{_format_inline_md(it)}</li>" for it in items)
            blocks.append(f"<ol>{lis}</ol>")
            continue

        # Paragraph (guaranteed to consume at least one line)
        para_lines: list[str] = [_format_inline_md(stripped)]
        idx += 1
        while idx < n:
            cur = lines[idx].strip()
            if (
                not cur
                or re.match(r"^(?:-{3,}|\*{3,}|_{3,})$", cur)
                or re.match(r"^#{1,6}(?:\s|$)", cur)
                or cur.startswith(">")
                or re.match(r"^[-*]\s+", cur)
                or re.match(r"^\d+\.\s+", cur)
            ):
                break
            para_lines.append(_format_inline_md(cur))
            idx += 1
        blocks.append(f"<p>{' '.join(para_lines)}</p>")

    return "\n".join(blocks)


def _build_chunk_lookup(trace: MDDTrace) -> dict[str, RetrievedChunk]:
    lookup: dict[str, RetrievedChunk] = {}
    for results in trace.retrieval_traces_by_role.values():
        for result in results:
            for chunk in result.chunks:
                lookup.setdefault(chunk.chunk_id, chunk)
    return lookup


def _build_fact_lookup(trace: MDDTrace) -> dict[str, str]:
    """汇总本例全部临床客观事实（CaseViews）与 CT 视觉观察（CT*）原文映射。"""
    lookup: dict[str, str] = {}
    views = trace.case_views
    fact_lists = [
        views.radiology_view.prior_imaging_facts,
        views.pulmonology_view.prior_imaging_facts,
        views.pulmonology_view.pulmonology_facts,
        views.pulmonology_view.shared_clinical_facts,
        views.rheumatology_view.rheumatology_facts,
        views.rheumatology_view.shared_clinical_facts,
    ]
    if views.pathology_view is not None:
        fact_lists.append(views.pathology_view.pathology_facts)
    for facts in fact_lists:
        for fact in facts:
            lookup.setdefault(fact.fact_id, fact.content)
    for obs in trace.raw_ct_observations:
        lookup.setdefault(obs.obs_id, obs.text)
    if trace.ct_quant is not None:
        lookup.setdefault(trace.ct_quant.obs_id, format_quant_for_prompt(trace.ct_quant))
    return lookup


def _render_fact_refs(
    fact_ids: Sequence[str],
    fact_lookup: dict[str, str],
) -> str:
    if not fact_ids:
        return '<span class="muted">无</span>'
    items: list[str] = []
    for fid in fact_ids:
        detail = fact_lookup.get(fid)
        if detail is not None:
            preview = detail if len(detail) <= 120 else detail[:117] + "…"
            items.append(
                "<details class=\"cite-item\">"
                f"<summary><span class=\"code-pill\">{_esc(fid)}</span> {_esc(preview)}</summary>"
                f"<pre class=\"cite-raw\">{_esc(detail)}</pre>"
                "</details>"
            )
        else:
            items.append(f'<span class="code-pill">{_esc(fid)}</span>')
    return "\n".join(items)


def _render_citations(
    citations: Sequence[GuidelineCitation],
    chunk_lookup: dict[str, RetrievedChunk],
) -> str:
    if not citations:
        return '<span class="muted">本条未附带特定指南片段引用</span>'

    parts: list[str] = []
    for cite in citations:
        chunk = chunk_lookup.get(cite.chunk_id)
        if chunk is not None:
            meta = chunk.meta
            meta_line = (
                f"{_esc(meta.evidence_level)} · {_esc(meta.region_scope)} · "
                f"{meta.publication_year}年 · 相关性 {chunk.similarity:.3f}"
            )
            body = (
                f'<div class="cite-meta">{meta_line}</div>'
                f'<div class="cite-point"><strong>采信要点：</strong>{_esc(cite.key_point)}</div>'
                f'<pre class="cite-raw">{_esc(chunk.content)}</pre>'
            )
        else:
            body = f'<div class="cite-point"><strong>采信要点：</strong>{_esc(cite.key_point)}</div>'

        parts.append(
            "<details class=\"cite-item\">"
            f"<summary><span class=\"code-pill\">{_esc(cite.chunk_id)}</span> "
            f"{_esc(cite.document_name)} — {_esc(cite.key_point)}</summary>"
            f"{body}</details>"
        )
    return "\n".join(parts)


def _render_conclusion_card(
    item: DiagnosticConclusion,
    chunk_lookup: dict[str, RetrievedChunk],
    fact_lookup: dict[str, str],
) -> str:
    is_primary = item.priority == "primary"
    priority_label = "主要结论" if is_primary else "次要观点 / 待排方向"
    priority_cls = "pill-emerald" if is_primary else "pill-indigo"
    card_cls = "card conclusion-primary" if is_primary else "card conclusion-secondary"
    strength_label = _STRENGTH_LABELS.get(item.support_strength, item.support_strength)
    specs = "、".join(_SPECIALTY_LABELS.get(s, s) for s in item.supporting_specialties) or "多学科综合"

    facts_html = ""
    if item.supporting_fact_ids:
        facts_html = (
            '<div class="subblock"><strong>支撑客观事实与影像编号：</strong>'
            f'{_render_fact_refs(item.supporting_fact_ids, fact_lookup)}</div>'
        )

    limits_html = ""
    if item.limiting_points:
        lis = "".join(f"<li>{_esc(p)}</li>" for p in item.limiting_points)
        limits_html = f'<div class="subblock"><strong>限制与待核实因素：</strong><ul>{lis}</ul></div>'

    return (
        f'<div class="{card_cls}">'
        '<div class="card-head">'
        f'<div><span class="pill {priority_cls}">{priority_label}</span> '
        f'<span class="pill pill-gray">{_esc(strength_label)}</span></div>'
        f'<div class="muted">支持专科：{_esc(specs)}</div>'
        "</div>"
        f'<h4>{_esc(item.diagnosis)}</h4>'
        f'<p>{_esc(item.rationale)}</p>'
        f"{facts_html}"
        f"{limits_html}"
        '<div class="subblock"><strong>依据指南：</strong>'
        f'{_render_citations(item.cited_guidelines, chunk_lookup)}</div>'
        "</div>"
    )


def _render_workup_card(
    item: RecommendedWorkup,
    chunk_lookup: dict[str, RetrievedChunk],
) -> str:
    p_label, p_cls = _WORKUP_PRIORITY_LABELS.get(item.priority, (item.priority, "pill-gray"))
    return (
        '<div class="card workup-card">'
        f'<div class="card-head"><span class="pill {p_cls}">{_esc(p_label)}</span></div>'
        f'<h4>{_esc(item.item)}</h4>'
        f'<p><strong>检查目的：</strong>{_esc(item.purpose)}</p>'
        f'<p><strong>对鉴别分流的预期影响：</strong>{_esc(item.expected_impact)}</p>'
        '<div class="subblock"><strong>依据指南：</strong>'
        f'{_render_citations(item.cited_guidelines, chunk_lookup)}</div>'
        "</div>"
    )


def _render_opinion_block(
    title: str,
    opinion: SpecialistOpinion,
    chunk_lookup: dict[str, RetrievedChunk],
) -> str:
    diffs_html = ""
    if opinion.differential_diagnoses:
        diff_items = []
        for cand in opinion.differential_diagnoses:
            s_label = _STRENGTH_LABELS.get(cand.support_strength, cand.support_strength)
            fids = ", ".join(cand.supporting_fact_ids) or "无"
            against = "；".join(cand.against_or_limiting_points) or "无"
            diff_items.append(
                "<li>"
                f"<strong>{_esc(cand.diagnosis)}</strong>（{_esc(s_label)}）— "
                f"{_esc(cand.rationale)}<br>"
                f"<span class=\"muted\">支持编号：{_esc(fids)} ｜ 限制因素：{_esc(against)}</span>"
                "</li>"
            )
        diffs_html = f"<h5>候选鉴别方向</h5><ul>{''.join(diff_items)}</ul>"
    else:
        diffs_html = '<p class="muted">候选鉴别列表为空（当前证据尚不足以细分方向）。</p>'

    chain_items = "".join(
        "<li>"
        f"<strong>{_esc(r.dimension)}：</strong>{_esc(r.finding)}"
        f"<br><span class=\"muted\">事实编号：{_esc(', '.join(r.supporting_fact_ids) or '无')} ｜ "
        f"引用片段：{_esc(', '.join(r.cited_chunk_ids) or '无')}</span>"
        "</li>"
        for r in opinion.reasoning_chain
    )
    gaps_items = "".join(
        "<li>"
        f"{'[待回报] ' if g.is_pending else ''}{_esc(g.item)} — {_esc(g.reason_needed)}"
        "</li>"
        for g in opinion.evidence_gaps
    )
    queries_items = "".join(
        "<li>"
        f"→ <strong>{_esc(_SPECIALTY_LABELS.get(q.target_specialty, q.target_specialty))}：</strong>"
        f"{_esc(q.question)} <span class=\"muted\">（{_esc(q.clinical_context)}）</span>"
        "</li>"
        for q in opinion.cross_specialty_queries
    )

    return (
        '<div class="opinion-box">'
        f"<h4>{_esc(title)}</h4>"
        f"<p><strong>核心摘要：</strong>{_esc(opinion.clinical_summary)}</p>"
        f"{diffs_html}"
        f"<h5>推理链</h5><ul>{chain_items or '<li class=\"muted\">无</li>'}</ul>"
        f"<h5>上报缺口</h5><ul>{gaps_items or '<li class=\"muted\">无</li>'}</ul>"
        f"<h5>跨科核查提问</h5><ul>{queries_items or '<li class=\"muted\">无</li>'}</ul>"
        f"<h5>采信指南</h5>{_render_citations(opinion.cited_guidelines, chunk_lookup)}"
        "</div>"
    )


def _render_conflicts_list(conflicts: Sequence[ConflictRecord], empty_text: str) -> str:
    if not conflicts:
        return f'<p class="muted">{_esc(empty_text)}</p>'
    rows = []
    for c in conflicts:
        specs = "、".join(_SPECIALTY_LABELS.get(s, s) for s in c.involved_specialties)
        badge = '<span class="pill pill-green">已消解</span>' if c.resolved else '<span class="pill pill-red">未消解</span>'
        note = f"<br><span class=\"muted\">说明：{_esc(c.resolution_note)}</span>" if c.resolution_note else ""
        rows.append(
            f"<li>{badge} <strong>{_esc(c.topic)}</strong>（{_esc(specs)}）：{_esc(c.summary)}{note}</li>"
        )
    return f"<ul>{''.join(rows)}</ul>"


def _render_gaps_list(gaps: Sequence[GlobalEvidenceGap], empty_text: str) -> str:
    if not gaps:
        return f'<p class="muted">{_esc(empty_text)}</p>'
    rows = []
    for g in gaps:
        specs = "、".join(_SPECIALTY_LABELS.get(s, s) for s in g.source_specialties)
        rows.append(
            f"<li><strong>{_esc(g.item)}</strong>（提出专科：{_esc(specs or '全科')}）"
            f"— {_esc(g.reason_needed)}</li>"
        )
    return f"<ul>{''.join(rows)}</ul>"


def render_mdd_html(trace: MDDTrace) -> str:
    """将完整 MDDTrace 渲染为单文件离线交互式 HTML 报告。"""
    decision = trace.decision
    stage_title, stage_cls, stage_desc = _STAGE_LABELS[decision.final_stage]
    chunk_lookup = _build_chunk_lookup(trace)
    fact_lookup = _build_fact_lookup(trace)

    conclusions_html = (
        "".join(_render_conclusion_card(c, chunk_lookup, fact_lookup) for c in decision.conclusions)
        if decision.conclusions
        else '<p class="muted">当前决策深度下未确立候选诊断结论，请优先完成下方最小必要补查。</p>'
    )
    workups_html = (
        "".join(_render_workup_card(w, chunk_lookup) for w in decision.recommended_workups)
        if decision.recommended_workups
        else '<p class="muted">当前证据已满足收敛条件，无必需追加的诊断性检查。</p>'
    )

    narrative_html = _markdown_to_html(decision.narrative_report_md)

    # Specialist tabs
    tab_buttons: list[str] = []
    tab_panels: list[str] = []
    for idx, spec in enumerate(trace.metrics.active_specialties):
        label = _SPECIALTY_LABELS.get(spec, spec)
        init_op = trace.initial_opinions[spec]
        final_op = trace.latest_opinions[spec]
        changed = init_op != final_op
        recheck_count = trace.metrics.recheck_calls_by_specialty.get(spec, 0)
        badge = f"（已复核 {recheck_count} 次）" if recheck_count > 0 else "（仅初评）"
        active_cls = " active" if idx == 0 else ""
        tab_buttons.append(
            f'<button type="button" class="tab-btn{active_cls}" data-tab="spec-{_esc(spec)}">'
            f"{_esc(label)} <span class=\"muted\">{_esc(badge)}</span></button>"
        )
        if changed or recheck_count > 0:
            content = (
                '<div class="two-col">'
                + _render_opinion_block("初评意见", init_op, chunk_lookup)
                + _render_opinion_block("复核更新后意见", final_op, chunk_lookup)
                + "</div>"
            )
        else:
            content = _render_opinion_block("专科评估意见（讨论后无变更）", final_op, chunk_lookup)
        tab_panels.append(
            f'<div id="spec-{_esc(spec)}" class="tab-panel{active_cls}">{content}</div>'
        )

    # Arbitration rounds
    rounds_html_parts: list[str] = []
    for rnd in trace.arbitration_rounds:
        consensus_lis = "".join(f"<li>{_esc(p)}</li>" for p in rnd.consensus_points)
        conflict_lis = "".join(f"<li>{_esc(p)}</li>" for p in rnd.identified_conflicts)
        auto_lis = "".join(f"<li>{_esc(p)}</li>" for p in rnd.auto_resolved_queries)

        resp_by_qid = {r.query_id: r for r in rnd.responses}
        qa_rows: list[str] = []
        for q in rnd.dispatched_queries:
            target_label = _SPECIALTY_LABELS.get(q.target_specialty, q.target_specialty)
            src_labels = "、".join(_SPECIALTY_LABELS.get(s, s) for s in q.source_specialties) or "主持人"
            resp = resp_by_qid.get(q.query_id)
            if resp is not None:
                st_label, st_cls = _RESPONSE_STATUS_LABELS[resp.status]
                resp_html = (
                    f'<div class="qa-resp"><span class="pill {st_cls}">{_esc(st_label)}</span> '
                    f"{_esc(resp.answer)}"
                    f'<div class="muted">证据编号：{_esc(", ".join(resp.supporting_fact_ids) or "无")} ｜ '
                    f'指南引用：{_esc(", ".join(resp.cited_chunk_ids) or "无")}</div></div>'
                )
            else:
                resp_html = '<div class="muted">未执行复核回复（已达轮次上限或跳过）</div>'

            ctx_html = (
                f'<div class="muted">附带客观线索：{_esc(q.objective_context)}</div>'
                if q.objective_context
                else ""
            )
            qa_rows.append(
                '<div class="qa-item">'
                f'<div class="qa-q"><span class="code-pill">{_esc(q.query_id)}</span> '
                f"<strong>{_esc(src_labels)} → {_esc(target_label)}：</strong>{_esc(q.question)}</div>"
                f"{ctx_html}{resp_html}</div>"
            )

        rounds_html_parts.append(
            '<div class="card round-card">'
            f'<h4>Round {rnd.round_index} 仲裁记录</h4>'
            f'<p class="muted">{_esc(rnd.chair_notes)}</p>'
            f'<div class="grid-3">'
            f'<div><strong>已对齐共识</strong><ul>{consensus_lis or "<li class=muted>无</li>"}</ul></div>'
            f'<div><strong>识别分歧</strong><ul>{conflict_lis or "<li class=muted>无</li>"}</ul></div>'
            f'<div><strong>共享板当场解答</strong><ul>{auto_lis or "<li class=muted>无</li>"}</ul></div>'
            "</div>"
            f'<div class="subblock"><strong>定向核查与答复</strong>{"".join(qa_rows) or "<p class=muted>本轮无需派发定向核查。</p>"}</div>'
            "</div>"
        )
    rounds_html = "".join(rounds_html_parts) or '<p class="muted">本次运行未产生讨论记录。</p>'

    # False gaps & conflicts
    false_gap_rows = "".join(
        "<tr>"
        f"<td>{_esc(_SPECIALTY_LABELS.get(fg.original_specialty, fg.original_specialty))}</td>"
        f"<td>{_esc(fg.item)}</td>"
        f"<td>{_esc(_SPECIALTY_LABELS.get(fg.resolved_by_specialty, fg.resolved_by_specialty))}</td>"
        f"<td>{_esc(fg.evidence_summary)}</td>"
        "</tr>"
        for fg in decision.resolved_false_gaps
    )
    false_gaps_table = (
        "<table><thead><tr><th>原上报专科</th><th>原上报缺口</th><th>核销专科</th><th>已查明依据</th></tr></thead>"
        f"<tbody>{false_gap_rows}</tbody></table>"
        if false_gap_rows
        else '<p class="muted">本次无需要跨科核销的局部假缺失。</p>'
    )

    confirmed_lis = "".join(
        f"<li>{_esc(item)}</li>" for item in trace.merged_evidence.confirmed_key_findings
    )

    # Audit section (hidden in blind mode)
    metrics = trace.metrics
    ct_obs_html = (
        "".join(
            f'<details class="cite-item"><summary><span class="code-pill">{_esc(rec.obs_id)}</span> '
            f"[{_esc(rec.kind)}] {_esc(rec.prompt[:120])}</summary>"
            f'<pre class="cite-raw">{_esc(rec.text)}</pre></details>'
            for rec in trace.raw_ct_observations
        )
        or '<p class="muted">本次无胸部 CT 原始视觉观察记录。</p>'
    )
    ct_series_html = (
        '<pre class="cite-raw">'
        + _esc(format_scan_metadata(trace.ct_series, trace.raw_ct_observations, trace.ct_quant))
        + "</pre>"
    )
    ct_quant_html = (
        f'<details class="cite-item"><summary><span class="code-pill">{_esc(trace.ct_quant.obs_id)}</span> '
        "3D CT 全分辨率定量测量清单</summary>"
        f'<pre class="cite-raw">{_esc(format_quant_for_prompt(trace.ct_quant))}</pre></details>'
        if trace.ct_quant is not None
        else '<p class="muted">本次无 3D CT 定量测量记录。</p>'
    )

    rag_trace_html_parts: list[str] = []
    for role, results in trace.retrieval_traces_by_role.items():
        inner = []
        for r_idx, res in enumerate(results, start=1):
            chunks_block = "".join(
                f"<div class=\"subblock\"><strong>[{_esc(c.chunk_id)}] {_esc(c.document_name)}</strong> "
                f"(相关性 {c.similarity:.3f})<pre class=\"cite-raw\">{_esc(c.content)}</pre></div>"
                for c in res.chunks
            )
            inner.append(
                f'<details class="cite-item"><summary>#{r_idx} [{_esc(res.applied_stage)}] '
                f"{_esc(res.query)}（命中 {len(res.chunks)} 条）</summary>"
                f"{f'<p class=muted>{_esc(res.note)}</p>' if res.note else ''}"
                f"{chunks_block or '<p class=muted>无召回片段</p>'}</details>"
            )
        rag_trace_html_parts.append(
            f"<div class=\"subblock\"><h5>角色：{_esc(role)}（{len(results)} 次检索）</h5>"
            f"{''.join(inner) or '<p class=muted>未发起检索</p>'}</div>"
        )

    llm_rows = "".join(
        "<tr>"
        f"<td>{_esc(role)}</td>"
        f"<td>{_esc(meta.get('model', ''))}</td>"
        f"<td>{_esc(meta.get('reasoning_effort') or meta.get('temperature') or '-')}</td>"
        f"<td>{_esc(meta.get('max_tokens', '-'))}</td>"
        f"<td>{_esc(meta.get('max_steps', '-'))}</td>"
        "</tr>"
        for role, meta in trace.llm_metadata.items()
    )

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>ILD-MDD 会诊产物报告 · {_esc(trace.case_id)}</title>
<style>
  :root {{
    --bg: #f5f7fa;
    --surface: #ffffff;
    --border: #e2e8f0;
    --text: #1e293b;
    --muted: #64748b;
    --primary: #0f766e;
    --blue: #1d4ed8;
    --amber: #b45309;
    --red: #b91c1c;
    --emerald: #047857;
    --indigo: #4338ca;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    padding: 24px;
    font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", "Microsoft YaHei", "Segoe UI", sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.65;
  }}
  .container {{ max-width: 1180px; margin: 0 auto; }}
  .header {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 20px 24px;
    margin-bottom: 20px;
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 16px;
  }}
  .header h1 {{ margin: 0 0 6px 0; font-size: 22px; }}
  .meta-row {{ color: var(--muted); font-size: 13px; display: flex; flex-wrap: wrap; gap: 14px; }}
  .mode-btn {{
    border: 1px solid var(--primary);
    background: var(--surface);
    color: var(--primary);
    padding: 8px 14px;
    border-radius: 8px;
    font-size: 13px;
    font-weight: 600;
    cursor: pointer;
  }}
  .mode-btn:hover {{ background: #f0fdfa; }}
  body.blind-mode .audit-only {{ display: none !important; }}
  .stage-banner {{
    border-radius: 12px;
    padding: 18px 22px;
    margin-bottom: 20px;
    border-left: 6px solid;
    background: var(--surface);
    border-top: 1px solid var(--border);
    border-right: 1px solid var(--border);
    border-bottom: 1px solid var(--border);
  }}
  .stage-1 {{ border-left-color: var(--red); }}
  .stage-2 {{ border-left-color: var(--blue); }}
  .stage-3 {{ border-left-color: var(--emerald); }}
  .stage-title {{ font-size: 18px; font-weight: 700; margin-bottom: 6px; }}
  .section {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 20px 24px;
    margin-bottom: 20px;
  }}
  .section h2 {{
    margin: 0 0 14px 0;
    font-size: 17px;
    border-bottom: 1px solid var(--border);
    padding-bottom: 8px;
  }}
  .card {{
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 16px;
    margin-bottom: 14px;
    background: #fcfdff;
  }}
  .conclusion-primary {{ border-left: 4px solid var(--emerald); }}
  .conclusion-secondary {{ border-left: 4px solid var(--indigo); }}
  .workup-card {{ border-left: 4px solid var(--blue); }}
  .card-head {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 8px;
    margin-bottom: 8px;
  }}
  .card h4 {{ margin: 4px 0 8px 0; font-size: 16px; }}
  .pill {{
    display: inline-block;
    padding: 2px 9px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 600;
  }}
  .pill-emerald {{ background: #d1fae5; color: #065f46; }}
  .pill-indigo {{ background: #e0e7ff; color: #3730a3; }}
  .pill-blue {{ background: #dbeafe; color: #1e40af; }}
  .pill-red {{ background: #fee2e2; color: #991b1b; }}
  .pill-amber {{ background: #fef3c7; color: #92400e; }}
  .pill-green {{ background: #dcfce7; color: #166534; }}
  .pill-gray {{ background: #f1f5f9; color: #475569; }}
  .code-pill {{
    display: inline-block;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 12px;
    background: #f1f5f9;
    padding: 1px 6px;
    border-radius: 4px;
  }}
  .muted {{ color: var(--muted); font-size: 13px; }}
  .subblock {{ margin-top: 10px; }}
  .cite-item {{
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 8px 12px;
    margin-top: 6px;
    background: #ffffff;
  }}
  .cite-item summary {{ cursor: pointer; font-size: 13px; font-weight: 500; }}
  .cite-meta {{ font-size: 12px; color: var(--muted); margin-top: 8px; }}
  .cite-point {{ font-size: 13px; margin-top: 6px; }}
  .cite-raw {{
    margin: 8px 0 0 0;
    padding: 10px;
    background: #f8fafc;
    border: 1px solid var(--border);
    border-radius: 6px;
    white-space: pre-wrap;
    word-break: break-word;
    font-size: 12px;
    max-height: 280px;
    overflow-y: auto;
  }}
  .tabs {{ display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 14px; }}
  .tab-btn {{
    padding: 8px 14px;
    border: 1px solid var(--border);
    border-radius: 8px;
    background: #f8fafc;
    cursor: pointer;
    font-size: 14px;
    font-weight: 600;
  }}
  .tab-btn.active {{ background: #f0fdfa; border-color: var(--primary); color: var(--primary); }}
  .tab-panel {{ display: none; }}
  .tab-panel.active {{ display: block; }}
  .two-col {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(360px, 1fr)); gap: 16px; }}
  .grid-3 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 14px; }}
  .opinion-box {{
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 14px 16px;
    background: #fcfdff;
  }}
  .opinion-box h4 {{ margin-top: 0; }}
  .opinion-box h5 {{ margin: 12px 0 6px 0; font-size: 14px; }}
  .qa-item {{
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px 12px;
    margin-top: 8px;
    background: #ffffff;
  }}
  .qa-resp {{ margin-top: 6px; }}
  table {{ width: 100%; border-collapse: collapse; margin-top: 8px; font-size: 13px; }}
  th, td {{ border: 1px solid var(--border); padding: 8px 10px; text-align: left; vertical-align: top; }}
  th {{ background: #f8fafc; font-weight: 600; }}
  blockquote {{
    margin: 10px 0;
    padding: 8px 14px;
    border-left: 4px solid var(--primary);
    background: #f8fafc;
  }}
  .narrative-body {{
    font-size: 15px;
    line-height: 1.85;
    color: #0f172a;
  }}
  .narrative-body h1, .narrative-body h2, .narrative-body h3 {{
    margin: 16px 0 8px 0;
    color: #0f766e;
  }}
  .narrative-body h1 {{ font-size: 19px; }}
  .narrative-body h2 {{ font-size: 17px; border-bottom: 1px dashed var(--border); padding-bottom: 4px; }}
  .narrative-body h3 {{ font-size: 15px; }}
  .narrative-body p {{ margin: 8px 0; }}
  .narrative-body ul, .narrative-body ol {{ margin: 8px 0; padding-left: 22px; }}
  .metrics-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
    gap: 10px;
    margin-bottom: 14px;
  }}
  .metric-card {{
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px 12px;
    background: #f8fafc;
  }}
  .metric-val {{ font-size: 20px; font-weight: 700; color: var(--primary); }}
  .metric-label {{ font-size: 12px; color: var(--muted); }}
</style>
</head>
<body>
<div class="container">
  <div class="header">
    <div>
      <h1>ILD-MDD 多学科会诊产物报告</h1>
      <div class="meta-row">
        <span><strong>病例编号：</strong>{_esc(trace.case_id)}</span>
        <span><strong>参会专科：</strong>{_esc("、".join(_SPECIALTY_LABELS.get(s, s) for s in metrics.active_specialties))}</span>
        <span><strong>胸部 HRCT：</strong>{"已提供" if metrics.has_hrct else "缺失"}</span>
        <span class="audit-only"><strong>消融模式：</strong><span class="code-pill">{_esc(trace.ablation_mode)}</span></span>
        <span class="audit-only"><strong>运行编号：</strong><span class="code-pill">{_esc(trace.run_id)}</span></span>
        <span class="audit-only"><strong>时间戳：</strong>{_esc(trace.timestamp)}</span>
      </div>
    </div>
    <div>
      <button type="button" id="toggleBlindBtn" class="mode-btn">切换至临床盲评视图</button>
    </div>
  </div>

  <div class="stage-banner {stage_cls}">
    <div class="stage-title">{_esc(stage_title)}</div>
    <div class="muted">{_esc(stage_desc)}</div>
    <p style="margin: 10px 0 8px 0;"><strong>决策深度依据：</strong>{_esc(decision.stage_rationale)}</p>
    <div><strong>深度裁决参考指南：</strong>{_render_citations(decision.stage_cited_guidelines, chunk_lookup)}</div>
  </div>

  <div class="section">
    <h2>一、临床会诊纪要</h2>
    <div class="narrative-body">{narrative_html}</div>
  </div>

  <div class="section">
    <h2>二、结构化主次结论、检查建议与指南原文溯源</h2>
    <h3>诊断结论与主次观点</h3>
    {conclusions_html}
    <h3 style="margin-top: 18px;">下一步检查与补查建议</h3>
    {workups_html}
  </div>

  <div class="section">
    <h2>三、各专科评估意见（初评与复核对照）</h2>
    <div class="tabs">{"".join(tab_buttons)}</div>
    {"".join(tab_panels)}
  </div>

  <div class="section">
    <h2>四、多学科讨论与定向核查记录</h2>
    {rounds_html}
  </div>

  <div class="section">
    <h2>五、全局证据合并、假缺失核销与分歧状态</h2>
    <h3>已确认核心客观发现</h3>
    <ul>{confirmed_lis or '<li class="muted">无</li>'}</ul>
    <h3>已核销的局部假缺失</h3>
    {false_gaps_table}
    <div class="two-col" style="margin-top: 14px;">
      <div>
        <h3>在途待回报项目</h3>
        {_render_gaps_list(decision.pending_gaps, "无在途待回报项目")}
      </div>
      <div>
        <h3>全局真实缺失清单</h3>
        {_render_gaps_list(decision.true_gaps, "无全局真实缺失")}
      </div>
    </div>
    <div class="two-col" style="margin-top: 14px;">
      <div>
        <h3>已消解跨科分歧</h3>
        {_render_conflicts_list(decision.resolved_conflicts, "无已消解分歧记录")}
      </div>
      <div>
        <h3>未消解保留分歧</h3>
        {_render_conflicts_list(decision.unresolved_conflicts, "无未消解分歧")}
      </div>
    </div>
  </div>

  <div class="section audit-only">
    <h2>六、科研评测指标与全链路审计留痕</h2>
    <div class="metrics-grid">
      <div class="metric-card"><div class="metric-val">{metrics.arbitration_rounds_used}</div><div class="metric-label">讨论仲裁轮次</div></div>
      <div class="metric-card"><div class="metric-val">{sum(metrics.recheck_calls_by_specialty.values())}</div><div class="metric-label">专科复核总次数</div></div>
      <div class="metric-card"><div class="metric-val">{metrics.ct_probes_pass1} / {metrics.ct_probes_pass2}</div><div class="metric-label">CT 追问（Pass 1 / Pass 2）</div></div>
      <div class="metric-card"><div class="metric-val">{sum(metrics.rag_calls_by_role.values())}</div><div class="metric-label">指南检索总次数</div></div>
      <div class="metric-card"><div class="metric-val">{metrics.unique_guidelines_cited}</div><div class="metric-label">去重采信指南片段数</div></div>
      <div class="metric-card"><div class="metric-val">{metrics.conflicts_resolved} / {metrics.conflicts_identified}</div><div class="metric-label">分歧消解 / 识别数</div></div>
      <div class="metric-card"><div class="metric-val">{metrics.false_gaps_resolved}</div><div class="metric-label">假缺失核销数</div></div>
      <div class="metric-card"><div class="metric-val">{metrics.total_elapsed_seconds:.1f}s</div><div class="metric-label">总耗时</div></div>
    </div>

    <details class="cite-item">
      <summary>节点耗时与角色模型配置</summary>
      <p class="muted">节点耗时：{_esc(metrics.elapsed_seconds_by_node)}</p>
      <table>
        <thead><tr><th>角色</th><th>模型</th><th>推理/采样</th><th>Max Tokens</th><th>Max Steps</th></tr></thead>
        <tbody>{llm_rows}</tbody>
      </table>
    </details>

    <details class="cite-item">
      <summary>胸部 CT 序列信息、定量测量与原始视觉观察（{len(trace.raw_ct_observations)} 条视觉观察）</summary>
      {ct_series_html}
      {ct_quant_html}
      {ct_obs_html}
    </details>

    <details class="cite-item">
      <summary>各角色完整 RAG 指南检索召回原文</summary>
      {"".join(rag_trace_html_parts) or '<p class="muted">无检索记录</p>'}
    </details>
  </div>
</div>

<script>
(function() {{
  var btn = document.getElementById('toggleBlindBtn');
  btn.addEventListener('click', function() {{
    var blind = document.body.classList.toggle('blind-mode');
    btn.textContent = blind ? '切换至科研审计视图' : '切换至临床盲评视图';
  }});
  var tabBtns = document.querySelectorAll('.tab-btn');
  var tabPanels = document.querySelectorAll('.tab-panel');
  tabBtns.forEach(function(b) {{
    b.addEventListener('click', function() {{
      var target = b.getAttribute('data-tab');
      tabBtns.forEach(function(x) {{ x.classList.remove('active'); }});
      tabPanels.forEach(function(p) {{ p.classList.remove('active'); }});
      b.classList.add('active');
      var panel = document.getElementById(target);
      if (panel) panel.classList.add('active');
    }});
  }});
}})();
</script>
</body>
</html>
"""
