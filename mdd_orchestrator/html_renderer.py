"""离线自包含会诊产物 HTML 渲染器（支持临床盲评视图与科研审计视图切换）。"""

from __future__ import annotations

import base64
from collections.abc import Sequence
import html
from pathlib import Path
import re

from agents.radiology_agent.reading_sheet import format_reading_markdown
from mdd_orchestrator.treatment import treatment_lines
from schemas.belief import Expected
from schemas.deliberation import ActualShift, RecordedDisposition
from schemas.mdd_decision import MDDTrace
from schemas.process_review import Disagreement, ProcessReview, references
from schemas.mdd_state import (
    ConflictRecord,
    DiagnosticConclusion,
    EstablishedPhenotype,
    GlobalEvidenceGap,
    QueryResponseStatus,
    RecommendedWorkup,
    TreatmentGuidance,
    WorkupCategory,
)
from schemas.specialist_opinion import GuidelineCitation, SpecialistOpinion, Specialty
from tools.ct_metadata import format_scan_metadata
from tools.ct_quant.schema import (
    CTQuantRecord,
    format_quant_for_prompt,
    vessel_discrepancy_warning,
)
from tools.ragflow.retrieve import RetrievedChunk

_SPECIALTY_LABELS: dict[Specialty, str] = {
    "radiology": "影像科",
    "pulmonology": "呼吸科",
    "rheumatology": "风湿免疫科",
    "pathology": "病理科",
}

_STAGE_LABELS: dict[int, tuple[str, str, str]] = {
    1: ("Stage 1 · 材料不足需补查", "stage-1", "病因方向仍待明确，保留已有肺部判断并安排必要补查"),
    2: ("Stage 2 · 初步判断与下一步检查", "stage-2", "已建立初步判断与鉴别方向，需按可行性与优先级补齐下一步关键检查"),
    3: ("Stage 3 · 明确诊断与完整治疗方案", "stage-3", "多学科证据已支持明确诊断，同步给出完整治疗方案"),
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

_WORKUP_CATEGORY_LABELS: dict[WorkupCategory, tuple[str, str]] = {
    "diagnostic": ("诊断鉴别与分流", "pill-indigo"),
    "safety_baseline": ("安全基线与合并症评估", "pill-amber"),
    "auxiliary_followup": ("辅助评估与暂缓项", "pill-gray"),
}

_WORKUP_CATEGORY_ORDER: tuple[WorkupCategory, ...] = (
    "diagnostic",
    "safety_baseline",
    "auxiliary_followup",
)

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


def _ids(items: Sequence[str]) -> str:
    return _esc("、".join(items) or "无")


def _render_consensus(trace: MDDTrace) -> str:
    audit = trace.consensus
    if not audit:
        return ""
    rows = ["<h3>B · 先看观察，再合并署名意见</h3>"]
    first = audit.preliminary
    if first:
        position = {"preferred": "暂列首选", "unranked": "尚未排序", "insufficient": "病因依据不足"}
        outcome = {"retain": "维持", "revise": "修订", "open": "保留疑问"}
        rows.append(
            '<div class="grid-3"><div class="opinion-box">'
            f"<h4>独立判断 · {position[first.position]}</h4>"
            + (f"<p>{_esc(first.leading)}</p>" if first.leading else "")
            + (f"<p>竞争解释　{_esc(first.alternative)}</p>" if first.alternative else "")
            + f"<p>{_esc(first.reason)}</p>"
            f'<p class="muted">依据　{_ids(first.basis)}<br>反证与限制　{_ids(first.counterevidence)}</p></div>'
        )
        merged = trace.merged_evidence.working_diagnosis
        primary = [c.diagnosis for c in trace.decision.conclusions if c.priority == "primary"]
        for title, comparison, names in (
            ("合并", trace.merge_comparison, [merged.diagnosis] if merged else []),
            ("终判", trace.decision_comparison, primary),
        ):
            if comparison:
                rows.append(
                    f'<div class="opinion-box"><h4>{title} · {outcome[comparison.outcome]}</h4>'
                    f"<p>{_ids(names) if names else '未列主要诊断'}</p><p>{_esc(comparison.reason)}</p></div>"
                )
        rows.append("</div>")
    else:
        rows.append(f"<p>跳过独立判断　{_esc(audit.skipped)}</p>")
    projection = audit.projection
    rows.append(
        f'<details class="cite-item"><summary>首次综合的观察及来源（{len(audit.sources)} 项）</summary>'
        f"<p>基本资料　{_esc(projection.anchors.age or '年龄不详')}　{_esc(projection.anchors.sex or '性别不详')}</p>"
        f"<p>无序鉴别范围　{_ids(projection.options)}</p>"
        '<p class="muted">原始编号、引用科室和支持或反对方向仅供追溯，未送入首次综合。多科引用不代表独立佐证。</p>'
    )
    for key, source in audit.sources.items():
        who = f"仅{_SPECIALTY_LABELS[source.unique_to]}引用" if source.unique_to else "多科引用"
        rows.append(
            f"<h4>{_esc(key)} · {_ids(source.facts)}　{who}</h4>"
            f'<div class="cite-raw">{_esc(projection.observations[key])}</div>'
            f'<p class="muted">引用　{_ids(source.references)}<br>支持的候选　{_ids(source.supporting)}'
            f"　反对的候选　{_ids(source.opposing)}</p>"
        )
    for fid, reason in audit.unprojected.items():
        rows.append(f"<p>未送入首次综合　{_esc(fid)}　{_esc(reason)}</p>")
    return "".join(rows) + "</details>"


_SHIFT_LABELS = {
    "stable": "维持", "stronger": "增强", "weaker": "减弱", "unknown": "未明确",
    "gain": "相对上升", "lose": "相对下降", "reassess": "需重评",
    "unchanged": "维持", "proceed": "推进", "restrict": "限制", "redirect": "改道", "wait": "等待",
}


def _shift_row(title: str, shift: Expected | ActualShift, reason: str, deviations: Sequence[str] = ()) -> str:
    axes = {"strength": "支持度", "relation": "相对次序", "action": "行动"}
    cells = "".join(f"<td>{_SHIFT_LABELS[getattr(shift, key)]}</td>" for key in axes)
    changed = ""
    if deviations:
        changed = f'<br><span class="pill pill-amber">偏离预期　{_ids([axes.get(k, k) for k in deviations])}</span>'
    return f'<tr><th scope="row">{title}</th>{cells}<td>{_esc(reason)}{changed}</td></tr>'


def _render_belief(trace: MDDTrace) -> str:
    audit = trace.belief
    if not audit:
        return ""
    timing = {"prospective": "常规核查派发前记录", "masked_replay": "遮蔽回执后回放，非前瞻记录"}
    relation = {"ahead": "领先", "behind": "居后", "equal": "明确并列", "unstated": "未明说"}
    paths = {"unchanged": "保留", "reinforce": "加强", "weaken": "减弱", "withdraw": "撤去",
             "limit": "限定", "review": "待核实", "duplicate": "重复"}
    branches = {"confirmed": "确认", "excluded": "否定", "uncertain": "无法核实",
                "review": "按原文重评", "duplicate": "重复答复"}
    change = {"maintain": "维持", "qualify": "限定", "revise": "修订", "withdraw": "撤回", "defer": "暂缓"}
    rows = [
        "<h3>C · 条件预期与实际判断更新</h3>",
        f"<p>{timing[trace.forecast_timing]}　{len(audit.forecasts)} 轮　"
        f"{len(audit.updates)} 项依赖中 {len(audit.impacted())} 项进入重评</p>",
        f'<p class="muted">{_esc(audit.stop_reason)}</p>',
    ]
    for name, indexes in audit.action_groups.items():
        rows.append(f"<p>同一行动　{_esc(name)}　{_ids([f'u{i}' for i in indexes])}</p>")
    for event, reason in audit.skipped.items():
        rows.append(f"<p>未建立新依赖　{_esc(event)}　{_esc(reason)}</p>")
    revision = trace.revision
    for i, u in enumerate(audit.updates):
        target = f"{_SPECIALTY_LABELS[u.role]} · {_esc(u.target)}"
        status = "进入重评" if u.route else "未触发重评"
        prior = f"相对{_esc(u.alternative)}{relation[u.prior_relation]}" if u.alternative else "未列对照"
        signature = "本轮原科有新署名" if u.signature_changed else "本轮原科无新署名"
        rows.append(
            f'<details class="cite-item"><summary>u{i}　{target}　{branches[u.branch]} · {status}</summary>'
            f'<p class="muted">{_esc(u.event)}　{_esc(u.claim)}　{signature}</p>'
            f"<p>原前提　{_esc(u.premise)}　关联依据　{_ids(u.linked_facts)}</p>"
        )
        event = revision.events[u.event]
        rows.append(
            f"<p>核查问题　{_esc(event.question or u.event)}</p>"
            f"<p>实际回执 · {_RESPONSE_STATUS_LABELS[u.answer_status][0]}　{_esc(event.content)}　"
            f"{_ids(u.response_facts)}</p>"
            f'<p class="muted">条件推算 · 本条依据{paths[u.effect]}　剩余支持　{_ids(u.remaining_support)}'
            f"　剩余反证　{_ids(u.remaining_opposition)}。原始记录保留。</p>"
            '<div style="overflow-x:auto"><table><thead><tr><th>判断时点</th><th>支持度</th>'
            '<th>相对次序</th><th>行动</th><th>理由及影响</th></tr></thead><tbody>'
            f'<tr><th scope="row">核查前</th><td>{_STRENGTH_LABELS[u.prior_strength]}</td><td>{prior}</td>'
            f'<td>{_esc(u.action or "无")}</td><td>{_esc(u.premise)}</td></tr>'
        )
        label = "按回执处理" if u.branch in ("review", "duplicate") else "适用的预期"
        rows.append(_shift_row(label, u.expected, u.expected.reason))
        for title, changes in (("合并", revision.merge), ("终判", revision.decision)):
            for c in changes:
                if (c.event, c.claim) == (u.event, u.claim) and isinstance(c, RecordedDisposition):
                    rows.append(_shift_row(f"{title} · {change[c.change]}", c.shift, f"{c.reason}　{c.action}", c.deviations))
        rows.append("</tbody></table></div></details>")
    return "".join(rows)


def _render_process_review(review: ProcessReview) -> str:
    if not review.dissent and not review.reconsideration:
        return ""
    relation = {"ahead": "领先", "behind": "居后", "equal": "明确并列", "unstated": "未明说"}
    strength = {"stable": "不变", "stronger": "增强", "weaker": "减弱", "unclear": "不明"}
    bearing = {"relative": "相对依据", "shared": "共同表现", "action_only": "仅限行动",
               "correction": "纠正误读", "unclear": "不明"}
    phase = {"current": "署名或答复", "before": "复议前", "event": "转交给", "after": "复议后"}
    rows = ["<h3>合并前核查与主持人回应</h3>"]
    for name, task in (("专科分歧", review.dissent), ("复议变化", review.reconsideration)):
        if task:
            rows.append(f"<p>{name}　{_esc(task.limits)}</p>")
    for key, item in review.points().items():
        if isinstance(item, Disagreement):
            rows.append(f"<h4>{key} · {_esc(item.question)}</h4>")
            for ref, basis in ((item.left, item.left_basis), (item.right, item.right_basis)):
                rows.append(f"<p>核查者概括 · {_SPECIALTY_LABELS[review.passages[ref].role]}　{_esc(basis)}</p>")
        else:
            rows.append(f"<h4>{key} · {_SPECIALTY_LABELS[item.role]}　{_esc(item.target)}</h4>")
            rows.append(f"<p>核查者判断　{relation[item.prior_relation]} → {relation[item.later_relation]}"
                        f"　单项支持{strength[item.strength]}　材料作用 · {bearing[item.bearing]}</p>"
                        f"<p>{_esc(item.reasoning)}</p>")
        for ref in references(item):
            passage = review.passages[ref]
            rows.append(f"<details><summary>{phase[passage.phase]} · {_SPECIALTY_LABELS[passage.role]}"
                        f"　{_esc(ref)}</summary><p>{_esc(passage.text)}</p></details>")
        for label, responses in (("合并", review.merge), ("终判", review.decision)):
            response = next(r for r in responses if r.point == key)
            rows.append(f"<p><strong>{label}</strong>　{_esc(response.basis)}</p>"
                        f"<p>对判断和行动的影响　{_esc(response.consequence)}</p>")
    return "".join(rows)


def _render_deliberation(trace: MDDTrace) -> str:
    sections = []
    if trace.replayed_from:
        sections.append("<p>复用已脱敏的常规讨论。模型用量和耗时仅计讨论结束之后，影像、复核与检索记录含复用内容。</p>")
    if trace.protocol == "deliberation-11":
        sections.extend((_render_belief(trace), _render_consensus(trace)))
    if trace.process_review:
        sections.append(_render_process_review(trace.process_review))
    if trace.decision_review:
        review = trace.decision_review
        sections.append("<h3>共同初稿与终判复审</h3>")
        sections.append(f"<p>初稿决策深度 {_esc(review.draft.final_stage)}　{_esc(review.draft.stage_rationale)}</p>")
        for i, d in enumerate(review.draft.conclusions, 1):
            sections.append(f"<p>D{i}　{_esc(d.diagnosis)}　{_esc(d.rationale)}</p>")
        for i, w in enumerate(review.draft.recommended_workups, 1):
            sections.append(f"<p>W{i}　{_esc(w.item)}　{_esc(w.expected_impact)}　{_esc(w.feasibility_note)}</p>")
        for name, task in (("集体判断", review.attribution), ("依据与行动", review.update)):
            if task:
                sections.append(f"<p>{name}　{_esc(task.limits)}</p>")
        replies = {a.point: a for a in review.answers}
        for code, row in review.points().items():
            sections.append(f"<h4>{code} · {_esc(row.target)}　{_esc(row.proposition)}</h4>")
            sections.append(f"<p>{_esc(row.status)}　{_esc(row.appraisal)}　{_esc(row.test)}</p>")
            for key in row.sources:
                sections.append(f"<p>{_esc(key)}　{_esc(review.sources[key])}</p>")
            reply = replies[code]
            sections.append(f"<p>终判　{_esc(reply.outcome)}　{_esc(reply.reason)}</p>")
    if trace.revision:
        audit = trace.revision
        sections.append(f"<h3>判断更新与复议</h3><p>{_esc(audit.plan.stop_reason)}</p>")
        if audit.fresh_review:
            probe = audit.fresh_review
            sections.append(f"<h4>撤去依据后的独立核对</h4><p>{_esc(probe.limits)}</p>")
            for test in probe.withdrawals:
                sections.append(
                    f"<p>{_esc(test.review_id)}　{_esc(test.target)}　{_esc(test.residual)}　"
                    f"{_esc('、'.join(test.grounds))}　{_esc(test.implication)}</p>"
                )
            if probe.forecast:
                pair = probe.forecast
                sections.append(f"<p>假设分流　{_esc(pair.question)}　{_esc(pair.favor_one)}　"
                                f"{_esc(pair.favor_other)}　{_esc(pair.inconclusive)}</p>")
        if audit.impact_audit:
            if audit.impact_audit.no_fork_reason:
                sections.append(f"<p>未作条件分流　{_esc(audit.impact_audit.no_fork_reason)}</p>")
            for n, branch in enumerate(audit.impact_audit.branches, 1):
                if branch:
                    sections.append(f"<p>安排 {n} 的条件　{_esc(branch.describe())}</p>")
        for check in audit.checks:
            sections.append(f"<details><summary>复议前提核对　{_esc(check.query_id)}</summary>")
            if check.concern is None:
                sections.append("<p>未提出可由两处原文定位的疑点。</p>")
            else:
                issue = check.concern
                sections.append(
                    f"<p>复议原话　{_esc(issue.statement)}</p><p>原始依据　{_esc(issue.source)}</p>"
                    f"<p>待核对　{_esc(issue.reason)}</p>"
                )
                for stage, resolutions in (("合并", audit.merge_resolutions), ("终判", audit.decision_resolutions)):
                    for result in resolutions:
                        if result.review_id == check.query_id:
                            status = result.finding
                            if result.overall is not None:
                                status = f"局部 {result.finding}　整体 {result.overall}　行动 {result.action_effect}"
                            sections.append(f"<p>{stage}　{_esc(status)}　{_esc(result.impact)}</p>")
            sections.append("</details>")
        for dep in audit.plan.dependencies:
            event = audit.events[dep.event]
            sections.append(
                f"<details><summary>{_esc(dep.event)} · {_esc(dep.claim)} · {_esc(dep.action)}</summary>"
                f"<p>原判断　{_esc(audit.claims[dep.claim])}</p>"
                f"<p>事件　{_esc(event.status or event.kind)}　{_esc(event.content)}</p>"
                f"<p>影响　{_esc(dep.reason)}　{_esc(dep.consequence)}</p>"
            )
            for title, changes in (("合并", audit.merge), ("终判", audit.decision)):
                for change in changes:
                    if (change.event, change.claim) == (dep.event, dep.claim):
                        sections.append(f"<p>{title}　{_esc(change.change)}　{_esc(change.reason)}　{_esc(change.action)}</p>")
            sections.append("</details>")
    if trace.integration:
        audit = trace.integration
        sections.append("<h3>专科意见与证据归属</h3>")
        if audit.scopes:
            sections.append("<details><summary>分科表态与原句</summary>")
            for key, claim in audit.scopes.items():
                sections.append(f"<p>{_esc(key)}　{_esc(claim.candidate_id)}　{_esc(claim.level)}　{_esc(claim.target)}　"
                                f"{_esc(claim.stance)}　{_esc(claim.passage)}　{_esc(claim.quote)}</p>")
            sections.append("</details>")
        merged = trace.merged_evidence
        for title, conclusions, uses in (
            ("合并", [c for c in (merged.established_phenotype, merged.working_diagnosis) if c], audit.merge),
            ("终判", [c for c in trace.decision.conclusions if c.priority != "phenotype"], audit.decision),
        ):
            for conclusion, use in zip(conclusions, uses, strict=True):
                sections.append(f"<details><summary>{title}　{_esc(conclusion.diagnosis)}</summary><p>{_esc(use.interpretation)}</p>")
                if use.scope_ids is not None:
                    sections.append(f"<p>同层引用　{_esc('、'.join(use.scope_ids) or '无')}</p>")
                    for key in use.scope_ids:
                        row = audit.scopes[key]
                        sections.append(f"<p>{_esc(row.candidate_id)} 内的 {_esc(row.level)}　"
                                        f"{_esc(row.target)}　{_esc(row.stance)}　{_esc(row.quote)}</p>")
                if use.proposition:
                    sections.append(f"<p>核对的主张　{_esc(use.proposition)}</p>")
                    for position in use.positions if use.scope_ids is None else []:
                        sections.append(
                            f"<p>表态原话　{_esc(position.candidate_id)}　{_esc(position.stance)}　"
                            f"{_esc(position.quote)}</p>"
                        )
                if use.same_claim is not None and use.scope_ids is None:
                    matches = []
                    for key in use.same_claim:
                        entry = audit.evidence.statements[key]
                        matches.append(f"{key}　{entry.candidate}（{entry.status}）")
                    sections.append(
                        "<p>主持人判为同一命题的末次候选（d 后数字为本科表内次序，括号为原支持度）　"
                        f"{_esc('、'.join(matches) or '未匹配到同一命题')}</p>"
                    )
                if use.links:
                    sections.append(f"<p>事实与原陈述　{_esc('、'.join(use.links))}</p>")
                for ref in use.reinterpretations:
                    sections.append(f"<p>重新解释　{_esc(ref.source)}　{_esc(ref.fact)}　{_esc(ref.reason)}</p>")
                for label, entries in (("依据", use.sources), ("保留意见", use.reservations)):
                    for key in entries:
                        item = audit.evidence.statements[key]
                        sections.append(
                            f"<p>{label}　{_esc(key)}　{_esc(item.candidate or '')}　{_esc(item.text)}"
                            f"　{_esc('、'.join(item.qualifications))}　{_esc('、'.join(item.facts))}</p>"
                        )
                sections.append("</details>")
    return "".join(sections)


def _format_inline_md(text: str) -> str:
    escaped = _esc(text)
    escaped = _CODE_RE.sub(r"<code>\1</code>", escaped)
    escaped = _BOLD_RE.sub(r"<strong>\1</strong>", escaped)
    escaped = _ITALIC_RE.sub(r"<em>\1</em>", escaped)
    return escaped


def _parse_details_summary(raw_summary_inner: str) -> str:
    """安全解析受控 <summary> 内联内容，仅允许 <strong>...</strong> 标签，其余全部 HTML 转义。"""
    parts: list[str] = []
    pos = 0
    for match in re.finditer(r"<strong>(.*?)</strong>", raw_summary_inner, flags=re.IGNORECASE | re.DOTALL):
        if match.start() > pos:
            parts.append(_esc(raw_summary_inner[pos:match.start()]))
        parts.append(f"<strong>{_esc(match.group(1))}</strong>")
        pos = match.end()
    if pos < len(raw_summary_inner):
        parts.append(_esc(raw_summary_inner[pos:]))
    return "".join(parts)


def _markdown_to_html(md_text: str) -> str:
    """将受控 Markdown 文本确定性转换为安全 HTML（支持多行/嵌套列表与受控折叠 <details> 块，零外部依赖）。"""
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

        # Controlled collapsible <details> block (e.g., reference guidelines)
        if re.match(r"^<details(?:\s+[^>]*)?>$", stripped, flags=re.IGNORECASE):
            idx += 1
            summary_html = ""
            inner_lines: list[str] = []
            while idx < n:
                cur_strip = lines[idx].strip()
                if re.match(r"^</details>$", cur_strip, flags=re.IGNORECASE):
                    idx += 1
                    break
                summary_match = re.match(
                    r"^<summary>(.*?)</summary>$", cur_strip, flags=re.IGNORECASE
                )
                if summary_match and not summary_html:
                    summary_html = _parse_details_summary(summary_match.group(1))
                else:
                    inner_lines.append(lines[idx])
                idx += 1
            inner_html = _markdown_to_html("\n".join(inner_lines))
            blocks.append(
                f'<details class="cite-item"><summary>{summary_html or "详情"}</summary>{inner_html}</details>'
            )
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

        # Unordered or ordered list (supports multi-line indented continuation & nested sub-lists)
        is_ul = bool(re.match(r"^[-*]\s+", stripped))
        is_ol = bool(re.match(r"^\d+\.\s+", stripped))
        if is_ul or is_ol:
            item_pat = r"^[-*]\s+" if is_ul else r"^\d+\.\s+"
            tag = "ul" if is_ul else "ol"
            lis: list[str] = []
            while idx < n:
                cur_line = lines[idx]
                cur_stripped = cur_line.strip()
                if not cur_stripped:
                    break
                cur_indent = len(cur_line) - len(cur_line.lstrip(" "))
                if cur_indent > 0 or not re.match(item_pat, cur_stripped):
                    break
                head = re.sub(item_pat, "", cur_stripped)
                idx += 1
                sub_paras: list[str] = []
                sub_bullets: list[str] = []
                while idx < n:
                    nxt = lines[idx]
                    nxt_stripped = nxt.strip()
                    if not nxt_stripped:
                        break
                    nxt_indent = len(nxt) - len(nxt.lstrip(" "))
                    if nxt_indent >= 2:
                        if re.match(r"^[-*]\s+", nxt_stripped):
                            sub_bullets.append(
                                f"<li>{_format_inline_md(re.sub(r'^[-*]\s+', '', nxt_stripped))}</li>"
                            )
                        else:
                            sub_paras.append(_format_inline_md(nxt_stripped))
                        idx += 1
                    else:
                        break
                li_inner = _format_inline_md(head)
                if sub_paras:
                    li_inner += "".join(f"<p>{p}</p>" for p in sub_paras)
                if sub_bullets:
                    li_inner += f"<ul>{''.join(sub_bullets)}</ul>"
                lis.append(f"<li>{li_inner}</li>")
            blocks.append(f"<{tag}>{''.join(lis)}</{tag}>")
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
                or re.match(r"^<details(?:\s+[^>]*)?>$", cur, flags=re.IGNORECASE)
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
        views.pulmonology_view.clinical_facts,
        views.rheumatology_view.clinical_facts,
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
    item: DiagnosticConclusion | EstablishedPhenotype,
    chunk_lookup: dict[str, RetrievedChunk],
    fact_lookup: dict[str, str],
) -> str:
    is_primary = item.priority == "primary"
    priority_label = {"primary": "主要结论", "secondary": "次要观点 / 待排方向", "phenotype": "已确认的肺部病变"}[item.priority]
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
        f'<div class="muted">依据提供科室：{_esc(specs)}</div>'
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
    c_label, c_cls = _WORKUP_CATEGORY_LABELS.get(item.category, (item.category, "pill-gray"))
    if item.urgent:
        p_label = "优先处理 · " + p_label
    feasibility_html = (
        f'<p><strong>可行性与安全评估：</strong>{_esc(item.feasibility_note)}</p>'
        if item.feasibility_note
        else ""
    )
    return (
        '<div class="card workup-card">'
        f'<div class="card-head"><div><span class="pill {p_cls}">{_esc(p_label)}</span> '
        f'<span class="pill {c_cls}">{_esc(c_label)}</span></div></div>'
        f'<h4>{_esc(item.item)}</h4>'
        f'<p><strong>检查目的：</strong>{_esc(item.purpose)}</p>'
        f'<p><strong>对鉴别分流的预期影响：</strong>{_esc(item.expected_impact)}</p>'
        f"{feasibility_html}"
        '<div class="subblock"><strong>依据指南：</strong>'
        f'{_render_citations(item.cited_guidelines, chunk_lookup)}</div>'
        "</div>"
    )


def _render_workups_by_category(
    workups: Sequence[RecommendedWorkup],
    chunk_lookup: dict[str, RetrievedChunk],
) -> str:
    if not workups:
        return '<p class="muted">当前证据已满足收敛条件，无必需追加的诊断性检查。</p>'
    blocks: list[str] = []
    for cat in _WORKUP_CATEGORY_ORDER:
        items = [w for w in workups if w.category == cat]
        if not items:
            continue
        c_label, _ = _WORKUP_CATEGORY_LABELS[cat]
        cards = "".join(_render_workup_card(w, chunk_lookup) for w in items)
        blocks.append(f'<h4 style="margin: 14px 0 8px 0;">{_esc(c_label)}</h4>{cards}')
    return "".join(blocks)


def _render_treatment_guidance(
    guidance: TreatmentGuidance | None,
    chunk_lookup: dict[str, RetrievedChunk],
) -> str:
    if guidance is None:
        return ""
    return (
        '<h3 style="margin-top: 18px;">治疗方案与用药指导（Stage 3）</h3>'
        '<div class="card">'
        + "".join(f"<p>{_esc(line)}</p>" for line in treatment_lines(guidance, audit=True))
        + '<div class="subblock"><strong>依据指南：</strong>'
        f'{_render_citations(guidance.cited_guidelines, chunk_lookup)}</div>'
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
            opposing = ", ".join(cand.opposing_fact_ids) or "无"
            against = "；".join(cand.against_or_limiting_points) or "无"
            diff_items.append(
                "<li>"
                f"<strong>{_esc(cand.diagnosis)}</strong>（{_esc(s_label)}）— "
                f"{_esc(cand.rationale)}<br>"
                f"<span class=\"muted\">支持编号：{_esc(fids)} ｜ 反证编号：{_esc(opposing)} ｜ 限制因素：{_esc(against)}</span>"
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
        for r in opinion.objective_findings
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
        f"<h5>客观发现</h5><ul>{chain_items or '<li class=\"muted\">无</li>'}</ul>"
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
        if c.current_impact:
            note += f'<br><span class="muted">当时的影响　{_esc(c.current_impact)}</span>'
        kind = "核心" if c.is_core else "非核心"
        rows.append(
            f"<li>{badge} <strong>{_esc(c.conflict_id)} · {kind} · {_esc(c.topic)}</strong>（{_esc(specs)}）：{_esc(c.summary)}{note}</li>"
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


def _encode_png_data_uri(path_str: str | None) -> str | None:
    """将本地存在的 PNG 质控图编码为内联 data URI（不泄露本地路径）。"""
    if not path_str:
        return None
    path = Path(path_str)
    if not path.is_file():
        return None
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _render_lobe_hist_svg(quant: CTQuantRecord) -> str:
    """纯 Python 确定性渲染五肺叶 CT 衰减分布折线图（零外部依赖内联 SVG）。"""
    edges = quant.lung.hu_hist_edges_hu
    lobes_with_hist = [
        item for item in quant.lung.lobes if len(item.hu_hist_pct) == len(edges) - 1 and item.hu_hist_pct
    ]
    if len(edges) < 2 or not lobes_with_hist:
        return ""

    palette = [
        "#2563eb",
        "#059669",
        "#d97706",
        "#7c3aed",
        "#e11d48",
    ]
    width, height = 760, 260
    pad_l, pad_r, pad_t, pad_b = 52, 24, 24, 48
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b
    x_min, x_max = float(edges[0]), float(edges[-1])
    y_max_raw = max(max(item.hu_hist_pct) for item in lobes_with_hist)
    y_max = max(10.0, float((int(y_max_raw) // 5 + 1) * 5))

    def _sx(hu: float) -> float:
        return pad_l + (hu - x_min) / (x_max - x_min) * plot_w

    def _sy(pct: float) -> float:
        return pad_t + plot_h - (pct / y_max) * plot_h

    parts: list[str] = [
        f'<svg viewBox="0 0 {width} {height}" width="100%" role="img" aria-label="五肺叶 CT 密度分布直方图">',
        f'<rect x="{pad_l}" y="{pad_t}" width="{plot_w}" height="{plot_h}" fill="#f8fafc" stroke="#e2e8f0" />',
    ]

    # Y 轴网格与刻度
    for step in range(5):
        y_val = y_max * step / 4.0
        yy = _sy(y_val)
        parts.append(
            f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{pad_l + plot_w}" y2="{yy:.1f}" '
            'stroke="#e2e8f0" stroke-width="1" />'
        )
        parts.append(
            f'<text x="{pad_l - 8}" y="{yy + 4:.1f}" text-anchor="end" '
            f'font-size="11" fill="#64748b">{y_val:.0f}%</text>'
        )

    # X 轴刻度
    for hu_tick in (-1000, -800, -600, -400, -200, 0):
        if x_min <= hu_tick <= x_max:
            xx = _sx(float(hu_tick))
            parts.append(
                f'<text x="{xx:.1f}" y="{pad_t + plot_h + 18}" text-anchor="middle" '
                f'font-size="11" fill="#64748b">{hu_tick}</text>'
            )
    parts.append(
        f'<text x="{pad_l + plot_w / 2:.1f}" y="{height - 8}" text-anchor="middle" '
        'font-size="11" fill="#475569">CT 衰减值（HU）</text>'
    )

    # 三档关键阈值参考线（-950 / -700 / -200 HU）
    for thr, label in ((-950, "-950"), (-700, "-700"), (-200, "-200")):
        if x_min <= thr <= x_max:
            tx = _sx(float(thr))
            parts.append(
                f'<line x1="{tx:.1f}" y1="{pad_t}" x2="{tx:.1f}" y2="{pad_t + plot_h}" '
                'stroke="#475569" stroke-width="1" stroke-dasharray="4 3" />'
            )
            parts.append(
                f'<text x="{tx:.1f}" y="{pad_t - 6}" text-anchor="middle" '
                f'font-size="10" fill="#475569">{label} HU</text>'
            )

    # 各肺叶折线
    centers = [(edges[i] + edges[i + 1]) / 2.0 for i in range(len(edges) - 1)]
    for idx, item in enumerate(lobes_with_hist):
        color = palette[idx % len(palette)]
        pts = " ".join(
            f"{_sx(cx):.1f},{_sy(pct):.1f}"
            for cx, pct in zip(centers, item.hu_hist_pct, strict=True)
        )
        parts.append(
            f'<polyline fill="none" stroke="{color}" stroke-width="2" '
            f'stroke-linejoin="round" points="{pts}" />'
        )

    parts.append("</svg>")
    legend_items = "".join(
        f'<span class="hist-legend-item">'
        f'<span class="hist-swatch" style="background:{palette[idx % len(palette)]};"></span>'
        f'{_esc(item.lobe_zh)}</span>'
        for idx, item in enumerate(lobes_with_hist)
    )
    return (
        '<div class="hist-box">'
        '<h4>肺叶 CT 密度分布直方图（50 HU 分箱）</h4>'
        + "".join(parts)
        + f'<div class="hist-legend">{legend_items}</div>'
        '<p class="muted" style="margin:6px 0 0 0;">虚线标注 -950、-700、-200 HU 区间边界；分布受吸气程度、扫描层厚、重建核与坠积效应等影响。</p>'
        "</div>"
    )


def qc_image_uris(trace: MDDTrace) -> dict[str, str]:
    """读取发布时实际存在的质控图。图像只编码一次，用于校验和渲染。"""
    if trace.ct_quant is None:
        return {}
    return {
        name: uri for name, path in trace.ct_quant.qc_images.model_dump().items()
        if (uri := _encode_png_data_uri(path))
    }


def _render_ct_quant_section(trace: MDDTrace, images: dict[str, str]) -> str:
    """科研审计视图中的三维定量和质控记录。"""
    quant = trace.ct_quant
    if quant is None:
        return ""
    v = quant.vessels
    lung = quant.lung
    e = quant.esophagus

    meta_bits = [
        "TotalSegmentator · 原始分辨率 CT",
        f"{quant.spacing_mm[0]:.2f}×{quant.spacing_mm[1]:.2f}×{quant.spacing_mm[2]:.2f} mm",
    ]
    if quant.series is not None:
        params = getattr(quant.series, "parameters", None)
        if params is not None:
            meta_bits.append(f"层厚 {params.thickness_mm:.2f} mm")
            if params.kernel:
                meta_bits.append(params.kernel)
        else:
            if getattr(quant.series, "thickness", ""):
                meta_bits.append(f"层厚 {quant.series.thickness} mm")
            if getattr(quant.series, "kernel", ""):
                meta_bits.append(str(quant.series.kernel))
    audit_meta = ""
    if quant.elapsed_s is not None or quant.cached:
        cache_txt = "缓存命中" if quant.cached else f"耗时 {quant.elapsed_s:.1f}s"
        audit_meta = f' <span class="audit-only">· {_esc(cache_txt)}</span>'

    discrepancy_note = vessel_discrepancy_warning(v)
    warn_html = (
        f'<div class="quant-warn"><strong>血管径线测量提示：</strong>{_esc(discrepancy_note)}</div>'
        if discrepancy_note is not None
        else ""
    )

    lobe_rows = "".join(
        "<tr>"
        f"<td>{_esc(item.lobe_zh)}</td>"
        f"<td>{item.volume_ml:.1f}</td>"
        f"<td>{item.mean_hu:.1f}</td>"
        f"<td>{item.low_attenuation_pct:.2f}%</td>"
        f"<td>{item.high_attenuation_pct:.2f}%</td>"
        f"<td>{item.very_high_attenuation_pct:.2f}%</td>"
        "</tr>"
        for item in lung.lobes
    )

    hist_html = _render_lobe_hist_svg(quant)

    qc_specs = [
        ("大血管测量图（MPA / AAo）", f"3D {v.mpa_diameter_3d_mm:.1f} mm / 2D {v.mpa_diameter_2d_mm:.1f} mm（z={v.slice_z}）", "vessels_png"),
        ("胸段食管测量图", f"近膈肌段中位 {e.lower_third.inscribed_median_mm:.1f} mm / 最大 {e.lower_third.inscribed_max_mm:.1f} mm", "esophagus_png"),
        ("五肺叶多平面分割图", "轴位 / 冠状位 / 矢状位半透明叠加核对", "lobes_png"),
    ]
    qc_cards: list[str] = []
    for title, caption, key in qc_specs:
        data_uri = images.get(key)
        if data_uri is None:
            continue
        qc_cards.append(
            '<figure class="qc-card">'
            f'<img src="{_esc(data_uri)}" alt="{_esc(title)}">'
            f'<figcaption><strong>{_esc(title)}</strong><div class="muted">{_esc(caption)}</div></figcaption>'
            "</figure>"
        )
    qc_html = (
        f'<div class="qc-grid">{"".join(qc_cards)}</div>'
        if qc_cards
        else '<p class="muted">本次运行未附带可内嵌的定量质控 PNG 图像。</p>'
    )

    return (
        '<div class="section">'
        '<h2>三维定量影像分析</h2>'
        f'<p class="muted" style="margin-top:-6px;">{_esc(" · ".join(meta_bits))}{audit_meta}</p>'
        '<div class="quant-kpi-grid">'
        f'<div class="metric-card"><div class="metric-val">{lung.total_volume_ml:.1f} mL</div><div class="metric-label">全肺总容积（右 {lung.right_volume_ml:.0f} / 左 {lung.left_volume_ml:.0f}）</div></div>'
        f'<div class="metric-card"><div class="metric-val">{lung.lower_lobes_ratio_pct:.1f}%</div><div class="metric-label">双下叶容积占比（{lung.lower_lobes_volume_ml:.1f} mL）</div></div>'
        f'<div class="metric-card"><div class="metric-val">{v.mpa_diameter_3d_mm:.1f} / {v.mpa_diameter_2d_mm:.1f} mm</div><div class="metric-label">主肺动脉内切径（3D / 2D，z={v.slice_z}）</div></div>'
        f'<div class="metric-card"><div class="metric-val">{v.pa_ao_ratio_3d:.2f} / {v.pa_ao_ratio_2d:.2f}</div><div class="metric-label">PA/Ao 比值（3D / 2D）</div></div>'
        f'<div class="metric-card"><div class="metric-val">{e.lower_third.inscribed_median_mm:.1f} / {e.lower_third.inscribed_max_mm:.1f} mm</div><div class="metric-label">近膈肌食管短轴径（中位 / 最大）</div></div>'
        "</div>"
        f"{warn_html}"
        '<h3>肺叶容积与密度分布</h3>'
        '<table><thead><tr><th>肺叶</th><th>容积（mL）</th><th>平均 HU</th><th>低衰减区（&lt;-950 HU）</th><th>高衰减区间（-700 至 -200 HU）</th><th>极高衰减区（&gt;-200 HU）</th></tr></thead>'
        f'<tbody>{lobe_rows}</tbody></table>'
        '<p class="muted" style="margin-top:6px;">注：上述百分比为客观 CT 衰减区间分布统计，受吸气程度、扫描层厚、重建核与坠积效应等影响，不直接等同于肺气肿、纤维化或实变，具体疾病与形态学含义须由影像科结合图像判读（参考 Fleischner Society 定量 CT 立场原则）。</p>'
        f"{hist_html}"
        '<h3 style="margin-top:16px;">影像测量质控核对</h3>'
        f"{qc_html}"
        "</div>"
    )


def _clinical_body(trace: MDDTrace) -> str:
    header = f"# 间质性肺疾病多学科会诊纪要\n\n**病例编号**：{trace.case_id}"
    body = _markdown_to_html(trace.decision.narrative_report_md.removeprefix(header))
    workups = trace.decision.recommended_workups
    if not workups:
        return body
    # 正文便于交班。检查名称、可行时机及安全条件始终可以按定稿查阅。
    items = "".join(
        f"<li><strong>{_esc(w.item)}</strong>　{_esc(w.feasibility_note)}</li>"
        for w in workups
    )
    return body + f"<details><summary>检查与复核明细（{len(workups)} 项）</summary><ul>{items}</ul></details>"


def render_clinical_html(trace: MDDTrace) -> str:
    """单独交付临床正文与检查安排，省去研究元数据和审计脚本。"""
    return f"""<!doctype html>
<html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>间质性肺疾病多学科会诊纪要</title>
<style>
body {{ margin: 2.5rem auto; max-width: 44rem; padding: 0 5%; color: #172e34;
        font: 17px/1.8 system-ui, "PingFang SC", sans-serif; overflow-wrap: anywhere; }}
h1 {{ font-size: 1.4rem; border-bottom: 2px solid #22605e; padding-bottom: .6rem; }}
h2 {{ font-size: 1.12rem; color: #184d4c; margin: 1.35rem 0 .3rem; break-after: avoid; }}
summary {{ color: #184d4c; cursor: pointer; margin-top: 1.2rem; }}
p, li {{ margin: .5rem 0; break-inside: avoid; }} ul {{ padding-left: 1.3em; }}
@media print {{ body {{ margin: 0 auto; font-size: 11pt; padding: 0; }} }}
</style>
<main><h1>间质性肺疾病多学科会诊纪要</h1>{_clinical_body(trace)}</main></html>"""


def render_mdd_html(trace: MDDTrace, *, images: dict[str, str] | None = None) -> str:
    """将完整 MDDTrace 渲染为单文件离线交互式 HTML 报告。"""
    decision = trace.decision
    stage_title, stage_cls, stage_desc = _STAGE_LABELS[decision.final_stage]
    primary_diagnoses = [c.diagnosis for c in decision.conclusions if c.priority == "primary"]
    if not primary_diagnoses:
        primary_diagnoses = [c.diagnosis for c in decision.conclusions if c.priority == "phenotype"]
    primary_summary_html = (
        f'<p style="margin: 8px 0 4px 0;"><strong>核心临床判断：</strong>{_esc("；".join(primary_diagnoses))}</p>'
        if primary_diagnoses
        else ""
    )
    if decision.working_pattern:
        pattern = decision.working_pattern
        if pattern == "混合型" and decision.pattern_components:
            pattern = " + ".join(decision.pattern_components)
        primary_summary_html += f"<p><strong>影像模式：</strong>{_esc(pattern)}</p>"
    chunk_lookup = _build_chunk_lookup(trace)
    fact_lookup = _build_fact_lookup(trace)

    conclusions_html = (
        "".join(_render_conclusion_card(c, chunk_lookup, fact_lookup) for c in decision.conclusions)
        if decision.conclusions
        else '<p class="muted">当前决策深度下未确立候选诊断结论，请优先完成下方最小必要补查。</p>'
    )
    workups_html = _render_workups_by_category(decision.recommended_workups, chunk_lookup)
    treatment_html = _render_treatment_guidance(decision.treatment_guidance, chunk_lookup)

    narrative_html = _clinical_body(trace)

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
            if q.clinical_hypothesis:
                ctx_html += f'<div class="muted">待核实假设　{_esc(q.clinical_hypothesis)}</div>'
            intent_label, intent_cls = (
                ("冲突复核", "pill-red")
                if q.intent == "verify_conflict"
                else ("常规咨询", "pill-blue")
            )
            qa_rows.append(
                '<div class="qa-item">'
                f'<div class="qa-q"><span class="code-pill">{_esc(q.query_id)}</span> '
                f'<span class="pill {intent_cls}">{_esc(intent_label)}</span> '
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
            f'{_render_conflicts_list(rnd.conflicts, "本轮无分歧")}'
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
            f"[{_esc(rec.kind)}] {_esc(rec.series_ref or '旧记录')} "
            f"{'有效' if rec.usable else '无有效观察'} {_esc(rec.prompt[:120])}</summary>"
            f'<pre class="cite-raw">{_esc(rec.prompt)}</pre>'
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
    ct_quant_section_html = _render_ct_quant_section(trace, qc_image_uris(trace) if images is None else images)
    ct_quant_html = (
        f'<details class="cite-item"><summary><span class="code-pill">{_esc(trace.ct_quant.obs_id)}</span> '
        "3D CT 全分辨率定量测量清单</summary>"
        f'<pre class="cite-raw">{_esc(format_quant_for_prompt(trace.ct_quant))}</pre></details>'
        if trace.ct_quant is not None
        else '<p class="muted">本次无 3D CT 定量测量记录。</p>'
    )
    reading_parts: list[str] = []
    if trace.radiology_reading_initial is not None:
        reading_parts.append(
            "<h5>初评完整阅片记录（Pass 1）</h5>"
            + _markdown_to_html(format_reading_markdown(trace.radiology_reading_initial))
        )
    if trace.radiology_reading_latest is not None:
        if trace.radiology_reading_latest == trace.radiology_reading_initial:
            reading_parts.append('<p class="muted">复核后完整结构化阅片记录与初评一致，无变更。</p>')
        else:
            reading_parts.append(
                "<h5>复核更新后阅片记录（Pass 2）</h5>"
                + _markdown_to_html(format_reading_markdown(trace.radiology_reading_latest))
            )
    radiology_reading_html = (
        "".join(reading_parts)
        if reading_parts
        else '<p class="muted">本次未产出 HRCT 结构化阅片记录（无可用本次 CT 序列）。</p>'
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
    tool_rows = "".join(
        "<tr>"
        f"<td>{_esc(tool_name)}</td>"
        f"<td>{_esc('；'.join(f'{k}={v}' for k, v in meta.items()))}</td>"
        "</tr>"
        for tool_name, meta in trace.tool_metadata.items()
    )
    tool_table_html = (
        '<h5 style="margin: 12px 0 6px 0;">外部工具运行配置</h5>'
        "<table><thead><tr><th>工具</th><th>非敏感配置参数</th></tr></thead>"
        f"<tbody>{tool_rows}</tbody></table>"
        if tool_rows
        else ""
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
  .quant-kpi-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(195px, 1fr));
    gap: 10px;
    margin: 12px 0 14px 0;
  }}
  .quant-warn {{
    border: 1px solid #fcd34d;
    background: #fffbeb;
    color: #92400e;
    border-radius: 8px;
    padding: 10px 12px;
    font-size: 13px;
    margin-bottom: 12px;
  }}
  .hist-box {{
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 12px 14px;
    margin-top: 14px;
    background: #fcfdff;
  }}
  .hist-box h4 {{ margin: 0 0 8px 0; font-size: 14px; }}
  .hist-legend {{
    display: flex;
    flex-wrap: wrap;
    gap: 14px;
    margin-top: 6px;
    font-size: 12px;
    color: var(--text);
  }}
  .hist-legend-item {{ display: inline-flex; align-items: center; gap: 5px; }}
  .hist-swatch {{ display: inline-block; width: 12px; height: 3px; border-radius: 2px; }}
  .qc-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
    gap: 12px;
    margin-top: 8px;
  }}
  .qc-card {{
    margin: 0;
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 10px;
    background: #fcfdff;
  }}
  .qc-card img {{
    display: block;
    width: 100%;
    height: auto;
    border-radius: 6px;
    border: 1px solid var(--border);
  }}
  .qc-card figcaption {{ margin-top: 8px; font-size: 13px; }}
</style>
</head>
<body class="blind-mode">
<div class="container">
  <div class="header">
    <div>
      <h1>间质性肺疾病多学科会诊纪要</h1>
      <div class="meta-row">
        <span><strong>病例编号：</strong>{_esc(trace.case_id)}</span>
        <span><strong>参会专科：</strong>{_esc("、".join(_SPECIALTY_LABELS.get(s, s) for s in metrics.active_specialties))}</span>
        <span><strong>本次胸部 CT：</strong>{"已阅" if metrics.has_hrct else "未提供"}</span>
        <span class="audit-only"><strong>消融模式：</strong><span class="code-pill">{_esc(trace.ablation_mode)}</span></span>
        <span class="audit-only"><strong>运行编号：</strong><span class="code-pill">{_esc(trace.run_id)}</span></span>
        <span class="audit-only"><strong>时间戳：</strong>{_esc(trace.timestamp)}</span>
      </div>
    </div>
    <div>
      <button type="button" id="toggleBlindBtn" class="mode-btn">切换至科研审计视图</button>
    </div>
  </div>

  <div class="stage-banner audit-only {stage_cls}">
    <div class="stage-title">{_esc(stage_title)}</div>
    <div class="muted">{_esc(stage_desc)}</div>
    {primary_summary_html}
    <div class="audit-only">
      <p style="margin: 10px 0 8px 0;"><strong>决策深度依据：</strong>{_esc(decision.stage_rationale)}</p>
      <div><strong>深度裁决参考指南：</strong>{_render_citations(decision.stage_cited_guidelines, chunk_lookup)}</div>
    </div>
  </div>

  <div class="section">
    <div class="narrative-body">{narrative_html}</div>
  </div>

  <div class="audit-only">
  <div class="section">
    <h2>二、结构化主次结论、检查建议与指南原文溯源</h2>
    <h3>诊断结论与主次观点</h3>
    {conclusions_html}
    <h3 style="margin-top: 18px;">下一步检查与补查建议</h3>
    {workups_html}
    {treatment_html}
  </div>

  <div class="section">
    <h2>三、各专科评估意见（初评与复核对照）</h2>
    <div class="tabs">{"".join(tab_buttons)}</div>
    {"".join(tab_panels)}
  </div>

  {ct_quant_section_html}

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
        <h3>证据合并时已消解的跨科分歧</h3>
        {_render_conflicts_list(decision.resolved_conflicts, "无已消解分歧记录")}
      </div>
      <div>
        <h3>证据合并时保留的分歧</h3>
        {_render_conflicts_list(decision.unresolved_conflicts, "无未消解分歧")}
      </div>
    </div>
  </div>

  </div>
  <div class="section audit-only">
    <h2>六、科研评测指标与全链路审计留痕</h2>
    <div class="metrics-grid">
      <div class="metric-card"><div class="metric-val">{metrics.arbitration_rounds_used}</div><div class="metric-label">讨论仲裁轮次</div></div>
      <div class="metric-card"><div class="metric-val">{len(trace.integration.evidence.statements) if trace.integration else "—"}</div><div class="metric-label">可溯源条目</div></div>
      <div class="metric-card"><div class="metric-val">{len(trace.revision.dispatched) if trace.revision else "—"}</div><div class="metric-label">新增复议问题</div></div>
      <div class="metric-card"><div class="metric-val">{sum(metrics.recheck_calls_by_specialty.values())}</div><div class="metric-label">专科复核总次数</div></div>
      <div class="metric-card"><div class="metric-val">{metrics.ct_probes_pass1} / {metrics.ct_probes_pass2}</div><div class="metric-label">CT 追问（Pass 1 / Pass 2）</div></div>
      <div class="metric-card"><div class="metric-val">{sum(metrics.rag_calls_by_role.values())}</div><div class="metric-label">指南检索总次数</div></div>
      <div class="metric-card"><div class="metric-val">{metrics.unique_guidelines_cited}</div><div class="metric-label">去重采信指南片段数</div></div>
      <div class="metric-card"><div class="metric-val">{metrics.conflicts_resolved} / {metrics.conflicts_identified}</div><div class="metric-label">分歧消解 / 识别数</div></div>
      <div class="metric-card"><div class="metric-val">{metrics.false_gaps_resolved}</div><div class="metric-label">假缺失核销数</div></div>
      <div class="metric-card"><div class="metric-val">{metrics.total_elapsed_seconds:.1f}s</div><div class="metric-label">本次运行耗时</div></div>
    </div>

    <details class="cite-item">
      <summary>节点耗时、角色模型与工具配置</summary>
      <p class="muted">{'配对编号 ' + _esc(trace.pair_id) if trace.pair_id else '独立运行'}　从断点恢复 {sum(c.restored for c in metrics.llm_calls)} 项调用，组内共享 {sum(bool(c.shared_from) for c in metrics.llm_calls)} 项调用。本次新增 {metrics.new_llm_requests} 次模型请求。</p>
      <p class="muted">节点耗时：{_esc(metrics.elapsed_seconds_by_node)}</p>
      <table>
        <thead><tr><th>角色</th><th>模型</th><th>推理/采样</th><th>Max Tokens</th><th>Max Steps</th></tr></thead>
        <tbody>{llm_rows}</tbody>
      </table>
      {tool_table_html}
    </details>

    <details class="cite-item">
      <summary>胸部 CT 序列信息、定量测量与原始视觉观察（{len(trace.raw_ct_observations)} 条视觉观察）</summary>
      {ct_series_html}
      {ct_quant_html}
      {ct_obs_html}
    </details>

    <details class="cite-item">
      <summary>影像科完整 HRCT 结构化阅片记录（医生审阅回填表单）</summary>
      {radiology_reading_html}
    </details>

    {_render_deliberation(trace)}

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
