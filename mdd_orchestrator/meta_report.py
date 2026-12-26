"""科研页的团队判断、处置与回执对照。此模块不生成临床正文。"""

from collections.abc import Sequence
from html import escape

from schemas.comparison import PairComparison
from schemas.mdd_decision import MDDTrace
from schemas.metacognition import Choice, Review, TeamState
from schemas.protocol import GROUPS
from schemas.strategies import Activity

_PROGRESS = {
    "not_applicable": "首版，无前版可比", "unchanged": "无变化", "unprocessed": "答复未处理",
    "valuable": "有价值的进展", "uncertain": "依据不足", "no_value": "不构成有价值的进展",
}
_ISSUES = {"open": "待处理", "resolved": "已解决", "external": "待外部资料", "redirected": "已转向"}
_DISPOSITION = {"accept": "采纳", "partial": "部分采纳", "disagree": "保留异议"}


def _line(label: str, *values: str) -> str:
    text = "　".join(escape(value) for value in values if value)
    return f"<p><strong>{escape(label)}</strong>　{text}</p>" if text else ""


def _details(title: str, rows: list[str]) -> str:
    return f'<details class="cite-item"><summary>{escape(title)}</summary>{"".join(rows)}</details>'


def render_comparisons(items: Sequence[PairComparison]) -> list[str]:
    rows = []
    for item in items:
        result = "可以并存" if item.coexisting else (
            f"优先考虑 {item.preferred}" if item.preferred else "尚不能区分"
        )
        rows.append(_details(f"{item.left} 与 {item.right}　·　{result}", [
            _line("共同依据", *item.common_ids),
            _line(f"{item.left} 的区分依据", *item.left_ids),
            _line(f"{item.right} 的区分依据", *item.right_ids),
            _line("均未解释的事实", *item.unexplained_ids),
            _line("未决条件", *item.unresolved),
            _line("取舍理由", item.rationale),
            _line("重新比较的条件", item.reconsider_if),
        ]))
    return rows


def _admission(trace: MDDTrace) -> str:
    assessment = trace.decision.admission
    if not assessment:
        return ""
    statuses = {"present": "存在", "excluded": "已排除", "pending": "待回报", "unknown": "未知", "limited": "受限"}
    impacts = {"diagnosis": "影响诊断", "treatment": "影响治疗", "noncritical": "不影响主诊断"}
    rows = []
    for case in assessment.cases:
        rows.append(_line(case.diagnosis, case.basis, *case.guideline_ids))
        rows.append(_line("适用范围", case.applicability, *case.applicability_fact_ids))
        for n, route in enumerate(case.any_of, 1):
            rows.append(_details(f"第 {n} 条诊断路径的必要条件", [
                _line(c.criterion, f"要求{statuses[c.required]}，实际{statuses[c.observed]}",
                      f"至少 {c.min_sources} 个独立来源" if c.min_sources > 1 else "", *c.fact_ids)
                for c in route.all_of
            ]))
        rows.extend(_line("反证处理", item.fact_id, item.explanation, *item.fact_ids) for item in case.counterevidence)
        rows.extend(_line("并存" if item.relation == "coexisting" else "竞争解释", item.diagnosis,
                          item.explanation, *item.fact_ids) for item in case.alternatives)
    rows.extend(_line("待回报" if item.source == "pending" else "缺失", item.item, impacts[item.impact], item.reason)
                for item in assessment.gaps)
    rows.extend(_line("分歧消解", item.conflict_id, item.explanation, *item.fact_ids) for item in assessment.resolutions)
    return _details("第三阶段诊断准入依据", rows)


def _pattern_history(trace: MDDTrace) -> str:
    """只对照初评署名与真实的团队选择，不让终末回填表参与比较。"""
    if not trace.metrics.has_hrct:
        return ""
    initial = trace.initial_opinions["radiology"]
    candidates = initial.pattern_map
    rows = ['<div class="card round-card" id="imaging-history"><h4>影像初评候选与团队取舍</h4>']
    if not candidates:
        rows.append(_line("独立初评", "未提出可判定的影像模式"))
    for key, item in candidates.items():
        rows.append(_details(f"初评 {key}　{item.label}", [
            _line("排序依据", item.rationale),
            _line("支持", *item.supporting_fact_ids),
            _line("反证", *item.opposing_fact_ids),
            _line("局限", *item.limitations),
            _line("重新比较的条件", item.reconsider_if),
        ]))
    rows.extend(render_comparisons(initial.pattern_comparisons))
    previous = "P1" if candidates else None
    for state in trace.metacognition.states:
        current = state.synthesis.pattern_choice
        label = f"{current}　{candidates[current].label}" if current else "未定"
        change = "维持" if current == previous else "变更"
        rows.append(_line(f"第 {state.version} 版 · {change}", label,
                          state.synthesis.pattern_reason, *state.synthesis.pattern_fact_ids))
        rows.append(_line("当版排序", " → ".join(state.synthesis.pattern_order)))
        rows.extend(_line("撤回依据", key, reason) for key, reason in state.synthesis.pattern_withdrawals.items())
        previous = current
    if GROUPS[trace.ablation_mode].usual:
        rows.append(_line("合并排序", " → ".join(trace.merged_evidence.pattern_order)))
        rows.extend(render_comparisons(trace.merged_evidence.pattern_comparisons))
        rows.extend(_line("撤回依据", key, reason) for key, reason in trace.merged_evidence.pattern_withdrawals.items())
    selected = trace.decision.pattern_choice
    rows.append(_line("团队终判", f"{selected}　{candidates[selected].label}" if selected else "未定",
                      trace.decision.pattern_reason, *trace.merged_evidence.pattern_fact_ids))
    rows.append("</div>")
    return "".join(rows)


def _judgment(state: TeamState) -> str:
    rows = []
    if diagnosis := state.synthesis.established_phenotype:
        rows.append(_line("肺部病变", diagnosis.diagnosis, diagnosis.rationale))
    rows.extend(render_comparisons(state.synthesis.pattern_comparisons))
    rows.extend(render_comparisons(state.comparisons))
    for category, changes in state.changes.items():
        rows.append(_line(category, *changes))
    for diagnosis in state.ordered_diagnoses:
        rows.extend([
            _line("主要判断" if diagnosis.priority == "primary" else "待鉴别或并存",
                  diagnosis.diagnosis, diagnosis.rationale),
            _line("支持", *diagnosis.supporting_fact_ids),
            _line("反证", *state.opposing_fact_ids.get(diagnosis.diagnosis, [])),
            _line("限制", *diagnosis.limiting_points),
        ])
    listed = {d.diagnosis for d in state.ordered_diagnoses}
    rows.extend(_line("反证", target, *refs) for target, refs in state.opposing_fact_ids.items()
                if target not in listed and refs)
    rows.append(_line("后续安排", *state.action_items))
    rows.append(_line("启动治疗前需核实", *state.synthesis.safety_holds))
    rows.append(_line("能力与资料限制", *state.limits))
    for item in state.issues:
        rows.extend([
            _line(f"{item.id} · {_ISSUES[item.status]}", item.question, item.reason, *item.sources),
            _line("影响", *item.affects, item.revisit),
        ])
    for conflict in state.synthesis.updated_conflicts:
        rows.append(_line("已消解" if conflict.resolved else "分歧保留", conflict.conflict_id,
                          conflict.topic, f"更正为 {conflict.current_topic}" if conflict.current_topic else "",
                          conflict.summary, conflict.current_impact, conflict.resolution_note))
    for key, refs in state.lost_support.items():
        rows.append(_line("支持变化", key, *refs))
    sources = [_line(key, text, state.source_groups.get(key, "")) for key, text in state.facts.items()]
    rows.append(_details(f"当时可见的共享依据及同源关系（{len(sources)}）", sources))
    return _details(f"判断、反证与问题去向（{len(state.issues)} 项问题）", rows)


def _review(review: Review) -> str:
    rows = [_line("当前目标", review.goal_check), _line("结束条件", review.stop_check)]
    for finding in review.findings:
        rows.append(_line(f"{finding.id} · {_PROGRESS[review.results[finding.id]]}",
                          finding.issue_id or "", finding.change, *finding.sources))
        for name, check in (("相关性", finding.relevance), ("有效性", finding.validity), ("实质性", finding.materiality)):
            if check:
                rows.append(_line(name, check.verdict, check.reason, *check.sources))
        rows.append(_line("风险", *finding.risks))
        rows.append(_line("受阻与剩余来源", finding.obstacle, *finding.remaining_sources))
    label = f"第 {review.before} → {review.after} 版" if review.before else "首版"
    return _details(f"独立监控 · {label}", rows)


def _choice(choice: Choice) -> str:
    plan = choice.proposal
    rows = [_line("理由", plan.rationale)]
    for reply in getattr(plan, "responses", ()):
        rows.append(_line(f"{reply.finding_id} · {_DISPOSITION[reply.disposition]}",
                          reply.rationale, *reply.sources, reply.residual_risk))
    if hasattr(plan, "options"):
        rows.append(_line("现在结束", plan.if_stop))
        for option in plan.options:
            task = option.task
            rows.extend([
                _line(f"候选 {task.id} · {task.method}", task.owner, task.question, *task.sources),
                _line("可能结果与影响", *option.outcomes, option.inconclusive),
                _line("相对结束的用途", option.advantage_over_stop),
                _line("未选原因", option.rejection),
            ])
    for delay in plan.deferred:
        rows.append(_line("暂缓", delay.issue_id, delay.reason, delay.revisit))
    rows.append(_line("执行限制与重选", *choice.rejected_attempts))
    for n, original in enumerate(choice.rejected_proposals, 1):
        text = escape(original.model_dump_json(indent=2, exclude_defaults=True))
        rows.append(_details(f"第 {n} 次未通过的提议（未执行）", [f'<pre class="cite-raw">{text}</pre>']))
    rows.append(_line("执行时需核对", *plan.handoff))
    rows.append(_line("重新综合", plan.revision))
    rows.append(_line("结束理由", plan.stop_reason))
    return _details("主持人取舍", rows)


def _activity(activity: Activity) -> str:
    task = activity.task
    rows = [
        _line("核查目的", task.purpose, *task.issue_ids),
        _line("实际材料", *activity.material_ids),
        _line("检验时暂撤", *task.withdraw),
        _line("复用回执", activity.reused_from or ""),
        _line("新增观察编号", *activity.observations),
    ]
    for role, scope in activity.recipient_inputs.items():
        rows.append(_line(f"{role} · 合并核查", *scope.query_ids, *scope.material_ids))
    answers = {item.query_id: item for item in activity.responses}
    for query in activity.queries:
        reply = answers[query.query_id]
        rows.append(_line(f"{query.target_specialty} · {query.query_id}", query.question, query.objective_context))
        rows.append(_line("核实条件", query.intent, query.required_ct_view or "",
                          "仅核对已有测量" if query.quantitative_only else ""))
        rows.append(_line(reply.status, reply.answer, *reply.supporting_fact_ids, *reply.cited_chunk_ids))
    for spec, opinion in activity.opinion_updates.items():
        if before := activity.prior_opinions.get(spec):
            rows.append(_line(f"{spec} · 此前", before.clinical_summary))
        rows.append(_line(f"{spec} · 此后", opinion.clinical_summary))
    if activity.analysis:
        data = escape(activity.analysis.model_dump_json(indent=2, exclude_defaults=True))
        rows.append(f'基于原资料的解释<pre class="cite-raw">{data}</pre>')
    rows.append(_line("限制", *activity.limits))
    independent = " · 独立重评" if task.independent else ""
    return _details(f"{activity.id} · {task.method} · {task.owner}{independent}　{task.question}", rows)


def _limit(value: int | None, unit: str) -> str:
    return "不设上限" if value is None else f"上限 {value} {unit}"


def _resources(trace: MDDTrace) -> str:
    audit = trace.metacognition
    budget, metrics = audit.budget, trace.metrics
    if GROUPS[trace.ablation_mode].usual:
        items = [f"常规仲裁 {metrics.arbitration_rounds_used} 轮，{_limit(audit.usual_rounds, '轮')}"]
    else:
        retries = sum(len(choice.rejected_attempts) for choice in audit.choices)
        items = [
            f"行动 {metrics.action_batches} 批，{_limit(budget.max_batches, '批')}",
            f"无效提议重选共 {retries} 次，每个决策点{_limit(budget.max_reselect, '次')}",
        ]
    if metrics.has_hrct:
        items.append(f"全胸观察 1 次，初评固定观察 {metrics.ct_probes_pass1} 次，"
                     f"定向复核观察 {metrics.ct_probes_pass2} 次，单次复核{_limit(audit.max_ct_probes, '次')}")
    else:
        items.append("未提供影像")
    peak = max(c.requests for c in metrics.llm_calls)
    items.append(f"单次模型调用最多使用 {peak} 步，{_limit(budget.max_model_requests, '步')}")
    return _line("实际用量与预算", *items)


def render_progress(trace: MDDTrace) -> str:
    audit = trace.metacognition
    group = GROUPS[trace.ablation_mode]
    stop = "资源受限结束" if audit.stop_kind == "resource_limited" else "主持人主动结束"
    rows = [
        _line("协议与分组", trace.protocol, group.title, trace.ablation_mode),
        _line(stop, audit.stop_reason),
    ]
    if not group.usual:
        rows.extend([
            _line("独立监控反馈", "开启" if group.feedback else "关闭"),
            _line("行动后果比较", "开启" if group.compare else "关闭"),
            _line("可用策略", *(audit.budget.strategies or ("无",))),
        ])
    rows.append(_resources(trace))
    rows.append(_pattern_history(trace))
    if group.usual:
        rows.extend(render_comparisons(trace.decision.comparisons))
        rows.extend(_line("反证", name, *refs) for name, refs in trace.decision.opposing_fact_ids.items() if refs)
    rows.append(_admission(trace))
    reviews = {item.after: item for item in audit.reviews}
    choices = {item.state_version: item for item in audit.choices}
    for state in audit.states:
        v = state.version
        rows.extend([
            '<div class="card round-card">',
            f"<h4>第 {v} 版 · {escape(state.focus or '无继续核查目标')}</h4>",
            _line("现在结束", state.plan_if_stop),
            _line("判断依据及变化", state.update_reason),
        ])
        for update in state.uptake:
            rows.append(_line(f"答复处理 · {update.activity_id}", update.issue_id, update.effect))
        rows.append(_judgment(state))
        if v in reviews:
            rows.append(_review(reviews[v]))
        if v in choices:
            rows.append(_choice(choices[v]))
        rows.extend(_activity(item) for item in audit.activities if item.state_version == v)
        rows.extend(_line("终判退回综合", item.reason) for item in audit.reopened if item.state_version == v)
        rows.append("</div>")
    usage = []
    for call in trace.metrics.llm_calls:
        origin = f"共享自 {call.shared_from}" if call.shared_from else "断点恢复" if call.restored else "本次调用"
        usage.append(_line(call.label, origin, f"{call.elapsed_seconds:.1f} s", f"{call.requests} 次请求",
                           f"输入 {call.input_tokens}，输出 {call.output_tokens} tokens",
                           f"重试 {call.retries} 次", *call.retry_reasons))
    rows.append(_details("模型调用、复用及重试", usage))
    return "".join(rows)
