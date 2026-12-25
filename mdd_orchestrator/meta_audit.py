"""对已完成的一组按时间恢复可见范围，校验审计关系。此模块不调用任何服务。"""
from collections import Counter

from agents.specialist_runtime import collect_opinion_fact_ids, collect_valid_chunks_by_id, recheck_history
from mdd_orchestrator.chair import reassessment_queries
from mdd_orchestrator.metacognition import (
    lost_support, merge, passages, validate_choice, validate_review, validate_state, visible_sources,
)
from mdd_orchestrator.strategies import validate_tasks, verify_batch
from mdd_orchestrator.strategy_materials import shared_facts, source_groups
from schemas.mdd_state import SharedMDDState
from schemas.metacognition import choice_type
from schemas.protocol import GROUPS, SHARED_CALLS
from schemas.radiology_reading import HRCTPatternSynthesis, collect_reading_fact_ids
from agents.radiology_agent.agent import validate_initial_image_evidence
from agents.radiology_agent.fixed_reading import validate_fixed_reading
from mdd_orchestrator.reasoning import active_fact_ids, check_synthesis, changes_since
from schemas.comparison import check_pattern_question
from tools.ct_input import DicomSeriesInfo
from tools.ct_metadata import ct_view_status, is_usable_observation


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _within(used: int, limit: int | None) -> bool:
    return limit is None or used <= limit


def _initial_sources(trace):
    views = trace.case_views
    pending = {f.fact_id for view in (views.pulmonology_view, views.rheumatology_view)
               for f in view.clinical_facts if f.polarity == "pending"}
    allowed = {role: {f.fact_id for f in getattr(views, f"{role}_view").clinical_facts}
               for role in ("pulmonology", "rheumatology")}
    if views.pathology_view:
        allowed["pathology"] = {f.fact_id for f in views.pathology_view.pathology_facts}
    known = [o for o in trace.raw_ct_observations if not o.query_id]
    allowed["radiology"] = {o.obs_id for o in known if is_usable_observation(o)}
    if trace.ct_quant:
        allowed["radiology"].add(trace.ct_quant.obs_id)
    return allowed, pending


def _verify_opinion(trace, role, opinion, allowed, pending, *, available):
    chunks = collect_valid_chunks_by_id(available)
    _require(opinion.case_id == trace.case_id and opinion.specialty == role and
             set(collect_opinion_fact_ids(opinion)) <= allowed[role] - pending, "专科署名或当时可见依据不符")
    _require(all(c.chunk_id in chunks and c.document_name == chunks[c.chunk_id].document_name
                 for c in opinion.cited_guidelines)
             and all(set(item.cited_chunk_ids) <= chunks.keys() for item in opinion.objective_findings),
             "专科引用不在本科实际检索记录中")


def _usage(trace, group, audit):
    m = trace.metrics
    calls = m.llm_calls
    counts = Counter(c.label for c in calls)
    shareable = set(SHARED_CALLS)
    if group.usual:
        shareable.remove("chair:synthesis:1")
    if not group.feedback:
        shareable.remove("independent:review:1")
    for c in calls:
        if c.shared_from:
            _require(trace.pair_id and not c.restored and c.shared_from != trace.ablation_mode
                     and c.shared_from in GROUPS and c.label in shareable
                     and (c.label != "independent:review:1" or GROUPS[c.shared_from].feedback)
                     and (c.label != "chair:synthesis:1" or not GROUPS[c.shared_from].usual),
                     "不允许跨组复用该次调用")
        shareable.discard(c.label)  # 同一标签只有第一次具备共享资格。
        _require(c.requests > 0 and c.retries == len(c.retry_reasons)
                 and min(c.tool_calls, c.input_tokens, c.output_tokens, c.reasoning_tokens,
                         c.cache_read_tokens, c.elapsed_seconds) >= 0, "调用用量无效")
        # 含恢复和共享的原调用。连接重试单独记账，不重复加到已记录的模型步数。
        _require(_within(c.requests, audit.budget.max_model_requests), "单次调用的模型请求步数超限")
    _require(sum(c.requests for c in calls) == m.total_llm_requests and
             sum(c.requests for c in calls if not c.restored and not c.shared_from) == m.new_llm_requests,
             "模型请求计数不符")
    _require(sum(c.retries for c in calls) == m.total_llm_retries
             and sum(c.input_tokens for c in calls) == m.total_input_tokens
             and sum(c.output_tokens for c in calls) == m.total_output_tokens
             and sum(c.reasoning_tokens for c in calls) == m.total_reasoning_tokens,
             "模型重试或 token 汇总不符")
    _require(m.rag_calls_by_role == {k: len(v) for k, v in trace.retrieval_traces_by_role.items()}
             and m.unique_guidelines_cited == len(set(trace.decision.cited_guideline_ids)),
             "检索次数或指南计数不符")
    _require(m.arbitration_rounds_used == len(trace.arbitration_rounds)
             and m.conflicts_identified == len(trace.conflicts)
             and m.conflicts_resolved == len(trace.decision.resolved_conflicts)
             and m.conflicts_unresolved == len(trace.decision.unresolved_conflicts)
             and m.false_gaps_resolved == len(trace.decision.resolved_false_gaps)
             and m.pending_gaps_count == len(trace.decision.pending_gaps)
             and m.true_gaps_count == len(trace.decision.true_gaps), "核查轮次、分歧或缺项计数不符")

    active = {"radiology", "pulmonology", "rheumatology"}
    if trace.case_views.pathology_view:
        active.add("pathology")
    _require(Counter(m.active_specialties) == Counter(active)
             and set(trace.initial_opinions) == set(trace.latest_opinions) == active,
             "参会专科与实际初评、末次署名不一致")
    allowed, pending = _initial_sources(trace)
    initial = audit.initial_retrieval_counts
    _require(initial.keys() == active and (group.usual or not audit.usual_retrieval_counts),
             "初评检索记录与分组不一致")
    for role, opinion in trace.initial_opinions.items():
        rows = trace.retrieval_traces_by_role.get(role, ())
        _require(0 <= initial[role] <= len(rows), "初评检索范围错误")
        rows = rows[:initial[role]]
        _verify_opinion(trace, role, opinion, allowed, pending, available=rows)
    expected = Counter(active)
    if not m.has_hrct:
        del expected["radiology"]  # 无图时程序登记限制，不启动阅片。
    _require(counts["chair:meta_final"] == len(audit.reopened) + 1, "缺少终判调用")
    expected["chair:meta_final"] = len(audit.reopened) + 1
    if group.usual:
        expected["chair:evidence_merge"] = 1
        expected.update(f"chair:arbitration:R{r.round_index}" for r in trace.arbitration_rounds)

    # 同一批同科多问合并为一次。仅据目录回答时没有复核调用。
    raw = trace.raw_ct_observations
    initial = [o for o in raw if not o.query_id]
    followup = [o for o in raw if o.query_id]
    _require(m.has_hrct == bool(initial)
             == bool(trace.radiology_reading_latest) == bool(trace.ct_series)
             and (m.has_hrct or not (followup or trace.ct_quant)), "实际阅片与影像可用性不符")
    _require(m.ct_probes_pass1 == sum(o.kind == "probe" for o in initial)
             and m.ct_probes_pass2 == len(followup) and all(o.kind == "probe" for o in followup)
             and len({o.obs_id for o in raw}) == len(raw), "影像观察编号或计数不符")
    rad = trace.initial_opinions["radiology"]
    _require(rad.pattern_candidates == trace.latest_opinions["radiology"].pattern_candidates
             and rad.pattern_comparisons == trace.latest_opinions["radiology"].pattern_comparisons,
             "复核不得覆盖初评候选及原排序")
    if m.has_hrct:
        validate_initial_image_evidence(rad)
        _require(validate_fixed_reading(initial) == m.ct_probes_pass1, "初评固定观察数不符")
        selected = trace.merged_evidence.selected_pattern(rad)
        _require(trace.radiology_reading_latest.pattern_synthesis == HRCTPatternSynthesis.from_candidate(
                     selected, trace.merged_evidence.pattern_fact_ids),
                 "展示表单改变已选定的影像模式")
        _require(calls[-1].label == "radiology:reading_sheet", "阅片表仅在终判后填一次")
        allowed["radiology"].update(o.obs_id for o in followup if is_usable_observation(o))
        _require(set(collect_reading_fact_ids(trace.radiology_reading_latest)) <= allowed["radiology"],
                 "末次阅片表引用了不存在或不可用的观察")
    rechecks = Counter()
    known = list(initial)
    for rnd in trace.arbitration_rounds:
        if updated := rnd.opinion_updates.get("radiology"):
            _require(updated.model_dump(exclude={"objective_findings", "evidence_gaps", "cited_guidelines"})
                     == rad.model_dump(exclude={"objective_findings", "evidence_gaps", "cited_guidelines"}),
                     "影像复核只能更新客观所见、缺项和指南")
        roles, new = set(), []
        for query in rnd.dispatched_queries:
            if query.target_specialty == "radiology":
                check_pattern_question(query.question, rad.pattern_candidates)
                if query.required_ct_view and ct_view_status(
                    trace.ct_series, query.required_ct_view, known
                )[0] == "not_provided":
                    continue
                new.extend(o for o in followup if o.query_id == query.query_id)
            roles.add(query.target_specialty)
        _require(_within(len(new), audit.max_ct_probes), "单次影像复核超过追问上限")
        known.extend(new)
        rechecks.update(roles)
    _require(Counter(o.obs_id for o in known) == Counter(o.obs_id for o in raw),
             "影像观察未绑定实际派发的问题")
    _require(dict(rechecks) == m.recheck_calls_by_specialty, "专科复核次数与实际派发不符")
    expected.update({f"{role}:recheck": n for role, n in rechecks.items()})
    if m.has_hrct:
        expected["radiology:reading_sheet"] = 1
    for c in audit.choices:
        expected[f"chair:synthesis:{c.state_version}"] += 1
        if group.feedback:
            expected[f"independent:review:{c.state_version}"] += 1
        for attempt in range(len(c.rejected_attempts) + 1):
            expected[f"chair:choice:{c.state_version}:{attempt}"] += 1
    for activity in audit.activities:
        if activity.analysis:
            task = activity.task
            expected[f"{task.owner}:strategy:{task.method}:{activity.id}"] += 1
    _require(counts == expected, "调用次数或机制与实际开关不一致")


def _verify_final_retrievals(trace, audit):
    """退回仅开放该次终判实际检索的记录，最后定稿也按同一会话边界复核。"""
    start = audit.final_retrieval_start
    rows = trace.retrieval_traces_by_role.get("chair", ())
    _require(start is not None and 0 <= start <= len(rows), "终判检索起点无效")
    if audit.states:
        _require(start == audit.states[-1].retrieval_counts.get("chair", 0),
                 "终判检索起点与末次综合不一致")
    for event in audit.reopened:
        v = event.state_version
        _require(1 <= v < len(audit.states), "终判退回缺少后续综合")
        first = audit.states[v - 1].retrieval_counts.get("chair", 0)
        end = first + len(event.retrieval_indices)
        _require(event.retrieval_indices == list(range(first, end))
                 and end <= audit.states[v].retrieval_counts.get("chair", 0), "终判退回检索与前后综合不符")


def _usual(trace, audit):
    """用每轮实际派发与答复重建末次署名。"""
    rounds = trace.arbitration_rounds
    _require([r.round_index for r in rounds] == list(range(1, len(rounds) + 1))
             and _within(len(rounds), audit.usual_rounds) and bool(rounds) == (audit.usual_rounds != 0),
             "常规仲裁轮次或预算不一致")
    exhausted = not rounds or bool(rounds[-1].dispatched_queries and len(rounds) == audit.usual_rounds)
    _require(exhausted == (audit.stop_kind == "resource_limited"), "常规停止原因与预算不一致")
    latest = dict(trace.initial_opinions)
    allowed, pending = _initial_sources(trace)
    known = [o for o in trace.raw_ct_observations if not o.query_id]
    clinical = {f.fact_id: f.content for view in (trace.case_views.pulmonology_view,
                trace.case_views.rheumatology_view) for f in view.clinical_facts if f.fact_id not in pending}
    if trace.case_views.pathology_view:
        clinical.update((f.fact_id, f.content) for f in trace.case_views.pathology_view.pathology_facts)
    previous_refs = set()
    seen = set()
    conflicts = {}
    for snapshot in [*(r.conflicts for r in rounds), trace.conflicts]:
        now = {c.conflict_id: (c.topic, c.is_core) for c in snapshot}
        _require(len(now) == len(snapshot) and conflicts.items() <= now.items()
                 and all(set(c.involved_specialties) <= latest.keys() for c in snapshot),
                 "常规分歧编号、主题或核心属性不连续")
        conflicts = now
    counts = audit.initial_retrieval_counts
    _require(len(audit.usual_retrieval_counts) == len(rounds), "常规仲裁缺少逐轮检索记录")
    for rnd in rounds:
        available = {}
        end = audit.usual_retrieval_counts[rnd.round_index - 1]
        _require(end.keys() == latest.keys() | {"chair"}, "仲裁检索科室不符")
        _require(counts.get("chair", 0) <= end["chair"] <= audit.final_retrieval_start,
                 "仲裁检索与终判检索范围不符")
        for role, prior in latest.items():
            log = trace.retrieval_traces_by_role.get(role, [])
            _require(counts[role] <= end[role] <= len(log), "仲裁检索范围错误")
            available[role] = [*recheck_history(prior, log[:counts[role]]), *log[counts[role]:end[role]]]
        queries = {q.query_id: q for q in rnd.dispatched_queries}
        _require(len(queries) == len(rnd.dispatched_queries) and not seen.intersection(queries)
                 and Counter((k, q.target_specialty) for k, q in queries.items())
                 == Counter((r.query_id, r.target_specialty) for r in rnd.responses),
                 "常规核查请求与回执不对应")
        seen.update(queries)
        board = previous_refs | {fid for op in latest.values() for fid in collect_opinion_fact_ids(op)}
        targets = set()
        new = [o for o in trace.raw_ct_observations if o.query_id in queries]
        allowed["radiology"].update(o.obs_id for o in new if is_usable_observation(o))
        for reply in rnd.responses:
            role = reply.target_specialty
            q = queries[reply.query_id]
            _require(role in latest and (role != "radiology" or trace.metrics.has_hrct),
                     "常规核查未派发至具备权限的专科")
            _require(not q.additional_questions and set(q.source_specialties) <= latest.keys()
                     and (not q.reassess_by or role in ("radiology", "pathology")), "核查请求或来源专科不符")
            if role == "radiology":
                _require(set(q.context_fact_ids) <= board.intersection(clinical)
                         and q.objective_context == "\n".join(clinical[i] for i in q.context_fact_ids),
                         "影像核查背景并非当轮已共享的临床原文")
            else:
                _require(not (q.context_fact_ids or q.quantitative_only or q.required_ct_view),
                         "非影像核查混入影像专属参数")
            refs = set(reply.supporting_fact_ids)
            previous_refs.update(refs)
            _require(set(reply.cited_chunk_ids) <= collect_valid_chunks_by_id(available[role]).keys(), "回执引用不在本科实际检索记录中")
            _require(reply.answer.strip() and refs <= allowed[role], "回执缺正文或引用本科不可见的依据")
            if q.required_ct_view:
                status, series = ct_view_status(trace.ct_series, q.required_ct_view, known)
                if status == "not_provided":
                    _require(reply.status == "limited_by_exam" and not refs, "目录缺图不能作为观察依据")
                    continue
            targets.add(role)
            if reply.status in ("confirmed", "excluded"):
                _require(refs and not refs.intersection(pending), "确认或排除须有已回报的依据")
                for feedback in reassessment_queries(q, reply, set()):
                    _require(any(feedback.identity() == item.identity() for item in queries.values()),
                             "指定复议的专科未收到核实答复")
                if role != "radiology":
                    continue
                if q.required_ct_view:
                    _require(status not in ("not_annotated", "suspected"), "影像目录无法确认所需时相或体位")
                    if q.quantitative_only:
                        _require(trace.ct_quant and isinstance(trace.ct_quant.series, DicomSeriesInfo)
                                 and trace.ct_quant.series.parameters.reference in series, "定量未匹配指定序列")
                    else:
                        refs &= {o.obs_id for o in [*known, *new] if o.series_ref in series}
                        _require(refs, "未引用指定序列的观察")
                if q.quantitative_only:
                    _require(trace.ct_quant and refs == {trace.ct_quant.obs_id}, "仅可引用实际定量")
                elif q.intent == "verify_conflict" or refs <= {o.obs_id for o in new}:
                    _require(any(o.obs_id in refs and o.query_id == q.query_id for o in new),
                             "形态复核须引用本题新增观察")
        known.extend(new)
        another = bool(queries)
        _require((rnd is not rounds[-1]) == (another and _within(rnd.round_index + 1, audit.usual_rounds)),
                 "常规复核次数与仲裁停止时点不符")
        _require(set(rnd.opinion_updates) <= targets, "未接收核查的专科不得改写署名")
        for role, opinion in rnd.opinion_updates.items():
            _verify_opinion(trace, role, opinion, allowed, pending, available=available[role])
        latest.update(rnd.opinion_updates)
        _require(all(end[role] == counts[role] for role in latest.keys() - targets),
                 "未接收问题的专科不能新增检索")
        counts = end
    _require(counts.get("chair", 0) == audit.final_retrieval_start, "终判检索起点与末次仲裁不一致")
    _require(all(counts[role] == len(trace.retrieval_traces_by_role.get(role, [])) for role in latest),
             "常规仲裁存在未登记的检索")
    # 常规合并没有检索工具，只能沿用末次署名已采信的引用。
    signed = [c for op in latest.values() for c in op.cited_guidelines]
    board = active_fact_ids(latest, rounds, trace.ct_quant)
    for claim in (trace.merged_evidence.working_diagnosis, trace.merged_evidence.established_phenotype):
        if claim:
            _require(all(c in signed for c in claim.cited_guidelines), "常规合并引用未获专科署名采信")
            _require(set(claim.supporting_fact_ids) <= board - pending
                     and set(claim.supporting_specialties) <= latest.keys(), "常规合并缺少共享依据或参会专科")
    _require(latest == trace.latest_opinions, "常规末次署名与逐轮复核不符")


def verify_trace(trace):
    audit = trace.metacognition
    group = GROUPS[trace.ablation_mode]
    _require("chair" in trace.llm_metadata and all(
        {"profile_max_steps", "profile_max_tokens", "max_steps", "max_tokens"} <= cfg.keys()
        and cfg["max_steps"] == audit.budget.max_model_requests and cfg["max_tokens"] is None
        for cfg in trace.llm_metadata.values()
    ), "生效的模型配置与本次预算不符")
    _require(audit.stop_reason.strip(), "缺少结束原因")
    _usage(trace, group, audit)
    _verify_final_retrievals(trace, audit)
    if group.usual:
        _require(not (audit.states or audit.reviews or audit.choices or audit.activities or audit.reopened),
                 "常规会诊不可包含监控、策略选择或团队判断版本")
        _require(trace.metrics.action_batches is None, "常规组不可混入行动批次")
        _usual(trace, audit)
        return
    views = trace.case_views
    facts = [*views.pulmonology_view.clinical_facts, *views.rheumatology_view.clinical_facts,
             *(views.pathology_view.pathology_facts if views.pathology_view else [])]
    shared = SharedMDDState(
        case_id=trace.case_id, ablation_mode=trace.ablation_mode,
        base_anchors=views.radiology_view.base_anchors, has_hrct=trace.metrics.has_hrct, ct_quant=trace.ct_quant,
        polarities={f.fact_id: f.polarity for f in facts},
        source_facts={f.fact_id: f.content for f in facts if f.polarity != "pending"},
        pending_facts={f.fact_id: f.content for f in facts if f.polarity == "pending"},
        active_specialties=trace.metrics.active_specialties, initial_opinions=trace.initial_opinions,
        latest_opinions=dict(trace.initial_opinions),
    )
    n = len(audit.states)
    _require(n >= 1 and _within(n - 1, audit.budget.max_batches) and trace.metrics.action_batches == n - 1
             and len(audit.choices) == n and len(audit.reviews) == (n if group.feedback else 0),
             "团队版本、监控和选择数不符")
    _require(set(shared.active_specialties) == set(trace.initial_opinions), "初评与实际参会者不一致")
    ct = {obs.obs_id: obs for obs in trace.raw_ct_observations}
    after_ids = {fid for a in audit.activities for fid in a.observations}
    _require(len(ct) == len(trace.raw_ct_observations), "观察编号重复")
    _require(after_ids == {fid for fid, obs in ct.items() if obs.query_id}, "实际调阅与行动不符")
    raw = [o for fid, o in ct.items() if fid not in after_ids]
    previous, history, reopened = None, [], []
    counts = audit.initial_retrieval_counts.copy()
    rounds = {r.round_index: r for r in trace.arbitration_rounds}
    for number, (row, choice) in enumerate(zip(audit.states, audit.choices, strict=True), 1):
        _require(row.version == choice.state_version == number and type(choice.proposal) is choice_type(group),
                 "选择所用版本或干预字段与分组不符")
        _require(_within(len(choice.rejected_attempts), audit.budget.max_reselect), "重选次数超限")
        _require(len(choice.rejected_attempts) == len(choice.rejected_proposals) and
                 all(type(p) is choice_type(group) for p in choice.rejected_proposals),
                 "重选与原提交方案或机制不一致")
        board = shared_facts(shared, history)
        traces = trace.retrieval_traces_by_role
        _require(counts.items() <= row.retrieval_counts.items(), "专科检索未关联到当版之前的实际调用")
        chair_start = row.retrieval_counts.get("chair", 0)
        chair_end = (audit.states[number].retrieval_counts.get("chair", 0)
                     if number < n else audit.final_retrieval_start)
        _require(chair_start <= chair_end <= audit.final_retrieval_start,
                 "综合不得撤回已有检索记录或预用终判检索")
        for role, count in row.retrieval_counts.items():
            _require(0 <= count <= len(traces.get(role, [])) and
                     (not previous or count >= previous.retrieval_counts.get(role, 0)), "检索范围异常")
        before = {k: traces.get(k, [])[:count] for k, count in row.retrieval_counts.items()}
        guides = passages(shared, history, row, [r for r in audit.reopened if r.state_version < number],
                          before, previous=previous)
        claims = [*row.ordered_diagnoses, row.synthesis.established_phenotype]
        _require(all(c.chunk_id in guides and c.document_name == guides[c.chunk_id]["document"]
                     for claim in claims if claim for c in claim.cited_guidelines),
                 "诊断引用超出当版授权的原文")
        _require(row.guideline_ids == sorted(guides), "团队指南引用范围与版本不符")
        approved = visible_sources(shared, history, board, guides, previous)
        _require(row.facts == board and row.source_groups == source_groups(shared, history)
                 and row.source_ids == approved
                 and row.activity_ids == [a.id for a in history], "团队原文、来源或已执行活动与当时可见范围不符")
        _require(set(board) <= (set(shared.source_facts) | {o.obs_id for o in raw if is_usable_observation(o)}
                              | ({trace.ct_quant.obs_id} if trace.ct_quant else set())), "患者依据在本版不可用")
        recent = [a for a in history if a.state_version == number - 1]
        validate_state(row, previous, recent, shared.active_specialties, board, row.source_ids,
                       revision=bool(previous and audit.choices[number-2].proposal.revision))
        check_synthesis(row, shared, board, guides, row.source_groups)
        _require(row.changes == changes_since(previous, row, board), "前后判断和证据变化记录不一致")
        _require(row.lost_support == lost_support(previous, row), "前后依据变化不一致")
        conflict_map = {c.conflict_id: c for c in row.synthesis.updated_conflicts}
        for c in shared.conflicts:
            new = conflict_map.get(c.conflict_id)
            _require(new and new.is_core == c.is_core and new.topic == c.topic, "原分歧消失或核心属性变化")
        shared.conflicts = row.synthesis.updated_conflicts
        review = None
        if group.feedback:
            review = audit.reviews[number-1]
            _require(review.before == (number-1 or None) and review.after == number, "监控版本错误")
            validate_review(review, row, previous)
            _require(review.results == {f.id: f.result() for f in review.findings}, "监控判据汇总错误")
        proposal = choice.proposal
        remaining = None if audit.budget.max_batches is None else audit.budget.max_batches - (number - 1)
        tasks = validate_choice(proposal, row, review, remaining, audit.budget.strategies, audit.max_ct_probes)
        batch = [a for a in audit.activities if a.state_version == number]
        _require(choice.activity_ids == [a.id for a in batch], "行动未关联到实际选择")
        validate_tasks(tasks, shared=shared, enabled=audit.budget.strategies,
                       issue_ids={i.id for i in row.issues if i.status == "open"}, history=history,
                       judgment=row.model_dump(mode="json"), raw_ct=raw)
        verify_batch(tasks, batch, version=number, shared=shared, history=history,
                     judgment=row.model_dump(mode="json"), raw_ct=raw, views=views,
                     retrievals=trace.retrieval_traces_by_role, ct_series=trace.ct_series,
                     raw_ct_all=trace.raw_ct_observations, all_activities=audit.activities)
        for a in batch:
            for role, indices in a.retrievals.items():
                _require(all(0 <= i < len(trace.retrieval_traces_by_role.get(role, [])) for i in indices),
                         "不存在所引检索记录")
            _require(all(ct[fid].query_id == a.id for fid in a.observations), "调阅所属问题不符")
            raw.extend(ct[fid] for fid in a.observations)
        chair_indices = [i for a in batch for i in a.retrievals.get("chair", ())]
        _require(chair_indices == list(range(chair_start, chair_start + len(chair_indices)))
                 and chair_start + len(chair_indices) <= chair_end,
                 "主持人行动检索与前后综合不符")
        for role, start in counts.items():
            used = {i for a in batch for i in a.retrievals.get(role, ())}
            _require(used == set(range(start, start + len(used))), "专科检索不可来自其他批次")
            counts[role] += len(used)
        queries = [q for a in batch for q in a.queries]
        responses = [r for a in batch for r in a.responses]
        updates = {k: v for a in batch for k, v in a.opinion_updates.items()}
        if queries:
            rnd = rounds.get(number)
            _require(rnd and rnd.dispatched_queries == queries and rnd.responses == responses
                     and rnd.opinion_updates == updates, "实际核查与逐项回执不一致")
            shared.arbitration_rounds.append(rnd)
        shared.latest_opinions.update(updates)
        history.extend(batch)
        if proposal.stop_reason and number < n:
            reopened.append(number)
        previous = row
    _require(all(n == len(trace.retrieval_traces_by_role.get(role, [])) for role, n in counts.items()),
             "存在未关联到专科或行动的检索")
    _require(audit.activities == history and trace.arbitration_rounds == shared.arbitration_rounds
             and shared.latest_opinions == trace.latest_opinions, "实际署名或活动与历史不符")
    _require(reopened == [r.state_version for r in audit.reopened] and proposal.stop_reason == audit.stop_reason
             and proposal.resource_limited == (audit.stop_kind == "resource_limited"), "缺少终判回流或结束依据")
    _require(merge(previous, shared) == trace.merged_evidence, "最终证据与受审版本不符")
