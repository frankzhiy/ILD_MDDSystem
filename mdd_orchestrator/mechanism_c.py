"""C 根据真实答复和未决问题，决定是否把受影响的判断交还原专科。"""

from collections import defaultdict
import json
from pathlib import Path

from pydantic_ai import Agent, ModelRetry, UsageLimits

from agents.specialist_runtime import collect_opinion_fact_ids, managed_specialist_model, reference_choices
from llm.client import run_agent_sync
from mdd_orchestrator.discussion import replies
from schemas.case_views import CaseViews
from schemas.belief import BeliefAudit
from schemas.deliberation import (
    Dependency, RecordedDisposition, TrackedDisposition,
    Disposition, Event, FreshReview, PremiseCheck, PremiseChecks, PremiseResolution, RevisionAudit, RevisionPlan,
)
from schemas.mdd_state import QueryResponse, SharedMDDState, TargetedQuery
from schemas.specialist_opinion import DifferentialCandidate


def discussion_inputs(state: SharedMDDState) -> tuple[dict[str, Event], dict[str, str]]:
    """答复按真实来源去重。受限或未记载仍可限制先前推断。"""
    events, claims = {}, {}
    for key, q, answer, origin in replies(state):
        if origin:
            if q.target_specialty not in events[origin].delivered:
                events[origin].delivered.append(q.target_specialty)
            events[origin].feedback[q.target_specialty] = answer.model_dump_json(exclude_defaults=True)
            continue
        events[key] = Event(
            kind="reply",
            query_id=q.query_id,
            role=q.target_specialty,
            question=q.question,
            status=answer.status,
            content=answer.answer or "无答复正文",
            facts=answer.supporting_fact_ids,
            requested=q.reassess_by,
        )
    for event in events.values():
        if event.role in ("radiology", "pathology") and (
            event.status in ("limited_by_exam", "not_recorded") or event.facts
        ):
            event.eligible = [
                r
                for r in ("pulmonology", "rheumatology")
                if r in state.active_specialties and r in state.latest_opinions and r not in event.delivered
            ]
    for conflict in state.conflicts:
        if not conflict.resolved:
            events[f"conflict.{conflict.conflict_id}"] = Event(
                kind="conflict", content=conflict.model_dump_json(exclude_defaults=True)
            )
    for fid, description in state.pending_facts.items():
        events[f"pending.{fid}"] = Event(kind="pending", content=description)
    for role, op in sorted(state.latest_opinions.items()):
        for index, gap in enumerate(op.evidence_gaps, 1):
            if not gap.is_pending:
                events[f"gap.{role}.{index}"] = Event(
                    kind="gap",
                    role=role,
                    content=f"{gap.item}　{gap.reason_needed}",
                )
        # 署名摘要也可包含未列为候选的独立判断。
        earlier = [("initial", state.initial_opinions.get(role))]
        earlier.extend(
            (f"round{rnd.round_index}", rnd.opinion_updates[role])
            for rnd in state.arbitration_rounds
            if role in rnd.opinion_updates
        )
        if earlier[-1][1] == op:
            earlier.pop()
        for version, opinion in [*earlier, ("latest", op)]:
            if opinion is None:
                continue
            prefix = f"{role}.{version}"
            claims[prefix] = opinion.clinical_summary
            for n, d in enumerate(opinion.differential_diagnoses, 1):
                claims[f"{prefix}.{n}"] = d.model_dump_json(exclude_defaults=True)
    return events, claims


def validate_plan(plan: RevisionPlan, events: dict[str, Event], claims: dict[str, str]) -> None:
    seen = set()
    for item in plan.dependencies:
        pair = (item.event, item.claim)
        if item.event not in events or item.claim not in claims or pair in seen:
            raise ModelRetry("依赖关系须引用真实事件和原判断，同一组合只列一次。")
        seen.add(pair)
        event = events[item.event]
        if item.action == "reassess" and item.claim.split(".")[0] not in event.eligible:
            raise ModelRetry(f"{item.event} 只能向尚未收到答复的 eligible 科室复议。")
    affected = {event for event, _ in seen}
    rest = set(plan.unchanged)
    if affected & rest or affected | rest != set(events) or len(rest) != len(plan.unchanged):
        raise ModelRetry(f"unchanged 应为其余事件 {sorted(set(events) - affected)}，每项一次。")


def _routes(belief: BeliefAudit, events: dict[str, Event]) -> list[Dependency]:
    """按派发前已绑定的主张传播。已回传、仅行动改变的路径交给主持人，不重复派发。"""
    result = []
    effects = {"reinforce": "strengthen", "weaken": "weaken", "withdraw": "challenge", "limit": "restrict"}
    for row in belief.updates:
        if not row.route:
            continue
        event = events[row.event]
        exp = row.expected
        clinical = row.effect != "unchanged" or exp.strength != "stable" or exp.relation != "stable"
        reassess = clinical and row.role in event.eligible
        action = "reassess" if reassess else ("await" if exp.action == "wait" and not clinical else "integrate")
        result.append(Dependency(
            event=row.event, claim=row.claim, action=action,
            effect=effects.get(row.effect, "unresolved"),
            reason=f"待核对的前提为{row.premise}。答复状态为 {event.status}，按答复原文核实范围。",
            consequence=f"条件预期（非事实）为{exp.reason}。"
                        + ("请原科复核。" if reassess else "结合现有材料裁决，不重复追问。"),
        ))
    return result


def record_shifts(belief: BeliefAudit, updates: list[TrackedDisposition]) -> list[RecordedDisposition]:
    expected = {(u.event, u.claim): u.expected for u in belief.updates if u.route}
    result = []
    for u in updates:
        exp = expected.get((u.event, u.claim))
        deviations = [
            axis for axis in ("strength", "relation", "action")
            if exp and getattr(exp, axis) not in ("reassess", getattr(u.shift, axis))
        ]
        result.append(RecordedDisposition(**u.model_dump(exclude={"deviations"}), deviations=deviations))
    return result


def verify_propagation(audit: RevisionAudit | None, belief: BeliefAudit) -> None:
    if not audit:
        raise ValueError("缺少判断更新记录")
    bound = {u.event for u in belief.updates}
    if not bound.issubset(audit.events):
        raise ValueError("缺少已绑定的回执")
    if [d for d in audit.plan.dependencies if d.event in bound] != _routes(belief, audit.events):
        raise ValueError("预先绑定的判断与实际复议范围不符")
    try:
        validate_plan(audit.plan, audit.events, audit.claims)
        for updates in (audit.merge, audit.decision):
            verify_updates(audit, updates)
            if any(not isinstance(u, RecordedDisposition) for u in updates) or record_shifts(belief, updates) != updates:
                raise ValueError("缺少诊断、强度或行动更新，或偏离预期记录不符")
    except ModelRetry as exc:
        raise ValueError(str(exc)) from exc


def plan_revision(state: SharedMDDState, *, model=None, config=None, on_progress=None) -> RevisionAudit:
    all_events, claims = discussion_inputs(state)
    # 与预测相连的回执由程序精确路由。未预见的事件、缺口与未决分歧仍独立审阅。
    bound = {u.event for u in state.belief.updates} if state.belief else set()
    events = {k: e for k, e in all_events.items() if k not in bound}
    if not events or not claims:
        plan = RevisionPlan(
            dependencies=[], unchanged=list(events), stop_reason="没有可配对的变化事件与既有判断。"
        )
    else:
        with managed_specialist_model("independent", model, config) as (resolved, params):
            agent = Agent(
                resolved,
                output_type=RevisionPlan,
                retries=params.max_retries,
                capabilities=[
                    reference_choices("claim", choices=claims),
                    reference_choices("event", "unchanged", choices=events),
                ],
                system_prompt=Path(__file__).with_name("prompts").joinpath("revision.md").read_text(),
            )

            @agent.output_validator
            def check(result: RevisionPlan) -> RevisionPlan:
                validate_plan(result, events, claims)
                return result

            payload = {
                "claims": claims,
                "events": {k: v.model_dump(exclude_none=True) for k, v in events.items()},
                "ct_availability": state.ct_availability,
            }
            plan = run_agent_sync(
                agent,
                json.dumps(payload, ensure_ascii=False),
                usage_limits=UsageLimits(request_limit=params.max_retries + 1),
                model_settings=params.model_settings(),
                label="independent:revision",
                on_progress=on_progress,
            ).output
    if bound:
        routes = _routes(state.belief, all_events)
        affected = {d.event for d in routes}
        plan = RevisionPlan(
            dependencies=routes + plan.dependencies,
            unchanged=sorted(bound - affected) + plan.unchanged,
            stop_reason=state.belief.stop_reason + (f"其余事件的处理依据为{plan.stop_reason}" if events else ""),
        )
    validate_plan(plan, all_events, claims)
    return RevisionAudit(events=all_events, claims=claims, plan=plan)


def _cited_records(views: CaseViews, role: str, claims: dict[str, str]) -> dict[str, str]:
    """原判断可以早于当前署名。只投影该版本实际所引、接收科原本可见的已回报记录。"""
    view = {"pulmonology": views.pulmonology_view, "rheumatology": views.rheumatology_view}[role]
    cited = set()
    for ref, value in claims.items():
        if ref.split(".")[0] != role:
            raise ValueError("复议只能附本科原判断")
        if ref.count(".") == 2:
            candidate = DifferentialCandidate.model_validate_json(value)
            cited.update(candidate.supporting_fact_ids)
            cited.update(candidate.opposing_fact_ids)
    return {
        f.fact_id: f.content for f in view.clinical_facts
        if f.fact_id in cited and f.polarity != "pending"
    }


def revision_queries(
    state: SharedMDDState, audit: RevisionAudit, *, views: CaseViews | None = None,
    process_review: bool = False,
) -> list[TargetedQuery]:
    """每项来源每科只送一次。只转交实际材料及该科自己的判断，隔离评审建议。"""
    validate_plan(audit.plan, audit.events, audit.claims)
    if views is not None and views.case_id != state.case_id:
        raise ValueError("复议与临床视图病例不符")
    owners = defaultdict(list)
    for dep in audit.plan.dependencies:
        if dep.action == "reassess":
            owners[dep.event, dep.claim.split(".")[0]].append(dep.claim)
    used = {q.query_id for rnd in state.arbitration_rounds for q in rnd.dispatched_queries}
    used.update(state.source_facts)
    used.update(state.pending_facts)
    result = []
    for (key, role), refs in sorted(owners.items()):
        e = audit.events[key]
        qid = f"rev.{key}.{role}"
        while qid in used:
            qid += ".review"
        used.add(qid)
        context = {
            "来源问题": e.query_id,
            "核查内容": e.question,
            "结论": e.status,
            "答复": e.content,
            "依据": e.facts,
            "本科既有判断": {k: audit.claims[k] for k in refs},
        }
        question = "结合这份答复，原判断中的哪些依据仍然成立？说明保留或修订的理由，并同步本科意见。受限或未记录只说明证据边界。"
        if views is not None:
            context["本科所引病历原文"] = _cited_records(views, role, context["本科既有判断"])
            question = (
                "这份答复实际改变了原判断的哪个前提？对照本科记录，分清新核实的内容、未改变的原始条件及仍待查的部分。"
                "检查受限或未记录只说明证据边界。套用判据时分别写明患者原始表述与所需条件，"
                "保留事件、时间、数值、单位及近似程度，不能由判据反推病程或测量值。"
                "说明维持或修订判断的理由、哪些行动受影响，并同步本科意见。"
            )
        if process_review:
            question += (
                "若涉及相对取舍，请对照本科复议前的实际判断。分别说清单项把握、与主要对手的次序、行动条件。"
                "哪条原依据被补足、撤销或纠正了？共同表现对双方新增的支持是否相同？"
                "若原来就有误请纠正。若原先未排先后请如实说明。不要从行动必须等待推断诊断也须等待。"
            )
        result.append(
            TargetedQuery(
                query_id=qid,
                target_specialty=role,
                source_specialties=[e.role],
                question=question,
                objective_context=json.dumps(context, ensure_ascii=False),
            )
        )
    return result


def verify_updates(audit: RevisionAudit, updates: list[Disposition]) -> None:
    required = {(d.event, d.claim) for d in audit.plan.dependencies}
    if {(i.event, i.claim) for i in updates} != required or len(updates) != len(required):
        raise ModelRetry(f"请逐项交代下列依赖的处理及行动条件，每项一次 {sorted(required)}。")


def premise_inputs(
    state: SharedMDDState, views: CaseViews,
    queries: list[TargetedQuery], responses: list[QueryResponse],
) -> dict:
    """只核对复议回执能否从本次答复和本科所引病历推出，隔离评估者建议与其他科意见。"""
    if views.case_id != state.case_id:
        raise ValueError("复议与临床视图病例不符")
    answers = {(r.query_id, r.target_specialty): r for r in responses}
    if len(answers) != len(responses):
        raise ValueError("复议回执重复")
    items = {}
    for q in queries:
        if q.query_id in items or (q.query_id, q.target_specialty) not in answers:
            raise ValueError("复议回执与派发不符")
        context = json.loads(q.objective_context)
        role = q.target_specialty
        reply = answers.pop((q.query_id, role))
        prior = state.latest_opinions[role]
        selected = context["本科所引病历原文"]
        if selected != _cited_records(views, role, context["本科既有判断"]):
            raise ValueError("复议所附原文与接收科视图不一致")
        # 同一次问诊常分为主诉和逐项记录，不能只看一个候选的局部引用。
        visible = {"pulmonology": views.pulmonology_view, "rheumatology": views.rheumatology_view}[role]
        cited = set(collect_opinion_fact_ids(prior)) | set(reply.supporting_fact_ids) | set(selected)
        items[q.query_id] = {
            "本科此前判断": context["本科既有判断"],
            "本科此前摘要": prior.clinical_summary,
            "原答复状态": context["结论"],
            "原答复": context["答复"],
            "所引病历": {
                f.fact_id: f.content for f in visible.clinical_facts
                if f.fact_id in cited and f.polarity != "pending"
            },
            "复议答复": reply.answer,
        }
    if answers:
        raise ValueError("多余的复议回执")
    return items


def verify_checks(items: dict, checks: list[PremiseCheck]) -> None:
    if len(items) != len(checks) or set(items) != {x.query_id for x in checks}:
        raise ModelRetry("每个实际复议问题核对一次。")
    for check in checks:
        item = items[check.query_id]
        concern = check.concern
        if concern is None:
            continue
        if concern.statement not in item["复议答复"] or not any(
            concern.source in s for s in [item["原答复"], *item["所引病历"].values()]
        ):
            raise ModelRetry(
                f"{check.query_id} 的 statement 和 source 须分别逐字摘录自该条复议答复、原答复或所引病历，保留标点和空格。"
            )


def check_premises(
    state: SharedMDDState, views: CaseViews, queries: list[TargetedQuery], responses: list[QueryResponse],
    *, model=None, config=None, on_progress=None,
) -> list[PremiseCheck]:
    items = premise_inputs(state, views, queries, responses)
    if not items:
        return []
    with managed_specialist_model("independent", model, config) as (resolved, params):
        agent = Agent(
            resolved, output_type=PremiseChecks, retries=params.max_retries,
            capabilities=[reference_choices("query_id", choices=items)],
            system_prompt=Path(__file__).with_name("prompts").joinpath("premises.md").read_text(),
        )

        @agent.output_validator
        def check(result: PremiseChecks) -> PremiseChecks:
            verify_checks(items, result.checks)
            return result

        result = run_agent_sync(
            agent, json.dumps(items, ensure_ascii=False),
            usage_limits=UsageLimits(request_limit=params.max_retries + 1),
            model_settings=params.model_settings(), label="independent:premises", on_progress=on_progress,
        ).output
    verify_checks(items, result.checks)
    return result.checks


def verify_resolutions(audit: RevisionAudit, resolutions: list[PremiseResolution]) -> None:
    required = {c.query_id for c in audit.checks if c.concern}
    if len(resolutions) != len(required) or {r.review_id for r in resolutions} != required:
        raise ModelRetry(f"只需核对实际提出的复议疑点，每项一次 {sorted(required)}。")


def independent_material(state: SharedMDDState, records: dict[str, str]) -> dict:
    """只读已共享观察、可选解释的名称和疑点引文，不给原排序、主持人结论或建议方向。"""
    audit = state.revision
    assert audit is not None
    observations = {}
    options = set()
    for role, opinion in sorted(state.latest_opinions.items()):
        for i, obs in enumerate(opinion.objective_findings, 1):
            facts = [fid for fid in obs.supporting_fact_ids if fid not in state.pending_facts]
            if facts and len(facts) == len(obs.supporting_fact_ids):
                observations[f"{role}.f{i}"] = {"text": obs.statement, "facts": facts}
        options.update(d.diagnosis for d in opinion.differential_diagnoses)
    for fid, text in sorted(records.items()):
        if fid not in state.pending_facts:
            observations[f"record.{fid}"] = {"text": text, "facts": [fid]}
    probes = {
        c.query_id: c.concern.model_dump(include={"statement", "source"})
        for c in audit.checks if c.concern
    }
    return {"observations": observations, "options": sorted(options), "probes": probes}


def verify_fresh_review(data: dict, review: FreshReview) -> None:
    observations = data["observations"]
    probes = data["probes"]
    if sorted(c.review_id for c in review.withdrawals) != sorted(probes):
        raise ModelRetry(f"只逐项回应实际 probes，各一次 {sorted(probes)}。")
    if review.forecast and set(review.forecast.observations) - observations.keys():
        raise ModelRetry("分流依据只选 observations 中实际给出的编号。")
    for row in review.withdrawals:
        if set(row.grounds) - observations.keys() or ((row.residual == "sufficient") != bool(row.grounds)):
            raise ModelRetry("撤去后仍有充分支持须引实际的另一项观察。其余情况 grounds 留空。")
        # 禁止把被撤去引文的原样转录或同一材料的另一条转录当独立证据。
        issue = probes[row.review_id]
        excluded = set()
        for entry in observations.values():
            if any(t in entry["text"] or entry["text"] in t for t in issue.values()):
                excluded.update(entry["facts"])
        if any(excluded.intersection(observations[k]["facts"]) for k in row.grounds):
            raise ModelRetry(f"{row.review_id} 不能将被撤去的原话或同来源记录作为独立 grounds。")


def review_without_ranking(state: SharedMDDState, records: dict, *, model=None, config=None, on_progress=None):
    data = independent_material(state, records)
    if not data["probes"] and not data["observations"]:
        return None
    with managed_specialist_model("independent", model, config) as (resolved, params):
        agent = Agent(
            resolved, output_type=FreshReview, retries=params.max_retries,
            system_prompt=Path(__file__).with_name("prompts").joinpath("withdrawal.md").read_text(),
            capabilities=[
                reference_choices("review_id", choices=data["probes"]),
                reference_choices("grounds", "observations", choices=data["observations"]),
            ],
        )

        @agent.output_validator
        def check(result: FreshReview) -> FreshReview:
            verify_fresh_review(data, result)
            return result

        result = run_agent_sync(
            agent, json.dumps(data, ensure_ascii=False), usage_limits=UsageLimits(request_limit=params.max_retries+1),
            model_settings=params.model_settings(), label="independent:withdrawal", on_progress=on_progress,
        ).output
    verify_fresh_review(data, result)
    return result
