"""专科事实核实。先回查本组既有答复，再按实际可见资料派发、转交和恢复。"""

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
import json

from agents.specialist_runtime import (
    collect_opinion_fact_ids, collect_valid_chunks_by_id, targeted_query_payload,
    opinion_chunk_ids, recheck_history,
)
from mdd_orchestrator.chair import reassessment_queries
from mdd_orchestrator.strategy_materials import digest
from schemas.mdd_state import ArbitrationRoundRecord, TargetedQuery
from schemas.strategies import Activity, RecipientInput
from tools.ct_input import DicomSeriesInfo
from tools.ct_metadata import ct_view_status, describe_ct_views, is_usable_observation, visual_review_scope


def fact_task(task):
    return task.method == "verify" and task.owner != "chair"


def prepare(task, key, shared):
    # 模型仅可指定相关材料的编号。传给影像的背景始终由程序逐项提取。
    clinical = sorted(set(task.sources).intersection(shared.source_facts))
    return TargetedQuery(
        query_id=key, target_specialty=task.owner, intent=task.intent,
        question=task.question, context_fact_ids=clinical if task.owner == "radiology" else [],
        objective_context="\n".join(f"[{fid}] {shared.source_facts[fid]}" for fid in clinical)
        if task.owner == "radiology" else ("相关记录 " + "、".join(clinical) if clinical else ""),
        required_ct_view=task.required_ct_view, quantitative_only=task.quantitative_only,
        reassess_by=task.reassess_by,
    )


def previous(query, task, history):
    """不同调阅条件、补充材料或后续署名变化可引发新核查。复用时始终指向原答。"""
    for i in reversed(range(len(history))):
        prior = history[i]
        if prior.reused_from or not fact_task(prior.task) or prior.task.owner != task.owner:
            continue
        original, reply = prior.queries[0], prior.responses[0]
        if not query.can_reuse(original, reply) or set(prior.task.sources) != set(task.sources):
            continue
        if any(
            task.owner in item.opinion_updates or task.owner == "radiology" and item.observations
            for item in history[i + 1:] if item.state_version > prior.state_version
        ):
            break
        delivered = {
            q.target_specialty for item in history[i:]
            if item == prior or item.reused_from == prior.id
            for q in item.queries
        }
        extra = [s for s in query.reassess_by if s not in delivered] if reply.status in ("confirmed", "excluded") else []
        return prior, extra
    return None, list(query.reassess_by)


def _forward(prior, query, answer, recipients):
    if not recipients:
        return []
    if prior:
        query, answer = prior.queries[0], prior.responses[0]
    origin = query.model_copy(update={"reassess_by": recipients})
    return reassessment_queries(origin, answer, set())


def _scope(roles, views, raw_ct, quant):
    """仅留编号。影像原始问答、私有病历等按编号在本组 Trace 中回读。"""
    result = set()
    for role in roles:
        if role == "radiology":
            result.update(r.obs_id for r in raw_ct)
            if quant:
                result.add(quant.obs_id)
        elif role == "pathology":
            result.update(f.fact_id for f in views.pathology_view.pathology_facts)
        else:
            result.update(f.fact_id for f in getattr(views, f"{role}_view").clinical_facts)
    return result


def recipient_inputs(batches, shared, raw_ct, views, ct_series):
    """按专科记录整次调用，排除由目录直接回答的影像请求，保留实际传递顺序。"""
    result = {}
    for role, batch in batches.items():
        queries = [q for q in batch if not (
            q.required_ct_view and ct_view_status(ct_series, q.required_ct_view, raw_ct)[0] == "not_provided"
        )]
        if not queries:
            continue
        if role not in shared.latest_opinions:
            raise ValueError("不存在接收该次核查的专科")
        ids = _scope([role], views, raw_ct, shared.ct_quant)
        for query in queries:
            ids.update(query.context_fact_ids)
            if query.source_specialties:
                # 只有程序生成的跨科转交带来源科室，其引用可读但不可改成本科新增事实。
                payload = json.loads(query.objective_context)
                if not isinstance(payload, dict) or not isinstance(payload.get("依据"), list):
                    raise ValueError("专科转交缺少原答复出处")
                ids.update(payload["依据"])
        private = getattr(views, f"{role}_view").model_dump(mode="json")
        if role == "radiology":
            private["observations"] = {
                r.obs_id: (r.prompt, r.text, is_usable_observation(r), getattr(r, "series_ref", None)) for r in raw_ct
            }
        # metacognition-2 的收件材料摘要固定使用此编码，不随模型输入空白变化。
        recorded = json.dumps(targeted_query_payload(queries), ensure_ascii=False, indent=2)
        contents = [sorted(ids), private, recorded, shared.latest_opinions[role].model_dump()]
        result[role] = RecipientInput(
            query_ids=[q.query_id for q in queries], material_ids=sorted(ids), material_digest=digest(contents),
        )
    return result


def _summary(key, task, queries, responses, shared, prior, packets):
    recipients = {
        q.target_specialty: packets[q.target_specialty] for q in queries
        if q.target_specialty in packets and q.query_id in packets[q.target_specialty].query_ids
    }
    catalog_only = bool(not prior and task.required_ct_view and task.owner not in recipients)
    original = {role: shared.latest_opinions[role] for role in recipients}
    ids = sorted({fid for item in recipients.values() for fid in item.material_ids})
    limitations = [r.answer for r in responses if r.status in ("not_recorded", "limited_by_exam")]
    parent = prior.responses[0] if prior else responses[0]
    if task.reassess_by and parent.status not in ("confirmed", "excluded"):
        limitations.append("原答复未能确认或排除该项，未作为实证转交。")
    payload = {role: packet.material_digest for role, packet in recipients.items()}
    return dict(
        id=key, task=task, material_ids=ids, material_digest=digest(payload), prior_opinions=original,
        queries=queries, responses=responses, limits=limitations, reused_from=prior.id if prior else None,
        catalog_only=catalog_only, recipient_inputs=recipients,
    )


def _verify_guidelines(activity, reply, log, blocked, retrieval_counts):
    role = reply.target_specialty
    indices = activity.retrievals.get(role, [])
    if any(i < 0 or i >= len(log) or i in blocked for i in indices):
        raise ValueError("复核关联了不可见的检索记录")
    start = retrieval_counts.get(role, 0) if retrieval_counts is not None else None
    if start is not None and indices != list(range(start, start + len(indices))):
        raise ValueError("本次复核的指南检索索引与批前版本不符")
    history = [row for i, row in enumerate(log) if i not in blocked and i not in indices
               and (start is None or i < start)]
    prior = activity.prior_opinions.get(role)
    visible = recheck_history(prior, history) if prior else []
    visible.extend(log[i] for i in indices)
    chunks = collect_valid_chunks_by_id(visible)
    cited = set(reply.cited_chunk_ids)
    if update := activity.opinion_updates.get(role):
        cited.update(opinion_chunk_ids(update))
        if any(c.chunk_id not in chunks or chunks[c.chunk_id].document_name != c.document_name
               for c in update.cited_guidelines):
            raise ValueError("复核署名与实际可见的指南原文不符")
    if cited - chunks.keys():
        raise ValueError("回执或复核署名引用了本次不可见的指南")


def verify_queries(activity, shared, history, raw_ct, views, batch_observations, ct_series, packets,
                   ct_records, retrievals, future_indices, *, retrieval_counts):
    """复核实际接收科、前置答复、转交原文及材料范围。"""
    task = activity.task
    query = prepare(task, activity.id, shared)
    prior, extra = previous(query, task, history)
    if not prior and not activity.responses:
        raise ValueError("缺少来源核查答复")
    answer = prior.responses[0] if prior else activity.responses[0]
    queries = ([] if prior else [query]) + _forward(prior, query, answer, extra)
    expected = _summary(activity.id, task, queries, activity.responses, shared, prior, packets)
    if any(getattr(activity, key) != value for key, value in expected.items()):
        raise ValueError("核查材料、转交或原署名与本组批前状态不一致")
    if set(activity.opinion_updates) - set(activity.prior_opinions):
        raise ValueError("存在未接收任务的专科修订")
    if [q.query_id for q in queries] != [r.query_id for r in activity.responses]:
        raise ValueError("核查回执顺序与原任务不符")
    if activity.catalog_only and (answer.status != "limited_by_exam" or answer.supporting_fact_ids):
        raise ValueError("仅凭目录不能确认或排除影像所见")
    for reply in activity.responses:
        if not reply.answer.strip() or reply.status in ("confirmed", "excluded") and (
            not reply.supporting_fact_ids or set(reply.supporting_fact_ids).intersection(shared.pending_facts)
        ):
            raise ValueError("回执须有正文，确认与排除须有已回报的直接依据")
        role = reply.target_specialty
        if retrievals is not None:
            _verify_guidelines(activity, reply, retrievals.get(role, ()), future_indices.get(role, set()),
                               retrieval_counts)
        allowed = _scope([role], views, raw_ct, shared.ct_quant)
        if role == "radiology":
            allowed -= {r.obs_id for r in raw_ct if not is_usable_observation(r)}
            allowed.update(batch_observations)
            if reply.status in ("confirmed", "excluded"):
                cited = set(reply.supporting_fact_ids)
                if task.required_ct_view:
                    status, series = ct_view_status(ct_series, task.required_ct_view, raw_ct)
                    if status in ("not_provided", "not_annotated", "suspected"):
                        raise ValueError("本次目录不能证明所需时相或体位")
                    if task.quantitative_only:
                        quant_series = shared.ct_quant.series if shared.ct_quant else None
                        if not isinstance(quant_series, DicomSeriesInfo) or quant_series.parameters.reference not in series:
                            raise ValueError("定量原始序列不符合调阅条件")
                    else:
                        cited &= {fid for fid, rec in ct_records.items() if getattr(rec, "series_ref", None) in series}
                        if not cited:
                            raise ValueError("回答未引用所指定时相或体位的观察")
                if task.quantitative_only:
                    if not shared.ct_quant or cited != {shared.ct_quant.obs_id}:
                        raise ValueError("定量核查只能引用实际测量")
                elif (task.intent == "verify_conflict" or cited <= batch_observations) and not cited.intersection(
                    activity.observations
                ):
                    raise ValueError("复核须引用本问题的实际新增观察")
        update = activity.opinion_updates.get(role)
        if update and (update.specialty != role or update.case_id != views.case_id):
            raise ValueError("复核修订的署名或来源错误")
        refs = set(reply.supporting_fact_ids)
        if update:
            if set(collect_opinion_fact_ids(update)).intersection(shared.pending_facts):
                raise ValueError("待回报资料不能作为专科更新的依据")
            refs.update(collect_opinion_fact_ids(update))
        if refs - allowed:
            raise ValueError("回执或署名引用了本科不可见的材料")


def dispatch(checks, version, state, history, retriever, ct_session, max_ct_probes, role_models, role_configs, on_progress):
    from mdd_orchestrator.workflow import _run_recheck_for_specialty

    shared = state["shared_state"]
    views, raw_ct = state["case_views"], list(state.get("raw_ct_observations", []))
    traces, calls = state["retrieval_traces_by_role"], state["recheck_calls_by_specialty"]
    plan, grouped, related = {}, defaultdict(list), {key: [] for key in checks}
    answers, updates, retrievals, probes = {}, {}, {}, []
    for key, task in checks.items():
        query = prepare(task, key, shared)
        prior, extra = previous(query, task, history)
        plan[key] = (prior, query, extra)
        if not prior:
            grouped[task.owner].append(query)
            related[key].append(query)

    sent = {}

    def run(batch):
        if not batch:
            return
        sent.update(batch)
        with ThreadPoolExecutor(max_workers=len(batch)) as pool:
            futures = {
                role: pool.submit(
                    copy_context().run, _run_recheck_for_specialty, role, case_views=views,
                    prior_opinion=shared.latest_opinions[role],
                    prior_ct_trace=raw_ct,
                    prior_retrieval_trace=recheck_history(shared.latest_opinions[role], traces.get(role, [])),
                    queries=queries,
                    ct_series=state.get("ct_series"), ct_quant=shared.ct_quant,
                    ct_session=ct_session if role == "radiology" else None, retriever=retriever,
                    max_ct_probes=max_ct_probes, role_models=role_models, role_configs=role_configs,
                    on_progress=on_progress,
                )
                for role, queries in batch.items()
            }
            for role, future in futures.items():
                response = future.result()
                replies = response.result.responses
                if sorted((q.query_id, q.target_specialty) for q in batch[role]) != sorted(
                    (r.query_id, r.target_specialty) for r in replies
                ):
                    raise ValueError("回执与派发的问题或接收专科不对应")
                answers.update({r.query_id: r for r in replies})
                if getattr(response, "catalog_only", False):
                    continue
                calls[role] = calls.get(role, 0) + 1
                if response.result.updated_opinion != shared.latest_opinions[role]:
                    updates[role] = response.result.updated_opinion
                if response.retrieval_trace:
                    log = traces.setdefault(role, [])
                    start = len(log)
                    log.extend(response.retrieval_trace)
                    retrievals[role] = list(range(start, len(log)))
                if role == "radiology":
                    probes.extend(response.ct_trace)
                    state["radiology_recheck_queries"].extend(batch[role])
                    state["radiology_recheck_responses"].extend(replies)

    if any(extra for _, _, extra in plan.values()):
        run({s: grouped.pop(s) for s in ("radiology", "pathology") if s in grouped})
        for key, (prior, query, extra) in plan.items():
            for forwarded in _forward(prior, query, answers.get(key), extra):
                grouped[forwarded.target_specialty].append(forwarded)
                related[key].append(forwarded)
    run(grouped)
    packets = recipient_inputs(sent, shared, raw_ct, views, state.get("ct_series"))
    activities = {}
    for key, task in checks.items():
        queries = related[key]
        summary = _summary(
            key, task, queries, [answers[q.query_id] for q in queries], shared, plan[key][0], packets,
        )
        recipients = summary["prior_opinions"]
        activities[key] = Activity(
            **summary, state_version=version,
            observations=[r.obs_id for r in probes if r.query_id == key],
            retrievals={r: v for r, v in retrievals.items() if r in recipients},
            opinion_updates={r: v for r, v in updates.items() if r in recipients},
        )
    if probes:
        state["raw_ct_observations"].extend(probes)
        state["ct_probes_pass2"] += sum(1 for r in probes if r.kind == "probe")
        series = state.get("ct_series")
        shared.ct_availability = describe_ct_views(series, state["raw_ct_observations"])
        if series:
            shared.visual_review_scope = visual_review_scope(series, state["raw_ct_observations"])
    if answers:
        shared.latest_opinions = {**shared.latest_opinions, **updates}
        shared.arbitration_rounds.append(ArbitrationRoundRecord(
            round_index=version, conflicts=shared.conflicts, opinion_updates=updates,
            dispatched_queries=[q for activity in activities.values() for q in activity.queries],
            responses=[r for activity in activities.values() for r in activity.responses],
        ))
    return activities
