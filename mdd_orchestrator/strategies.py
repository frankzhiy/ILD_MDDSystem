"""metacognition-2 策略目录、选择可行性、批次派发及回读。"""

from __future__ import annotations

from collections import defaultdict
import json
import re

from pydantic_ai import Agent, ModelRetry, RunContext, UsageLimits

from agents.specialist_runtime import (
    SpecialistRagDeps, infer_population_group, managed_specialist_model, reference_choices,
    validate_chunk_ids,
)
from llm.client import run_agent_sync
from mdd_orchestrator.chair import DEBIAS_QUERY_RE, _register_chair_rag_tool, compact_findings
from mdd_orchestrator.strategy_materials import (
    STANCE, analysis_input, digest, initial_patterns, names, role_sources, shared_facts,
)
from mdd_orchestrator.strategy_queries import dispatch, fact_task, prepare, previous, recipient_inputs, verify_queries
from tools.ct_metadata import is_usable_observation
from schemas.comparison import check_pattern_question, pattern_mentions
from schemas.strategies import (
    METHODS, RESULT_TYPES, Activity, Differential, Hypotheses, Method, Reading,
)


_KNOWLEDGE = {
    "verify": "核实一项事实、条件或指南。chair 回读已共享材料；另调原始资料交有权限的专科。"
              "冲突重查用 verify_conflict。影像可选时相或体位，纯实测核对用 quantitative_only。"
              "影像或病理实证影响临床判断时指定 reassess_by。未查、在途、受限不同于阴性。",
    "clarify": "判断层级不清或存在误述时，chair 对照原话与引用。仍有歧义才请原科解释本科意见，不新增事实。",
    "hypothesize": "现有解释覆盖不足时从病程与遗漏观察重新提出假设，可请相关科室重审。仅开放病因和病程解释，不增补影像模式。允许没有新解释。",
    "differentiate": "同一疑点有多个解释时，给出至少两个 hypotheses 名称并在同一材料上对照。可并存或无法区分。影像取舍须用 subject=pattern，只给初评编号或完整名称。",
    "premise": "重要判断依赖可疑依据时，由 chair 指定 withdraw 中暂时排除的事实编号，"
               "另开会话重算。保留其他独立支持和反证，假定撤去不证明原前提错误。",
}

_INSTRUCTIONS = {
    "verify": "沿时间、原文、观察范围核对这一项事实或诊断条件。明确肯定、否定均须有直接记录。"
              "待回报只填 pending_ids；记录缺失、未调阅、资料未提供、方法受限均需写明核对边界。",
    "clarify": "界定所问表述指向的对象、判断层次和适用范围。对照原始引用和可见的转述，区分误述与真正分歧。"
               "只有客观材料时只说明它能支持何种层次，不代他人表态。",
    "hypothesize": "从原始病程与未解释的观察重建可能的过程，必要时分别解释基础病变和近期变化。"
                   "每项新假设说明它多解释了什么、病例依据以及可削弱它的发现。无需扩大范围时允许空列表。",
    "differentiate": "在同一批材料上逐一对照 hypotheses 中的每个解释，列出支持和反证。"
                     "把共同相容的观察单列，指出真正区分解释的证据，允许并存或尚不能区分。",
    "premise": "在所给材料范围内重算解释次序、成立条件和行动条件。依据只能来自本次观察，"
               "未出现的材料不等于阴性。此次是条件性重算，不判断未给出的前提是否真实。",
}

_LEADING = re.compile(r"监控|预期答案|希望你|请(?:务必)?(?:支持|改判|赞同|认同)|多数(?:人|意见)|主持人(?:认为|倾向|希望)")


def catalog(enabled=METHODS) -> dict[Method, str]:
    return {key: _KNOWLEDGE[key] for key in enabled}


def _mode_name(text):
    return bool(pattern_mentions(text) and re.search(r"型$|模式$|^[a-z+/ -]+$", text, re.I))


def validate_tasks(tasks, *, shared, enabled, issue_ids, history, judgment=None, raw_ct=()):
    """调用前返回具体不可执行原因，交主持人在同版重选。"""
    board = shared_facts(shared, history)
    if len({t.id for t in tasks}) != len(tasks):
        raise ValueError("所选任务编号不能重复")
    seen = set()
    for t in tasks:
        if t.method not in enabled:
            raise ValueError("只能使用本次目录已开放的方法")
        if set(t.issue_ids) - set(issue_ids) or len(t.issue_ids) != len(set(t.issue_ids)):
            raise ValueError("每个任务须指明本次实际问题，每个编号一次")
        if t.owner != "chair" and (t.owner not in shared.active_specialties or t.owner not in shared.latest_opinions):
            raise ValueError("只能派发给本次实际参会的科室")
        if t.owner == "radiology" and not shared.has_hrct:
            raise ValueError("未提供影像，不能交影像科核查")
        patterns = initial_patterns(shared)
        if t.owner == "radiology" or t.subject == "pattern" or "影像模式" in t.question:
            check_pattern_question(t.question, patterns.values())
        if t.subject == "pattern":
            if not patterns or t.method == "hypothesize":
                raise ValueError("影像取舍须有初评候选，不能另提影像假设")
            if set(t.hypotheses) - patterns.keys() - {c.label for c in patterns.values()}:
                raise ValueError("影像对照只允许初评编号或完整候选名称")
            if t.independent and re.search(r"(?<![a-z])P[0-9]+", t.question, re.I):
                raise ValueError("独立重评问题不用带原排序的编号，候选另列")
        elif any(_mode_name(h) for h in t.hypotheses):
            raise ValueError("影像模式取舍请明确 subject=pattern 并引用初评候选")
        if set(t.sources + t.withdraw) - board.keys():
            raise ValueError("材料须选用当前已共享的事实编号，不能引用待回报资料或假设")
        if t.independent and t.owner != "chair":
            raise ValueError("独立重评由 chair 使用另行准备的客观材料")
        if t.method == "premise":
            if t.owner != "chair" or not t.withdraw:
                raise ValueError("检验关键前提须由 chair 指定暂时撤去的依据编号 withdraw")
        elif t.withdraw:
            raise ValueError("所选方法不能移除依据")
        if t.method != "premise" and (
            DEBIAS_QUERY_RE.search(t.question) or _LEADING.search(t.question)
            or t.independent and STANCE.search(t.question)
        ):
            raise ValueError("仅提交中立问题，勿透露各方立场、预期答案或诱导改判")
        if any(STANCE.search(h) for h in t.hypotheses):
            raise ValueError("假设仅可用不含立场的名称")
        if t.method == "differentiate" and len(names(t, shared)) < 2:
            raise ValueError("至少给出两项需对照的解释名称")
        if t.owner != "chair" and not (fact_task(t) and t.owner == "radiology"):
            if set(t.sources) - role_sources(shared, history, t.owner):
                raise ValueError("本科只能重审本科获准材料，转交影像或病理实证请在原核查中指定接收科室")
        if t.reassess_by and (
            not fact_task(t) or t.owner not in ("radiology", "pathology") or
            set(t.reassess_by) - set(shared.active_specialties)
        ):
            raise ValueError("仅影像或书面病理的核查实证可转交已参会的临床专科")
        if (t.quantitative_only or t.required_ct_view) and not (fact_task(t) and t.owner == "radiology"):
            raise ValueError("只有影像核查可指定调阅和测量条件")
        if t.quantitative_only and not shared.ct_quant:
            raise ValueError("本次没有可用的实测记录")
        if t.intent != "consult" and not fact_task(t):
            raise ValueError("实际调阅冲突证据须交由有权限的专科核实")
        if t.hypotheses and t.method not in ("differentiate", "premise"):
            raise ValueError("假设仅用于对照或重算，定向核查只给客观问题和获准事实")
        key = (t.method, t.owner, t.subject, t.question.rstrip("?？。"), tuple(sorted(set(t.sources))),
               t.independent, tuple(sorted(t.withdraw)), tuple(names(t, shared)),
               t.required_ct_view, t.quantitative_only)
        if key in seen:
            raise ValueError("同一任务只派发一次，可关联多项问题")
        seen.add(key)
        if fact_task(t):
            prior, extra = previous(prepare(t, t.id, shared), t, history)
            if prior and not extra and set(t.issue_ids) <= set(prior.task.issue_ids):
                raise ValueError(f"同一条件已有答复 {prior.id}，请直接使用原文；新问题须说明新增用途")
        elif history and judgment is not None:
            data, _, _ = analysis_input(t, shared, history, judgment, raw_ct)
            key = digest(data)
            if any(a.material_digest == key and a.task.method == t.method and a.task.owner == t.owner
                   and a.task.independent == t.independent for a in history):
                raise ValueError("相同问题与材料已有解释，须换用新增材料、切换方法或结束")


def _check_analysis(result, data, visible):
    refs = list(result.sources)
    if isinstance(result, Reading):
        if result.status in ("confirmed", "excluded") and not refs:
            raise ValueError("确认和排除须有直接事实编号")
        if ((result.status == "pending") != bool(result.pending_ids)
                or set(result.pending_ids) - data.get("pending", {}).keys()):
            raise ValueError("在途状态须引用所给 pending 中的编号")
    if isinstance(result, Hypotheses):
        if any(_mode_name(h.name) for h in result.proposals):
            raise ValueError("新解释仅用于病因或病程，不能提名影像模式")
        refs += [x for h in result.proposals for x in h.sources]
    if isinstance(result, Differential):
        if sorted(h.name for h in result.contrasts) != sorted(data["hypotheses"]):
            raise ValueError("按 hypotheses 所列原名逐一对照，每项一次")
        refs += result.common + [x for h in result.contrasts for x in h.support + h.against]
    if set(refs) - set(visible):
        raise ValueError("仅可引用当前材料的事实编号，假设与已排除材料均不能引用")


def _analyze(task, action_id, version, state, history, judgment, retriever, role_models, role_configs, on_progress):
    shared = state["shared_state"]
    data, ids, limits = analysis_input(task, shared, history, judgment, state.get("raw_ct_observations", ()))
    fields = dict(id=action_id, state_version=version, task=task, material_ids=ids, material_digest=digest(data))
    if not ids and (task.independent or task.method == "premise"):
        return Activity(**fields, limits=[*limits, "未能分离可重算的客观材料，不能由此推断原判断成立或不成立。"])

    role = task.owner
    prompt = (
        f"你是本次 ILD 会诊的{'主持人' if role == 'chair' else role + ' 专科医师'}。仅回答所给疑点。"
        "同一来源的复述不增加独立证据，区分未查、受限与阴性，保留反证，不作终判或开药。"
        "只使用事实、反证和成立条件。影像模式限于所给完整候选，不拆分、不增补、不改写。"
        "sources 只列患者的事实编号，指南只引用本次检索的 chunk_id。"
        + _INSTRUCTIONS[task.method]
    )
    can_search = task.method != "premise" and not task.independent and role == "chair"
    deps = SpecialistRagDeps(retriever=retriever, population_group=infer_population_group(shared.base_anchors.age))
    with managed_specialist_model(role, role_models.get(role), role_configs.get(role)) as (model, params):
        agent = Agent(
            model, output_type=RESULT_TYPES[task.method], deps_type=SpecialistRagDeps,
            system_prompt=prompt, retries=params.max_retries,
            capabilities=[reference_choices("sources", "common", "support", "against", choices=ids)],
        )
        if can_search:
            _register_chair_rag_tool(agent)

        @agent.output_validator
        def check(ctx: RunContext[SpecialistRagDeps], output):
            try:
                _check_analysis(output, data, ids)
            except ValueError as exc:
                raise ModelRetry(str(exc)) from exc
            validate_chunk_ids(output.cited_chunk_ids, ctx.deps.retrieval_trace)
            return output

        # 只压缩已获准的投影。独立重评不会从完整署名重新引入材料。
        prompt_data = data
        if "signed" in data:
            prompt_data = {**data, "signed": {role: compact_findings(op) for role, op in data["signed"].items()}}
        result = run_agent_sync(
            agent, json.dumps(prompt_data, ensure_ascii=False, separators=(",", ":")),
            deps=deps, model_settings=params.model_settings(),
            usage_limits=UsageLimits(request_limit=None),
            label=f"{role}:strategy:{task.method}:{action_id}", on_progress=on_progress,
        ).output
    _check_analysis(result, data, ids)
    validate_chunk_ids(result.cited_chunk_ids, deps.retrieval_trace)
    retrievals = {}
    if deps.retrieval_trace:
        traces = state["retrieval_traces_by_role"].setdefault(role, [])
        offset = len(traces)
        traces.extend(deps.retrieval_trace)
        retrievals[role] = list(range(offset, len(traces)))
    return Activity(**fields, analysis=result, limits=[*limits, *result.limits], retrievals=retrievals)


def execute_batch(
    tasks, *, version: int, state, history, judgment, retriever, ct_session, max_ct_probes,
    role_models, role_configs, on_progress=None, enabled=METHODS,
) -> list[Activity]:
    """分析均读取同一批前快照。实际核查按专科合并，转交须等到来源答复后才进行。"""
    issue_ids = {i["id"] for i in judgment.get("issues", ())}
    validate_tasks(tasks, shared=state["shared_state"], enabled=enabled, issue_ids=issue_ids, history=history,
                   judgment=judgment, raw_ct=state.get("raw_ct_observations", ()))
    ordered = {f"v{version}.{n}": t for n, t in enumerate(tasks, 1)}
    results = {
        key: _analyze(t, key, version, state, history, judgment, retriever, role_models, role_configs, on_progress)
        for key, t in ordered.items() if not fact_task(t)
    }
    checks = {key: t for key, t in ordered.items() if fact_task(t)}
    if checks:
        results.update(dispatch(
            checks, version, state, history, retriever, ct_session, max_ct_probes, role_models, role_configs, on_progress,
        ))
    return [results[key] for key in ordered]


def verify_batch(tasks, activities, *, version, shared, history, judgment, raw_ct, views,
                 retrievals=None, ct_series=None, raw_ct_all=None, all_activities=()):
    """只从批前版本恢复，不向服务发请求。"""
    if len(tasks) != len(activities):
        raise ValueError("任务与实际行动数不同")
    observations = {x for a in activities for x in a.observations}
    if len(observations) != sum(len(a.observations) for a in activities):
        raise ValueError("新增观察只能归属于本批一个实际问题")
    ct_records = {r.obs_id: r for r in raw_ct}
    if raw_ct_all is not None:
        added = {r.obs_id: r for r in raw_ct_all if r.obs_id in observations}
        if added.keys() != observations or any(
            added[fid].query_id != a.id for a in activities for fid in a.observations
        ):
            raise ValueError("本批观察缺失或与实际问题不符")
        ct_records.update(added)
        observations = {k for k, r in added.items() if is_usable_observation(r)}
    # 实际调用先编排本科核查，再追加依据原回执生成的转交。维持两类问题各自的原顺序。
    batches = defaultdict(list)
    queries = [q for activity in activities for q in activity.queries]
    for query in sorted(queries, key=lambda q: bool(q.source_specialties)):
        batches[query.target_specialty].append(query)
    packets = recipient_inputs(batches, shared, raw_ct, views, ct_series)
    future_indices = defaultdict(set)
    for later in all_activities:
        if later.state_version > version:
            for role, indices in later.retrievals.items():
                future_indices[role].update(indices)
    for n, (task, activity) in enumerate(zip(tasks, activities), 1):
        if activity.id != f"v{version}.{n}" or activity.task != task or activity.state_version != version:
            raise ValueError("回执与实际选择或所属版本不一致")
        if fact_task(task):
            verify_queries(activity, shared, history, raw_ct, views, observations, ct_series, packets,
                           ct_records, retrievals, future_indices,
                           retrieval_counts=judgment.get("retrieval_counts"))
            continue
        data, ids, limits = analysis_input(task, shared, history, judgment, raw_ct)
        if activity.material_ids != ids or activity.material_digest != digest(data):
            raise ValueError("重算材料与实际共享范围不符")
        if ids or not (task.independent or task.method == "premise"):
            if not activity.analysis:
                raise ValueError("缺少重新分析回执")
            _check_analysis(activity.analysis, data, ids)
            if retrievals is not None:
                trace = retrievals.get(task.owner, [])
                indices = activity.retrievals.get(task.owner, [])
                if any(i < 0 or i >= len(trace) for i in indices):
                    raise ValueError("分析所用检索记录不存在")
                chunks = {c.chunk_id for i in indices for c in trace[i].chunks}
                if set(activity.analysis.cited_chunk_ids) - chunks:
                    raise ValueError("重新分析不能引用本次未实际检索的指南")
            limits.extend(activity.analysis.limits)
        else:
            if activity.analysis is not None:
                raise ValueError("没有可独立呈现的材料，不能补造重算")
            limits.append("未能分离可重算的客观材料，不能由此推断原判断成立或不成立。")
        if limits != activity.limits:
            raise ValueError("重算限制与当时可见材料不符")
