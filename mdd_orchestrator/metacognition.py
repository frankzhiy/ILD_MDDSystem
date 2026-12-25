"""一次会诊中的综合、独立监控与行动选择。每次调用均从本组白名单重建。"""
from __future__ import annotations

from contextlib import nullcontext
from copy import deepcopy
from dataclasses import dataclass, replace
import json
from itertools import count
from typing import Callable

from pydantic_ai import Agent, ModelRetry, UsageLimits

from pydantic_ai.capabilities import PrepareOutputTools

from agents.specialist_runtime import (
    collect_valid_chunks_by_id,
    SpecialistRagDeps, fact_choices, infer_population_group, managed_specialist_model,
    reference_choices, validate_guideline_citation_items, validate_patient_description,
)
from llm.checkpoint import shared_calls
from llm.client import run_agent_sync
from mdd_orchestrator.chair import (
    _align_and_validate_conflicts, _load_chair_prompt, _register_chair_rag_tool,
    _serialize_opinions, compact_findings, evidence_payload, recheck_materials, specialty_choices,
)
from mdd_orchestrator.strategy_materials import digest, role_sources, shared_facts, source_groups
from schemas.clinical_text import check_clinical_text
from schemas.admission import ADMISSION_PROMPT
from mdd_orchestrator.reasoning import changes_since, check_synthesis
from schemas.mdd_state import GlobalEvidenceGap, MergedEvidenceSummary
from schemas.metacognition import (
    Choice, CompareChoice, Inspection, MetaAudit, Reopen, Review,
    Synthesis, TeamState, choice_type,
)
from schemas.protocol import GROUPS
from tools.ragflow.retrieve import RetrievalFilter, select_documents


def _output_contract(name: str, project: Callable[[dict], None]) -> PrepareOutputTools:
    """按本次任务投影 SDK 工具副本，保留底层契约及后续调用所需的完整字段。"""
    async def prepare(ctx, tools):
        prepared = []
        for tool in tools:
            schema = deepcopy(tool.parameters_json_schema)
            project(schema)
            prepared.append(replace(tool, parameters_json_schema=schema))
        return prepared

    return PrepareOutputTools(prepare, id=name)


def _synthesis_contract(has_receipts: bool):
    """工作诊断由程序回填。没有上批答复时也无需填写处理情况。"""

    def project(schema):
        defs = schema["$defs"]
        defs["EvidenceSynthesis"]["properties"].pop("working_diagnosis")
        if not has_receipts:
            schema["properties"].pop("uptake")
            defs.pop("Uptake")

    return _output_contract("synthesis_fields", project)


def _review_contract(first: bool):
    """首版没有前后差异，后续每版都保留完整的进展核对。"""

    def project(schema):
        defs = schema["$defs"]
        fields = defs["Finding"]["properties"]
        statuses = fields["status"]["enum"]
        fields["status"]["enum"] = [s for s in statuses if (s == "initial") == first]
        if first:
            for key in ("relevance", "validity", "materiality"):
                fields.pop(key)
            defs.pop("Criterion")

    return _output_contract("review_fields", project)


def _task_contract(enabled, state, remaining, recipients, reply_ids):
    """只暴露启用的方法、可行收件方和当前版本内的合法引用。"""
    facts = state.facts
    issues = [i.id for i in state.issues]
    actionable = [i.id for i in state.issues if i.status == "open"]

    def project(schema):
        defs = schema.get("$defs", {})
        if "Deferral" in defs and issues:
            defs["Deferral"]["properties"]["issue_id"]["enum"] = issues
        if not issues:
            schema["properties"]["deferred"]["maxItems"] = 0
        if "Response" in defs:
            if reply_ids:
                defs["Response"]["properties"]["finding_id"]["enum"] = reply_ids
            else:
                schema["properties"]["responses"]["maxItems"] = 0
        if not enabled or not actionable:
            for key in ("options", "selected"):
                if key in schema["properties"]:
                    schema["properties"][key] = {"type": "array", "maxItems": 0, "items": {"type": "string"}}
            for name in ("Task", "Option"):
                defs.pop(name, None)
        elif "Task" in defs:
            fields = defs["Task"]["properties"]
            fields["method"]["enum"] = list(enabled)
            fields["owner"]["enum"] = ["chair", *sorted(recipients)]
            fields["issue_ids"]["items"]["enum"] = actionable
            for name in ("sources", "withdraw"):
                if facts:
                    fields[name]["items"]["enum"] = sorted(facts)
                else:
                    fields[name]["maxItems"] = 0
            if "premise" not in enabled:
                fields.pop("withdraw", None)
            if "verify" not in enabled:
                for key in ("intent", "required_ct_view", "quantitative_only", "reassess_by"):
                    fields.pop(key, None)
        if remaining == 0:
            schema["properties"]["selected"]["maxItems"] = 0
            schema["properties"].pop("revision", None)
            schema["properties"].pop("independent_batch", None)
        else:
            schema["properties"].pop("blocked_by", None)

    return _output_contract("available_methods", project)


def _check_ids(ids, allowed, name):
    unknown = set(ids).difference(allowed)
    if unknown:
        raise ValueError(f"{name}引用了不可见的编号 {sorted(unknown)}")


def _claims(state):
    items = [*state.ordered_diagnoses, state.synthesis.established_phenotype]
    return {item.diagnosis: set(item.supporting_fact_ids) for item in items if item}


def lost_support(previous, current):
    if previous is None:
        return {}
    now = _claims(current)
    return {name: sorted(lost) for name, ids in _claims(previous).items()
            if (lost := ids - now.get(name, set()))}


def _clinical_content(state):
    return state.model_dump(include={
        "synthesis", "ordered_diagnoses", "opposing_fact_ids", "comparisons", "admission", "limits", "plan_if_stop",
        "reviewed_stage", "action_items", "issues",
    })


def uptake_targets(activities):
    return [(a.id, issue) for a in activities for issue in a.task.issue_ids]


def validate_state(row, previous, activities, active, facts, source_ids, *, revision=False):
    if previous:
        _check_ids([i.id for i in previous.issues], [i.id for i in row.issues], "不得删除旧问题，需保留去向。")
        if revision and _clinical_content(row) == _clinical_content(previous):
            raise ValueError("修订须实际修改受影响的判断或限制，并说明理由")
    required = sorted(uptake_targets(activities))
    if sorted((u.activity_id, u.issue_id) for u in row.uptake) != required:
        raise ValueError(f"uptake 须逐一处理上一批各目标，且仅处理这些组合 {required}")
    # 直接进入纪要的临床文字须在模型仍可修订时检查。
    check_clinical_text(" ".join([
        *row.action_items, *(c.diagnosis for c in row.ordered_diagnoses),
        *(text for c in row.synthesis.updated_conflicts for text in (c.topic, c.current_impact)
          if not c.resolved and (c.current_impact or c.is_core)),
    ]))
    for issue in row.issues:
        _check_ids(issue.sources, source_ids, "问题")
    for claim in [*row.ordered_diagnoses, row.synthesis.established_phenotype]:
        if claim:
            _check_ids(claim.supporting_fact_ids, facts, "判断")
            _check_ids(claim.supporting_specialties, active, "参会专科")
    for ids in row.opposing_fact_ids.values():
        _check_ids(ids, facts, "反证")
    for gap in row.synthesis.true_gaps:
        _check_ids(gap.source_specialties, active, "缺项专科")
    for gap in row.synthesis.resolved_false_gaps:
        _check_ids([gap.original_specialty, gap.resolved_by_specialty], active, "缺项核销专科")


def validate_review(review, current, previous):
    ids = {item.id for item in current.issues}
    inspected = {item.issue_id for item in review.findings if item.issue_id}
    if inspected != ids or len({f.id for f in review.findings}) != len(review.findings):
        raise ValueError(f"每个现有问题都要核对，新增遗漏用空 issue_id；每条反馈编号唯一。问题 {sorted(ids)}")
    for finding in review.findings:
        if (finding.status == "initial") != (previous is None):
            raise ValueError("仅首版标 initial，首版无需评估进展")
        if (previous and finding.status == "changed"
                and _clinical_content(current) == _clinical_content(previous)
                and current.facts == previous.facts):
            raise ValueError("当前判断、事实与限制均未改变，不可仅凭收到答复认定变化")
        for test in [finding, finding.relevance, finding.validity, finding.materiality]:
            if test:
                _check_ids(test.sources, current.source_ids, "监控")


def selected_records(proposal):
    if isinstance(proposal, CompareChoice):
        return [opt.task.model_dump() for opt in proposal.options if opt.task.id in proposal.selected]
    return [task.model_dump() for task in proposal.selected]


def _rejected_action(proposal, reason):
    """比较实际派发条件。不同问题或前置条件仍可重选，改写解释不能使无权限的行动可执行。"""
    try:
        tasks = proposal.tasks()
    except ValueError:
        # 候选和选择本身无法对齐，没有唯一的一组执行条件。
        return digest([reason, proposal.model_dump(mode="json", exclude={"rationale", "if_stop"})])
    conditions = []
    for task in tasks:
        item = task.model_dump(mode="json", exclude={"id", "purpose"})
        item["question"] = task.question.rstrip("。？！!? ")
        conditions.append(digest(item))
    return digest([
        reason, sorted(conditions), bool(proposal.revision), bool(proposal.stop_reason),
        proposal.resource_limited, proposal.independent_batch, [d.issue_id for d in proposal.deferred],
        [(r.finding_id, r.disposition, r.requires_revision, bool(r.residual_risk), r.sources)
         for r in getattr(proposal, "responses", ())],
    ])


class UnresolvedRevision(RuntimeError):
    """已到上限且有不能安全定稿的关键错误。保留断点和真实原因。"""


def validate_choice(proposal, state, review, remaining, enabled, max_ct_probes):
    if proposal.blocked_by:
        if remaining != 0:
            raise ValueError("仍有额度，须提出具体修订或核查")
        raise UnresolvedRevision("行动额度已尽且主持人判定本版不能安全交付，原因保留在选择断点中")
    tasks = proposal.tasks()
    issue_ids = {i.id for i in state.issues}
    _check_ids([d.issue_id for d in proposal.deferred], issue_ids, "暂缓")
    if bool(proposal.stop_reason) == bool(tasks or proposal.revision):
        raise ValueError("结束和继续二选一，需说明结束原因或提交任务/实质修订")
    if remaining == 0 and not proposal.stop_reason:
        raise ValueError("无剩余行动额度，请保留未解限制后结束。无法安全定稿时不得交付")
    if proposal.resource_limited and remaining != 0:
        raise ValueError("仍有行动额度，采用实际临床停止原因")
    if len(tasks) > 1 and not proposal.independent_batch:
        raise ValueError("有相互依赖的任务仅选择前置任务")
    if len({t.id for t in tasks}) != len(tasks):
        raise ValueError("同批任务编号不可重复")
    for task in ([o.task for o in proposal.options] if isinstance(proposal, CompareChoice) else tasks):
        _check_ids([task.method], enabled, "方法")
        _check_ids(task.issue_ids, issue_ids, "任务")
        _check_ids([*task.sources, *task.withdraw], state.facts, "任务材料")
    if max_ct_probes == 0 and any(t.method == "verify" and t.owner == "radiology"
                                  and t.intent == "verify_conflict" and not t.quantitative_only for t in tasks):
        raise ValueError("影像定向复核补充观察额度为零，不能执行要求新增形态观察的冲突核查")
    if review:
        required = sorted(f.id for f in review.findings if f.needs_response)
        if sorted(r.finding_id for r in proposal.responses) != required:
            raise ValueError(f"仅回应 needs_response 为真的各项，逐一列出 {required}")
        for reply in proposal.responses:
            _check_ids(reply.sources, state.source_ids, "处置")
            if reply.disposition != "accept" and not reply.residual_risk:
                raise ValueError("尚有异议时说明保留的影响和限制")
            if reply.requires_revision and not proposal.revision:
                raise ValueError("已认定必须修订，先提交具体修订再重新综合")
    return tasks


def _activity_input(item, signed_at):
    # 不传目的、候选、未选意见、模型消息或私有影像记录。
    exclude = {"purpose"}
    if item.task.method == "premise":
        exclude.add("question")
    signed_changes = {}
    for role, op in item.opinion_updates.items():
        # 同批同科合并调用只有一份更新，保留首次原文，其余任务用活动号关联。
        key = (item.state_version, role)
        if key in signed_at:
            signed_changes[role] = {"same_update_as": signed_at[key]}
            continue
        signed_at[key] = item.id
        before = item.prior_opinions[role].model_dump(exclude={"case_id", "specialty"})
        after = op.model_dump(exclude={"case_id", "specialty"})
        changed = [k for k in before if before[k] != after[k]]
        signed_changes[role] = {
            "before": compact_findings({k: before[k] for k in changed}),
            "after": compact_findings({k: after[k] for k in changed}),
        }
    return {"task": item.task.model_dump(exclude=exclude, exclude_defaults=True), "signed_changes": signed_changes,
            **item.model_dump(include={"id", "responses", "reused_from", "limits", "analysis"},
                              exclude_none=True)}


def _judgment(state):
    if state is None:
        return None
    # 保留断言中的否定、未定和在途状态，只在确定类型的字段上精简。
    row = state.model_dump(exclude={"facts", "source_ids", "source_groups", "issues"})
    row["synthesis"] = evidence_payload(row["synthesis"], ordered=state.ordered_diagnoses)
    row["issues"] = [issue.model_dump(exclude_defaults=True) for issue in state.issues]
    return row


def prior_sources(previous, facts):
    return {f"before:{k}": v for k, v in previous.facts.items() if facts.get(k) != v} if previous else {}


def visible_sources(shared, history, facts, guideline_ids=(), previous=None):
    return sorted({*facts, *shared.pending_facts, *shared.latest_opinions, *guideline_ids,
                   *prior_sources(previous, facts),
                   *(a.id for a in history), "base_anchors", "availability"})


def _board(shared, history):
    signed_at = {}
    facts = shared_facts(shared, history)
    return {
        "base_anchors": shared.base_anchors.model_dump(),
        "facts": facts, "source_groups": source_groups(shared, history),
        "pending": shared.pending_facts, "opinions": _serialize_opinions(shared),
        "availability": {"materials": recheck_materials(shared), "ct": shared.ct_availability},
        "source_ids": visible_sources(shared, history, facts),
        "activities": [_activity_input(a, signed_at) for a in history],
    }


def merge(row, shared):
    return MergedEvidenceSummary(
        **row.synthesis.model_dump(),
        pending_gaps=[GlobalEvidenceGap(item=t, is_pending=True, reason_needed="追踪已送检结果。")
                      for t in shared.pending_facts.values()],
    )


def passages(shared, history, row, reopened, traces, *, previous=None):
    """只展示仍被引用、且在相应综合时允许团队使用的诊断原文。"""
    population = infer_population_group(shared.base_anchors.age)
    if not population:
        return {}
    policy = RetrievalFilter(population_group=population)
    cited = {c.chunk_id for op in shared.latest_opinions.values() for c in op.cited_guidelines}
    cited.update(cid for op in shared.latest_opinions.values() for f in op.objective_findings
                 for cid in f.cited_chunk_ids)
    for action in history:
        for item in [*action.responses, action.analysis]:
            if item:
                cited.update(item.cited_chunk_ids)
    for event in reopened:
        for index in event.retrieval_indices:
            if index < 0 or index >= len(traces.get("chair", [])):
                raise ValueError("终判退回时的检索记录不存在")
            cited.update(c.chunk_id for c in traces["chair"][index].chunks)

    def references(state):
        ids = {cid for issue in state.issues for cid in issue.sources}
        if state.admission:
            ids.update(state.admission.guideline_ids)
        for claim in [*state.ordered_diagnoses, state.synthesis.established_phenotype]:
            if claim:
                ids.update(c.chunk_id for c in claim.cited_guidelines)
        return ids

    if row:
        # 旧判断撤回后，问题仍可沿用当时共享的指南。未采信的专科或策略检索不予转交。
        allowed = references(previous).intersection(previous.guideline_ids) if previous else set()
        if row is not previous:
            start = previous.retrieval_counts.get("chair", 0) if previous else 0
            private = {i for a in history for i in a.retrievals.get("chair", ())}
            for index, result in enumerate(traces.get("chair", ())):
                if index >= start and index not in private:
                    allowed.update(c.chunk_id for c in result.chunks)
        cited.update(references(row).intersection(allowed))
    chunks = collect_valid_chunks_by_id([r for rows in traces.values() for r in rows])
    return {k: dict(content=c.content, population=c.meta.population, stages=c.meta.clinical_stages,
                    document=c.document_name) for k, c in chunks.items()
            if k in cited and c.content.strip() and select_documents([c.meta], policy)}


@dataclass
class Team:
    state: dict
    audit: MetaAudit
    retriever: object
    role_models: dict
    role_configs: dict
    on_progress: Callable | None
    calls: list
    paired: object = None

    @property
    def shared(self):
        return self.state["shared_state"]

    @property
    def group(self):
        return GROUPS[self.shared.ablation_mode]

    def ask(self, role, label, prompt, payload, output, validate, *, capabilities=(), diagnostic=False,
            share=False):
        user = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
        key = (label, user, prompt, output)
        snapshots = self.paired.meta_snapshots if self.paired and share else None
        if snapshots is not None and key in snapshots:
            result, traces, call = deepcopy(snapshots[key])
            self.calls.append(call)
        else:
            deps = SpecialistRagDeps(self.retriever, infer_population_group(self.shared.base_anchors.age))
            if self.on_progress:
                self.on_progress(f"[{label}] 开始")
            with managed_specialist_model(role, self.role_models.get(role), self.role_configs.get(role)) as (model, params):
                agent = Agent(model, output_type=output, system_prompt=prompt,
                              capabilities=list(capabilities), retries=params.max_retries)
                if diagnostic:
                    _register_chair_rag_tool(agent)

                @agent.output_validator
                def check(value):
                    try:
                        validate(value, deps.retrieval_trace)
                    except ValueError as exc:
                        raise ModelRetry(str(exc)) from exc
                    return value

                # 仅显式设置时逐调用限额，行动和重选不能占用终判调用。
                limit = self.audit.budget.max_model_requests
                with shared_calls() if share else nullcontext():
                    result = run_agent_sync(
                        agent, user, deps=deps, model_settings=params.model_settings(),
                        usage_limits=UsageLimits(request_limit=limit), label=label, on_progress=self.on_progress,
                    ).output
            traces = deps.retrieval_trace
            if snapshots is not None:
                last = self.calls[-1]
                snapshots[key] = deepcopy((result, traces, last.model_copy(update={
                    "shared_from": last.shared_from or self.shared.ablation_mode, "restored": False,
                })))
        validate(result, traces)  # 断点/快照也须按当前可见范围核对
        if traces:
            self.state["retrieval_traces_by_role"].setdefault(role, []).extend(traces)
        return result

    def _sources(self, board, row, previous):
        guides = passages(self.shared, self.audit.activities, row, self.audit.reopened,
                          self.state["retrieval_traces_by_role"], previous=previous)
        board["guidelines"] = guides
        board["source_ids"] = visible_sources(self.shared, self.audit.activities, board["facts"], guides, previous)
        if previous:
            board["prior_facts"] = prior_sources(previous, board["facts"])

    def synthesize(self, board, previous, version, correction, reopened):
        shared = self.shared
        recent = [a for a in self.audit.activities if a.state_version == version - 1]
        traces = [r for rows in self.state["retrieval_traces_by_role"].values() for r in rows]
        payload = {**board, "version": version, "before": _judgment(previous),
                   "last_batch": [a.id for a in recent], "revision": correction,
                   "required_uptake": [dict(activity_id=a, issue_id=i) for a, i in uptake_targets(recent)],
                   "return_from_final": reopened}
        if previous:
            payload["outstanding_conditions"] = self.outstanding()
        prompt = _load_chair_prompt("meta_synthesis.md", "pattern_review.md", "comparison.md") + "\n" + ADMISSION_PROMPT
        if any(a.task.method == "premise" for a in recent):
            prompt += "\n恢复原文后分别说明排序、成立条件与行动条件如何依赖撤去的前提。假定撤去不证明前提错误。"
        if recent:
            prompt += ("\n逐项核对上批真实答复与未答部分，按 required_uptake 每对 activity_id、issue_id"
                       " 原样填一项 uptake，说明 effect。只处理本批清单，不重复登记既往行动或转交子问题。"
                       "重评、澄清和新解释不增加患者证据数量，核对与原判断差异的实际来源。")

        def check(row, new_traces):
            synthesis = row.synthesis
            synthesis.updated_conflicts = _align_and_validate_conflicts(
                shared.conflicts, synthesis.updated_conflicts, set(shared.active_specialties))
            synthesis.true_gaps = [g.model_copy(update={"is_pending": False}) for g in synthesis.true_gaps
                                   if g.item not in shared.pending_facts.values()]
            # 对齐可能恢复未解核心分歧。必须在本次输出仍可纠错时复查决策深度。
            Synthesis.model_validate(row.model_dump())
            records = self.state["retrieval_traces_by_role"]
            projected = {**records, "chair": [*records.get("chair", ()), *new_traces]}
            guides = passages(shared, self.audit.activities, row, self.audit.reopened, projected, previous=previous)
            visible = guides.keys() & (board["guidelines"].keys() | collect_valid_chunks_by_id(new_traces).keys())
            validate_state(row, previous, recent, shared.active_specialties, board["facts"],
                           visible_sources(shared, self.audit.activities, board["facts"], visible, previous),
                           revision=bool(correction))
            check_synthesis(row, shared, board["facts"], {k: guides[k] for k in visible}, board["source_groups"])
            for claim in [*row.ordered_diagnoses, synthesis.established_phenotype]:
                if claim:
                    _check_ids([c.chunk_id for c in claim.cited_guidelines], visible, "诊断指南")
                    claim.cited_guidelines = validate_guideline_citation_items(
                        claim.cited_guidelines, [*traces, *new_traces])
            if primary := next((c for c in row.ordered_diagnoses if c.priority == "primary"), None):
                check_clinical_text(primary.rationale)
            validate_patient_description(shared.base_anchors.sex, row.plan_if_stop,
                                         *(c.rationale for c in row.ordered_diagnoses))

        row = self.ask("chair", f"chair:synthesis:{version}", prompt, payload, Synthesis, check,
                       diagnostic=True, share=version == 1,
                       capabilities=[_synthesis_contract(bool(recent)), fact_choices(board["facts"]),
                                     specialty_choices(shared)])
        self._sources(board, row, previous)
        return TeamState(**row.model_dump(), version=version, activity_ids=[a.id for a in self.audit.activities],
                         facts=board["facts"], source_groups=board["source_groups"], source_ids=board["source_ids"],
                         guideline_ids=sorted(board["guidelines"]),
                         retrieval_counts={k: len(v) for k, v in self.state["retrieval_traces_by_role"].items()},
                         changes=changes_since(previous, row, board["facts"]),
                         lost_support=lost_support(previous, row))

    def inspect(self, board, current, previous):
        payload = {**board, "before": _judgment(previous), "after": _judgment(current)}
        prompt = _load_chair_prompt("meta_review.md")
        if previous is None:
            prompt += "\n首版只标 initial，核查遗漏、目标和风险，暂不评价进展。"
        else:
            prompt += "\n" + _load_chair_prompt("meta_progress.md")
        row = self.ask(
            "independent", f"independent:review:{current.version}", prompt,
            payload, Inspection, lambda value, _: validate_review(value, current, previous),
            capabilities=[_review_contract(previous is None), reference_choices("sources", choices=current.source_ids)],
            share=previous is None,
        )
        return Review(**row.model_dump(), before=previous.version if previous else None, after=current.version,
                      results={f.id: f.result() for f in row.findings})

    def choose(self, board, current, review, remaining):
        from mdd_orchestrator.strategies import catalog, validate_tasks

        enabled = self.audit.budget.strategies
        recipients = {
            role: sorted(role_sources(self.shared, self.audit.activities, role) & current.facts.keys())
            for role in self.shared.latest_opinions if role != "radiology" or self.shared.has_hrct
        }
        payload = {**board, "state": _judgment(current), "remaining_batches": remaining,
                   "specialty_sources": recipients,
                   "methods": catalog(enabled),
                   "ct_probes_per_recheck": self.audit.max_ct_probes,
                   "outstanding_conditions": self.outstanding()}
        prompt = ("主持人核对当前判断。用简短理由说明临床影响，引用编号即可。"
                  "区分判断错误、未决事项和执行细节。保留真实分歧。"
                  "影像只核实具体征象或初评候选的鉴别依据。模式比较使用 subject=pattern，独立重评问题中不写排序编号。"
                  "外部资料才能解决的部分单独暂缓，交代重评条件。"
                  "在原判断及既定安排成立的前提下，可把落实时机、注意事项写入 handoff。"
                  "若原事实有误或临床取舍需要改变，不能用 handoff 代替修订。")
        if remaining is None:
            prompt += ("remaining_batches 为空表示未设行动批次数量上限。"
                       "根据现有证据和已做工作的实际收益决定何时结束。"
                       "仍有具体、可处理且会影响取舍的问题时可继续。"
                       "重复已知结论、仅润色或等待外部资料不需要再开一批。")
        if self.audit.max_ct_probes is None:
            prompt += "影像定向复核补充观察未设次数上限，仍受实际序列、方法和专科权限限制。"
        if self.group.feedback:
            payload["review"] = review.model_dump(exclude_defaults=True)
            payload["respond_to"] = [f.id for f in review.findings if f.needs_response]
            prompt += ("核对独立监控意见。仅对 respond_to 所列的反馈逐项说明采纳程度、依据及保留影响。"
                       "独立意见不增加患者事实。是否必须修订取决于维持本版会否造成实质错误，"
                       "已有恰当保留的局限、表述偏好及原安排的执行细节可在不修改判断时予以回应。")
        if self.group.compare:
            prompt += ("以现在结束为参照，比较实际可行行动的不同结果如何改变或确认具体判断，"
                       "仍无法回答的限制及优先理由。可没有可行行动。排除重复无新增用途和无法影响取舍的行动。"
                       "优先安全和时效，其次是多项判断的共同前提，再看区分力，用途相当选代价较小者。"
                       "将未选原因写入 rejection。预期只留在 outcomes，不写入问题或材料。")
        else:
            prompt += "根据当前资料选择下一步或结束讨论，简述理由。执行时给出对象、任务和执行者。"
        if remaining != 0:
            prompt += ("允许维持、修订或调整目标。只派发中立问题。任务引用当前待处理的 issue_ids，"
                       "每个任务只问一个目标。同批任务须相互独立且无论彼此结果如何均值得做。"
                       "specialty_sources 列出每科可直接重审的共享编号。跨科综合比较交 chair，"
                       "切勿把影像或病理原始编号直接交给无权科室。暂缓沿用 state.issues 的编号。"
                       "有依赖先做前置工作。只能使用 methods 中的方法。"
                       "修订判断本身也要重新综合，即使无需再问专科。revision 只列需修正的要点和依据。"
                       "提交 revision 或 selected 时必须将 stop_reason 留空。结束时两者均为空。")
        else:
            prompt += ("本次已无行动和修订额度。核对最后答复是否已被正确处理。selected 留空。"
                       "能够按当前判断安全结束时写明 stop_reason，若因资源限制仍有值得追查的工作，"
                       "标记 resource_limited，逐项保留局限。若本版存在必须修正的错误、遗漏关键答复或不能安全交付，"
                       "在 blocked_by 中写明原因，中止交付。")
        if remaining != 0 and "verify" in enabled:
            prompt += "影像核实可额外携带相关临床事实作为背景。实证转交在该任务指定 reassess_by。"
        rejected, rejected_proposals, infeasible = [], [], set()
        limit = self.audit.budget.max_reselect
        for attempt in count() if limit is None else range(limit + 1):
            if rejected:
                payload["execution_limit"] = rejected[-1]
                payload["earlier_limits"] = list(dict.fromkeys(rejected[:-1]))
                # 提供已尝试任务的执行条件，防止在不同无效方法之间来回切换。
                payload["rejected_tasks"] = [
                    {key: entry[key] for key in ("method", "owner", "sources", "issue_ids", "question")}
                    for proposal in rejected_proposals
                    for entry in selected_records(proposal)
                ]
            result = self.ask(
                "chair", f"chair:choice:{current.version}:{attempt}", prompt, payload, choice_type(self.group),
                lambda value, _: None,
                capabilities=[reference_choices("sources", choices=current.source_ids),
                              _task_contract(enabled, current, remaining, recipients, payload.get("respond_to"))],
            )
            try:
                tasks = validate_choice(result, current, review, remaining, enabled, self.audit.max_ct_probes)
                if tasks:
                    validate_tasks(tasks, shared=self.shared, enabled=enabled,
                                   issue_ids={i.id for i in current.issues if i.status == "open"},
                                   history=self.audit.activities, judgment=current.model_dump(mode="json"),
                                   raw_ct=self.state.get("raw_ct_observations", ()))
            except ValueError as exc:
                key = _rejected_action(result, str(exc))
                if limit is None and key in infeasible:
                    raise ValueError("主持人已收到执行限制，却重复提交完全相同的无效方案，停止空转") from exc
                infeasible.add(key)
                rejected.append(str(exc))
                rejected_proposals.append(result)
                continue
            return Choice(state_version=current.version, proposal=result, rejected_attempts=rejected,
                          rejected_proposals=rejected_proposals)
        raise ValueError(f"无法取得可执行且安全的选择，已达重选上限。{rejected[-1]}")

    def outstanding(self):
        # 保留未核销条件。后续有明确解决依据的事项不再当作未决限制。
        if not self.audit.choices:
            return []
        solved = {i.id for i in self.audit.states[-1].issues if i.status == "resolved" and i.sources}
        notes = []
        for choice in self.audit.choices:
            proposal = choice.proposal
            if choice.state_version == self.audit.states[-1].version:
                notes.extend(proposal.handoff)
            if self.group.feedback:
                findings = {f.id: f.issue_id for f in self.audit.reviews[choice.state_version - 1].findings}
                notes.extend(r.residual_risk for r in proposal.responses if r.residual_risk
                             and (choice.state_version == len(self.audit.states) or findings[r.finding_id] not in solved))
            notes.extend(f"{d.issue_id}：{d.reason}，重评条件为{d.revisit}" for d in proposal.deferred
                         if d.issue_id not in solved)
        return list(dict.fromkeys(notes))

    def finish(self, reviewed):
        from mdd_orchestrator.meta_final import run_meta_final

        traces = self.state["retrieval_traces_by_role"]
        self.audit.final_retrieval_start = len(traces.get("chair", ()))
        result = run_meta_final(
            self.shared, reviewed=reviewed, outstanding=self.outstanding() if reviewed else [],
            prior_retrieval_traces=[r for rows in traces.values() for r in rows],
            model=self.role_models.get("chair"), config=self.role_configs.get("chair"),
            retriever=self.retriever, on_progress=self.on_progress,
        )
        traces.setdefault("chair", []).extend(result.retrieval_trace)
        if result.reopen:
            return result.reopen
        if not result.decision:
            raise ValueError("未完成终判安全核对")
        self.shared.gating_decision = result.decision
        return None

    def run(self, ct_session):
        from mdd_orchestrator.strategies import execute_batch

        audit = self.audit
        previous = None
        correction = reopened = ""
        limit = audit.budget.max_batches
        returned = set()
        for index in count() if limit is None else range(limit + 1):
            remaining = None if limit is None else limit - index
            board = _board(self.shared, audit.activities)
            self._sources(board, previous, previous)
            current = self.synthesize(board, previous, index + 1, correction, reopened)
            audit.states.append(current)
            self.shared.merged_evidence = merge(current, self.shared)
            self.shared.conflicts = current.synthesis.updated_conflicts
            review = None
            if self.group.feedback:
                review = self.inspect(board, current, previous)
                audit.reviews.append(review)
            choice = self.choose(board, current, review, remaining)
            audit.choices.append(choice)
            proposal = choice.proposal
            previous, correction, reopened = current, proposal.revision, ""
            if proposal.stop_reason:
                start = len(self.state["retrieval_traces_by_role"].get("chair", []))
                reopened = self.finish(current)
                if not reopened:
                    audit.stop_reason = proposal.stop_reason
                    audit.stop_kind = "resource_limited" if proposal.resource_limited else "normal"
                    return
                rows = self.state["retrieval_traces_by_role"]["chair"]
                end = len(rows)
                if limit is None:
                    # 同一次退回可在新取证、新答复或新判断后再次提出。不能将无法核销的退回视作安全结束。
                    key = digest([
                        reopened.rstrip("。？！!? "), _clinical_content(current), current.facts,
                        current.focus, self.outstanding(), len(audit.activities),
                        sorted({chunk.chunk_id for row in rows for chunk in row.chunks}),
                    ])
                    if key in returned:
                        raise ValueError("终判重复退回相同问题且材料和判断未改变，无法安全定稿")
                    returned.add(key)
                audit.reopened.append(Reopen(state_version=current.version, reason=reopened,
                                             retrieval_indices=list(range(start, end))))
                continue
            tasks = proposal.tasks()
            if tasks:
                activities = execute_batch(
                    tasks, version=current.version, state=self.state, history=audit.activities, enabled=audit.budget.strategies,
                    judgment=current.model_dump(mode="json"), retriever=self.retriever,
                    ct_session=ct_session, max_ct_probes=audit.max_ct_probes, role_models=self.role_models,
                    role_configs=self.role_configs, on_progress=self.on_progress,
                )
                if [a.task for a in activities] != tasks:
                    raise ValueError("派发任务与实际回执不对应")
                audit.activities.extend(activities)
                choice.activity_ids = [a.id for a in activities]
        raise ValueError("终判发现关键变化，剩余额度无法完成重新综合与安全核对")
