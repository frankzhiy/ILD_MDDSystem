"""离线验证讨论记录到 B、C 的投影，仅输出汇总计数。"""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from pydantic_ai import ModelRetry

from mdd_orchestrator.chair import collect_board_fact_ids
from mdd_orchestrator.mechanism_b import build_evidence_map, verify_attributions
from mdd_orchestrator.mechanism_c import discussion_inputs, revision_queries
from schemas.case_views import CaseViews
from schemas.deliberation import Attribution, Dependency, RevisionAudit, RevisionPlan
from schemas.mdd_state import ArbitrationRoundRecord, DiagnosticConclusion, SharedMDDState


def project(raw: dict) -> SharedMDDState:
    """只加载常规会诊合并前的材料。不可引用合并后才形成的分歧状态或决定。"""
    if raw["ablation_mode"] != "A" or raw["decision"]["ablation_mode"] != "A":
        raise ValueError("仅接受 A 组记录")
    views = CaseViews.model_validate(raw["case_views"])
    rounds = [ArbitrationRoundRecord.model_validate(x) for x in raw["arbitration_rounds"]]
    if any(r.round_source != "chair" for r in rounds):
        raise ValueError("仅接受常规讨论")
    facts = [*views.pulmonology_view.clinical_facts, *views.rheumatology_view.clinical_facts]
    if views.pathology_view:
        facts += views.pathology_view.pathology_facts
    state = SharedMDDState(
        case_id=views.case_id,
        active_specialties=raw["metrics"]["active_specialties"],
        initial_opinions=raw["initial_opinions"],
        latest_opinions=raw["latest_opinions"],
        current_round=len(rounds),
        conflicts=rounds[-1].conflicts if rounds else [],
        arbitration_rounds=rounds,
        pending_facts={x.fact_id: x.content for x in facts if x.polarity == "pending"},
        source_facts={x.fact_id: x.content for x in facts if x.polarity != "pending"},
        has_hrct=raw["metrics"]["has_hrct"],
        ct_quant=raw.get("ct_quant"),
    )
    if not (
        raw["case_id"] == state.case_id
        and set(state.active_specialties) == state.latest_opinions.keys() == state.initial_opinions.keys()
    ):
        raise ValueError("常规讨论的编号或参与科室不匹配")
    for opinions in (state.initial_opinions, state.latest_opinions):
        if any(op.case_id != state.case_id or op.specialty != role for role, op in opinions.items()):
            raise ValueError("专科署名不匹配")
    return state


def inspect(state: SharedMDDState) -> Counter:
    counts = Counter(cases=1)
    graph = build_evidence_map(state)
    board = collect_board_fact_ids(state)
    if set(graph.by_fact) != board:
        raise ValueError("来源映射与共享板事实编号不符")
    counts.update(statements=len(graph.statements), facts=len(board))
    for fid, keys in graph.by_fact.items():
        roles = {graph.statements[k].role for k in keys}
        counts["multi_role"] += int(len(roles) > 1)
        # 相同事实、相同条目，分别测试原署名和换成其他参会专科的错配。
        eligible = [
            k
            for k in keys
            if fid in graph.statements[k].facts
            and graph.statements[k].status not in ("not_recorded", "limited_by_exam")
        ]
        if not eligible:
            counts["no_positive_link"] += 1
            continue
        key = eligible[0]
        owner = graph.statements[key].role
        conclusion = DiagnosticConclusion(
            diagnosis="合成主张",
            priority="secondary",
            support_strength="weak",
            rationale="结构测试",
            supporting_fact_ids=[fid],
            supporting_specialties=[owner],
        )
        use = Attribution(sources=[key], reservations=[], interpretation="仅测试来源关系")
        verify_attributions(graph, [conclusion], [use])
        counts["valid_link"] += 1
        other = next((s for s in state.active_specialties if s != owner), None)
        if other:
            counts["altered_link"] += 1
            bad = conclusion.model_copy(update={"supporting_specialties": [other]})
            try:
                verify_attributions(graph, [bad], [use])
            except ModelRetry:
                counts["rejected_altered_link"] += 1
            else:
                raise ValueError("错配的专科被接受")
    events, claims = discussion_inputs(state)
    counts.update(events=len(events), claims=len(claims))
    # 人为让所有指定接收人请求再次复议。只测试可否准确派发，不模拟临床理由。
    for key, e in events.items():
        if e.kind != "reply":
            continue
        counts.update(direct=1, received=len(e.delivered), requested=len(e.requested))
        for role in e.requested:
            if role not in state.latest_opinions:
                raise ValueError("接收科室未参会")
            dep = Dependency(
                event=key,
                claim=f"{role}.latest",
                effect="unresolved",
                reason="路由测试",
                action="reassess",
                consequence="不进入推理",
            )
            plan = RevisionPlan(
                dependencies=[dep], unchanged=sorted(set(events) - {key}), stop_reason="路由测试"
            )
            audit = RevisionAudit(events=events, claims=claims, plan=plan)
            try:
                queries = revision_queries(state, audit)
            except ModelRetry:
                if role not in e.delivered:
                    raise
                counts["duplicate_blocked"] += 1
                continue
            if role in e.delivered or len(queries) != 1 or queries[0].target_specialty != role:
                raise ValueError("未按真实的接收状态派发")
            context = json.loads(queries[0].objective_context)
            if context["结论"] != e.status or context["依据"] != e.facts or context["答复"] != e.content:
                raise ValueError("答复原文、状态或依据未保留")
            counts[f"routable_{e.status}"] += 1
    counts["derived"] = sum(len(v) - 1 for v in graph.by_answer.values())
    if counts["direct"] + counts["derived"] != sum(len(r.responses) for r in state.arbitration_rounds):
        raise ValueError("答复总数不一致")
    return counts


def run(manifest: Path) -> Counter:
    totals = Counter()
    seen = set()
    for row in json.loads(manifest.read_text()):
        data = Path(row["path"]).read_bytes()
        if sha256(data).hexdigest() != row["sha256"]:
            raise ValueError("讨论记录已变化")
        state = project(json.loads(data))
        if state.case_id in seen:
            raise ValueError("研究编号重复")
        seen.add(state.case_id)
        totals.update(inspect(state))
    if not seen:
        raise ValueError("没有记录")
    return totals


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="本地清单，JSON 数组，每条包括 path 与 sha256")
    print(json.dumps(run(parser.parse_args().manifest), sort_keys=True))
