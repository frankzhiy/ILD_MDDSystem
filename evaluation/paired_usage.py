"""离线汇总同一实验的常规组与完整组。只比较两组均已发布的配对。

logical 的请求和用量含共享与断点恢复，等于 new + shared + restored。
recorded 汇总完整配对中归属这两组的原调用，含恢复、排除共享副本。after_initial
按分流后的逻辑调用比较两组。call_seconds 累加原调用耗时（可能并发），run_seconds
来自最终成功那次工作流。均不含其他失败尝试的完整开销，不能用作账单。
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from collections.abc import Iterable
import json
from pathlib import Path

from mdd_orchestrator.reporter import read_published_trace
from schemas.ct_observation import VisualObservation
from schemas.mdd_decision import LLMCallMetrics, MDDTrace
from schemas.protocol import PROTOCOL
from tools.ct_metadata import is_usable_observation


ARMS = ("usual", "full")
_FIELDS = ("requests", "tool_calls", "retries", "input_tokens", "output_tokens",
           "reasoning_tokens", "cache_read_tokens")


def _usage(calls: list[LLMCallMetrics]) -> dict:
    return dict(
        calls=len(calls),
        **{k: sum(getattr(c, k) for c in calls) for k in _FIELDS},
        max_requests_per_call=max((c.requests for c in calls), default=0),
        call_seconds=round(sum(c.elapsed_seconds for c in calls), 3),
    )


def _observations(rows: list[VisualObservation]) -> dict:
    """按原问答记录计数。缓存标志来自原观察，不能据此识别跨组共享或断点恢复。"""
    return dict(
        records=len(rows),
        usable=sum(is_usable_observation(o) for o in rows),
        cached=sum(o.cached for o in rows),
    )


def _ct_summary(traces: list[MDDTrace]) -> dict:
    observations = [o for t in traces for o in t.raw_ct_observations]
    fixed = [o for o in observations if not o.query_id and o.kind == "probe"]
    followup = [o for o in observations if o.query_id]
    reused = sum(len(o.reused_fixed_tasks) for o in fixed)
    # 一次复核可同时处理多道影像问题。初评固定观察不计入单次复核峰值。
    probes = []
    for t in traces:
        by_query = Counter(o.query_id for o in t.raw_ct_observations if o.query_id)
        probes.extend(sum(by_query[q.query_id] for q in r.dispatched_queries) for r in t.arbitration_rounds)
    return dict(
        ct_probes_pass1=len(fixed),
        ct_probes_pass2=len(followup),
        ct_overview=_observations([o for o in observations if o.kind == "overview"]),
        ct_fixed_tasks=len(fixed) + reused,
        ct_reused_fixed_tasks=reused,
        ct_fixed=_observations(fixed),
        ct_followup=_observations(followup),
        max_ct_probes_per_recheck=max(probes, default=0),
    )


def _summary(traces: list[MDDTrace]) -> dict:
    metrics = [t.metrics for t in traces]
    audits = [t.metacognition for t in traces]
    calls = [c for m in metrics for c in m.llm_calls]
    choices = [c for a in audits for c in a.choices]
    reviews = [r for a in audits for r in a.reviews]
    activities = [x for a in audits for x in a.activities]
    reselect = [len(c.rejected_attempts) for c in choices]

    def totals(field):
        counts = Counter()
        for m in metrics:
            counts.update(getattr(m, field))
        return {k: round(v, 3) for k, v in counts.items()}

    return dict(
        runs=len(traces),
        distinct_cases=len({t.case_id for t in traces}),
        logical=_usage(calls),
        shared=_usage([c for c in calls if c.shared_from]),
        restored=_usage([c for c in calls if c.restored]),
        new=_usage([c for c in calls if not c.shared_from and not c.restored]),
        after_initial=_usage([c for m in metrics for c in m.llm_calls if c.label not in m.active_specialties]),
        run_seconds=round(sum(m.total_elapsed_seconds for m in metrics), 3),
        node_seconds=totals("elapsed_seconds_by_node"),
        rag_by_role=totals("rag_calls_by_role"),
        rechecks=totals("recheck_calls_by_specialty"),
        **_ct_summary(traces),
        # 完整组也用 arbitration_rounds 存专科回执，不能当成常规仲裁。
        usual_rounds=sum(t.metrics.arbitration_rounds_used for t in traces if t.ablation_mode == "usual"),
        queries=sum(len(r.dispatched_queries) for t in traces for r in t.arbitration_rounds),
        answers=Counter(r.status for t in traces for rnd in t.arbitration_rounds for r in rnd.responses),
        batches=sum(m.action_batches or 0 for m in metrics),
        task_batches=sum(bool(c.activity_ids) for c in choices),
        revision_only=sum(bool(c.proposal.revision) and not c.activity_ids for c in choices),
        reopened=sum(len(a.reopened) for a in audits),
        reselect=sum(reselect),
        max_reselect_per_choice=max(reselect, default=0),
        reviews=len(reviews),
        progress=Counter(outcome for r in reviews for outcome in r.results.values()),
        feedback_required=sum(f.needs_response for r in reviews for f in r.findings),
        dispositions=Counter(r.disposition for c in choices for r in c.proposal.responses),
        options=sum(len(c.proposal.options) for c in choices),
        activities=Counter(x.task.method for x in activities),
        independent_analyses=sum(x.task.independent and x.analysis is not None for x in activities),
        reused_answers=sum(bool(x.reused_from) for x in activities),
        catalog_only=sum(x.catalog_only for x in activities),
        unavailable_analysis=sum(not (x.analysis or x.queries or x.reused_from) for x in activities),
        stops=Counter(a.stop_kind for a in audits),
    )


def _group(traces: list[MDDTrace]) -> dict:
    roles, nodes = defaultdict(list), defaultdict(list)
    for t in traces:
        for c in t.metrics.llm_calls:
            role, _, operation = c.label.partition(":")
            roles[role].append(c)
            # 合并不同版本和尝试编号，保留每种策略。
            depth = 3 if operation.startswith("strategy:") else 2
            nodes[":".join(c.label.split(":")[:depth])].append(c)
    return dict(
        **_summary(traces),
        by_role={k: _usage(v) for k, v in roles.items()},
        by_node={k: _usage(v) for k, v in nodes.items()},
    )


def _row(t: MDDTrace) -> dict:
    audit = t.metacognition
    reopened = {event.state_version for event in audit.reopened}
    return dict(
        case_id=t.case_id, pair_id=t.pair_id, mode=t.ablation_mode, run_id=t.run_id,
        task_digest=t.task_digest, final_stage=t.decision.final_stage, **_summary([t]),
        models={role: cfg["model"] for role, cfg in t.llm_metadata.items()},
        limits=dict(max_rounds=audit.usual_rounds, max_ct_probes=audit.max_ct_probes,
                    max_batches=audit.budget.max_batches, max_reselect=audit.budget.max_reselect,
                    max_model_requests=audit.budget.max_model_requests),
        calls=[c.model_dump(exclude={"retry_reasons"}) for c in t.metrics.llm_calls],
        versions=[
            dict(version=s.version, reviewed_stage=s.reviewed_stage, reopened=s.version in reopened,
                 reselect=len(c.rejected_attempts), progress=Counter(r.results.values()),
                 dispositions=Counter(reply.disposition for reply in c.proposal.responses),
                 options=len(c.proposal.options), activities=len(c.activity_ids),
                 revision=bool(c.proposal.revision), stop_requested=bool(c.proposal.stop_reason))
            for s, c, r in zip(audit.states, audit.choices, audit.reviews, strict=True)
        ],
    )


def evaluate(traces: Iterable[MDDTrace]) -> dict:
    pairs = defaultdict(dict)
    singles = []
    for t in traces:
        if t.ablation_mode not in ARMS:
            continue
        if not t.pair_id:
            singles.append(t.run_id)
            continue
        pair = pairs[t.case_id, t.pair_id, t.task_digest]
        if t.ablation_mode in pair:
            raise ValueError("同一配对中同一组有多份结果")
        pair[t.ablation_mode] = t
    complete = []
    incomplete = []
    for (case, pair_id, digest), pair in sorted(pairs.items(), key=lambda item: item[0][:2]):
        if missing := [arm for arm in ARMS if arm not in pair]:
            incomplete.append(dict(case_id=case, pair_id=pair_id, task_digest=digest, missing=missing))
        else:
            complete.append(pair)
    included = [p[arm] for p in complete for arm in ARMS]
    return dict(
        pairs=len(complete), incomplete=incomplete, unpaired_run_ids=singles,
        recorded=_usage([c for t in included for c in t.metrics.llm_calls if not c.shared_from]),
        groups={arm: _group([p[arm] for p in complete]) for arm in ARMS},
        rows=[_row(t) for t in included],
    )


def _read(folder: Path, index: int) -> MDDTrace:
    try:
        case = json.loads((folder / f"{folder.name}_trace.json").read_bytes())["case_id"]
        return read_published_trace(folder, case, folder.parent.name)
    except (OSError, ValueError, LookupError, TypeError):
        # 不把病例原文或本地路径带入错误日志。
        raise ValueError(f"第 {index} 份已发布结果读取或完整性校验失败") from None


def collect(roots: list[Path]) -> dict:
    """只访问指定批次或单例根的发布目录，不递归搜索断点和归档。"""
    traces = {}
    unpublished = []
    for root in sorted({p.resolve(strict=True) for p in roots}):
        # 批次按输出根独立启动。另一批次的同摘要成功结果不能核销本批次缺项。
        tasks = {p.name for p in (root / PROTOCOL / ".batches").glob("*") if p.is_dir()}
        folders = []
        for parent in (root / PROTOCOL, *root.glob(f"*/{PROTOCOL}")):
            for arm in ARMS:
                folders.extend(p for p in (parent / arm).glob("*") if p.is_dir() and not p.name.startswith("."))
        for folder in sorted(folders):
            if folder not in traces:
                traces[folder] = _read(folder, len(traces) + 1)
            tasks.discard(traces[folder].task_digest)
        unpublished.extend(tasks)
    return dict(**evaluate(traces.values()), unpublished_tasks=sorted(unpublished))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", type=Path, nargs="+", help="同一实验的批量或单例输出根目录")
    args = parser.parse_args(argv)
    try:
        result = collect(args.roots)
    except OSError:
        parser.error("无法读取指定的实验目录")
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
