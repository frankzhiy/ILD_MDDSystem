"""独立评价影像模式候选、团队选择及人工评定的复核收益。

输入为本协议的脱敏 *_trace.json 和 {病例代号: "UIP+NSIP"}，缺标签可省略或填 null。
可另附 {运行编号: [true, null, false]}，按本次实际影像复核调用顺序逐次评判。
核对原始回执和依据，新增可验证且解决实际问题的证据记 true，没有则 false，
无法评定记 null。未提供批注的调用不参与有效率计算。分母为零时 rate 为 null。
各组以运行为单位分别统计，重复测量另列唯一病例数，缺图和缺参考单列。
有图有参考时，空候选及结论未定均按未命中计算。纠偏率的分母是初评首位未命中数，
可纠正成功率的分母仅计其中候选内含参考者。保持率与负向改判率以初评首位命中数为分母。
组成覆盖另计初评首位、初评任一候选、终判各自与参考是否有共同成分，沿用完整命中的分母。
稳定性按同组、同病例、同任务摘要的有图运行两两比较，缺摘要仅与缺摘要者比较，无需参考标签。
每对等权。各项分母只含双方都给出相应意见的运行对，另列总对数、空候选和终判未定的运行数。
首位和终判比较完整模式，候选集合忽略排列次序，混合型始终按一项比较。
仅在命令行显式调用时将汇总写到标准输出，不改写诊疗记录。
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
import json
from math import comb
from pathlib import Path
from typing import get_args

from schemas.mdd_decision import MDDTrace
from schemas.radiology_reading import HRCTPattern


_TYPES = [p for p in get_args(HRCTPattern) if p not in ("无法归类", "混合型")]
_ALIASES = {p: p for p in _TYPES}
_ALIASES.update({p.removesuffix("型").removesuffix("模式"): p for p in _TYPES})
_TRANSITIONS = {
    (True, True): "retained", (True, False): "regressed",
    (False, True): "corrected", (False, False): "still_incorrect",
}


def _canonical(value: str) -> str:
    """混合型作为一个完整候选，内部顺序无关，不允许重复组分。"""
    if not isinstance(value, str):
        raise ValueError("模式标签须为字符串")
    label = "".join(value.split()).upper().replace("＋", "+").replace("（", "(").replace("）", ")")
    mixed = label.startswith("混合型(") and label.endswith(")")
    if mixed:
        label = label[4:-1]
    try:
        parts = [_ALIASES[part] for part in label.split("+")]
    except KeyError:
        raise ValueError("存在无法识别的影像模式，请核对完整模式名和混合型组成") from None
    if (mixed and len(parts) < 2) or len(parts) != len(set(parts)):
        raise ValueError("混合型须含至少两种不同组分")
    return "+".join(sorted(parts, key=_TYPES.index))


def _score(trace: MDDTrace, reference: str | None, ratings: list[bool | None] | None) -> dict:
    count = trace.metrics.recheck_calls_by_specialty.get("radiology", 0)
    if ratings is None:
        ratings = [None] * count
    if (not isinstance(ratings, list) or len(ratings) != count
            or any(v is not None and not isinstance(v, bool) for v in ratings)):
        raise ValueError("人工批注须逐次对应本次影像复核调用，取值为 true、false 或 null")
    candidates_by_id = {key: _canonical(item.label)
                        for key, item in trace.initial_opinions["radiology"].pattern_map.items()}
    candidates = list(candidates_by_id.values())
    choice = trace.decision.pattern_choice
    final = candidates_by_id.get(choice)
    if choice and not final:
        raise ValueError("团队定稿指向不存在的影像候选")
    status = "scored"
    if not trace.metrics.has_hrct:
        status = "no_image"
    elif reference is None:
        status = "no_reference"
    row = dict(
        case_id=trace.case_id, run_id=trace.run_id, mode=trace.ablation_mode, pair_id=trace.pair_id,
        task_digest=trace.task_digest,
        status=status, candidates=candidates, final=final, reference=reference,
        rechecks=count, reviewed=sum(v is not None for v in ratings), effective=ratings.count(True),
    )
    if status == "scored":
        hits = {f"top{k}": reference in candidates[:k] for k in range(1, 4)}
        parts = set(reference.split("+"))
        overlaps = {key: not parts.isdisjoint(label.split("+")) for key, label in candidates_by_id.items()}
        row.update(top1_component=overlaps.get("P1", False), any_candidate_component=any(overlaps.values()),
                   final_component=overlaps.get(choice, False))
        correct = final == reference
        row.update(hits, final_correct=correct, transition=_TRANSITIONS[hits["top1"], correct])
    return row


def _rate(n: int, d: int) -> dict:
    return {"n": n, "d": d, "rate": n / d if d else None}


def _stability(rows: list[dict]) -> dict:
    """组内每对独立运行只计一次。按相同标签的频数计算一致对数，空值不互相佐证。"""
    repeats = defaultdict(list)
    for row in rows:
        if row["status"] != "no_image":
            repeats[row["case_id"], row["task_digest"]].append(row)
    repeated = {key: group for key, group in repeats.items() if len(group) > 1}

    def agreement(value) -> dict:
        matches = pairs = 0
        for group in repeated.values():
            counts = Counter(value(row) for row in group)
            counts.pop(None, None)
            matches += sum(comb(n, 2) for n in counts.values())
            pairs += comb(sum(counts.values()), 2)
        return _rate(matches, pairs)

    return dict(
        distinct_cases=len({case for case, _ in repeated}),
        runs=sum(map(len, repeated.values())),
        pairs=sum(comb(len(group), 2) for group in repeated.values()),
        no_candidates=sum(not row["candidates"] for group in repeated.values() for row in group),
        undetermined=sum(row["final"] is None for group in repeated.values() for row in group),
        top1=agreement(lambda row: row["candidates"][0] if row["candidates"] else None),
        candidate_set=agreement(lambda row: frozenset(row["candidates"]) or None),
        final=agreement(lambda row: row["final"]),
    )


def _summary(rows: list[dict]) -> dict:
    statuses = Counter(row["status"] for row in rows)
    scored = [row for row in rows if row["status"] == "scored"]
    n = len(scored)
    transitions = Counter(row["transition"] for row in scored)
    initial = sum(row["top1"] for row in scored)
    covered = sum(row["top3"] for row in scored)
    reviewed = sum(row["reviewed"] for row in rows)
    return dict(
        runs=len(rows), distinct_cases=len({r["case_id"] for r in rows}),
        scored=n, no_image=statuses["no_image"], no_reference=statuses["no_reference"],
        no_candidates=sum(not row["candidates"] for row in scored),
        undetermined=sum(row["final"] is None for row in scored),
        **{key: _rate(sum(row[key] for row in scored), n) for key in (
            "top1", "top2", "top3", "final_correct", "top1_component", "any_candidate_component", "final_component",
        )},
        stability=_stability(rows),
        transitions={key: transitions[key] for key in _TRANSITIONS.values()},
        correction=_rate(transitions["corrected"], n - initial),
        regression=_rate(transitions["regressed"], initial),
        retention=_rate(transitions["retained"], initial),
        correctable_success=_rate(transitions["corrected"], covered - initial),
        missing_candidate=_rate(n - covered, n),
        review_coverage=_rate(reviewed, sum(row["rechecks"] for row in rows)),
        recheck_effectiveness=_rate(sum(row["effective"] for row in rows), reviewed),
    )


def evaluate(
    traces: Iterable[MDDTrace],
    references: Mapping[str, str | None],
    annotations: Mapping[str, list[bool | None]] | None = None,
) -> dict:
    """按研究编号连接已完成的结果。缺少可比较标签的病例保留在 rows 中。"""
    labels = {key: _canonical(value) for key, value in references.items() if value is not None}
    annotations = annotations or {}
    seen = set()
    paired = set()
    groups = defaultdict(list)
    rows = []
    for trace in traces:
        if trace.run_id in seen:
            raise ValueError("检测到重复的运行编号，不能重复计数")
        seen.add(trace.run_id)
        if trace.pair_id:
            key = (trace.case_id, trace.ablation_mode, trace.pair_id)
            if key in paired:
                raise ValueError("同一配对任务中同组、同病例的结果不能作为独立重复运行")
            paired.add(key)
        row = _score(trace, labels.get(trace.case_id), annotations.get(trace.run_id))
        groups[row["mode"]].append(row)
        rows.append(row)
    if set(annotations) - seen:
        raise ValueError("人工批注含有未提交的运行编号")
    return {"groups": {key: _summary(group) for key, group in groups.items()}, "rows": rows}


def _unique(pairs):
    values = dict(pairs)
    if len(values) != len(pairs):
        raise ValueError("请检查 JSON 中的重复编号")
    return values


def _load_mapping(path: Path) -> dict:
    data = json.loads(path.read_bytes(), object_pairs_hook=_unique)
    if not isinstance(data, dict):
        raise ValueError("参考标签和人工批注均须使用以编号为键的 JSON 对象")
    return data


def _load_traces(paths: list[Path]) -> Iterable[MDDTrace]:
    for i, path in enumerate(paths, 1):
        try:
            yield MDDTrace.model_validate_json(path.read_bytes())
        except (ValueError, OSError, LookupError, TypeError):
            # 模型校验异常可能带有长段原文，不将其输出到评价日志。
            raise ValueError(f"第 {i} 份 Trace 读取或完整性校验失败，未生成评分") from None


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--references", type=Path, required=True, help="脱敏病例代号到完整影像模式的 JSON")
    parser.add_argument("--annotations", type=Path, help="可选的逐次人工复核批注 JSON")
    parser.add_argument("traces", type=Path, nargs="+", help="已完成会诊的 *_trace.json")
    args = parser.parse_args(argv)
    try:
        data = evaluate(_load_traces(args.traces), _load_mapping(args.references),
                        _load_mapping(args.annotations) if args.annotations else None)
    except OSError:
        parser.error("无法读取参考标签或人工批注")
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
