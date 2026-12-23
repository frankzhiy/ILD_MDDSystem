"""机制 B 与机制 C 共用的隔离反事实决策边界探针。"""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
import json
from pathlib import Path
import re
from typing import Any, Literal

from pydantic import create_model
from pydantic_ai import Agent, UsageLimits
from pydantic_ai.models import Model

from agents.specialist_runtime import (
    validate_patient_description,
    collect_opinion_fact_ids,
    managed_specialist_model,
    reference_choices,
    validate_fact_ids,
)
from configs.llm_config import LLMConfig, LLMParams
from llm.client import ProgressCallback, run_agent_sync
from schemas.mdd_state import DiagnosticAxisState, SharedMDDState, ObservedEvidenceItem, PerturbedAxis

_PROMPT_PATH = Path(__file__).resolve().parent / "prompts" / "boundary_probe.md"

BASELINE_LABEL = "independent:full_evidence"
PRIMARY_AXES = frozenset({"primary_etiology", "anchor_stable"})
FlippedAxis = Literal["imaging_pattern", "primary_etiology", "anchor_stable"]

_SPACE_PUNCT_RE = re.compile(r"[\s,，;；:：、。()（）\[\]【】/\\\-–—_]+")

_GENERIC_ETIOLOGY_SUFFIXES: tuple[str, ...] = (
    "相关间质性肺疾病",
    "合并间质性肺疾病",
    "伴间质性肺疾病",
    "相关间质性肺炎",
    "合并间质性肺炎",
    "相关ild",
    "合并ild",
    "伴ild",
)

_EQUIVALENCE_SYSTEM_PROMPT = (
    "逐一对照各候选和参照所指的首选基础病因。先提取主要疾病名称，再看附加说明。"
    "同一病因返回 true，病因改变返回 false。括号中待核实或尚未证实的诊断不替代主要疾病。"
    "双方仍明确指向同一种疾病时，语言、简称、亚型详略、受累表现和确信程度的变化均视为同一病因。"
    "仅共享一类疾病、改为其他疾病或只剩肺部表现时，保留病因差异。"
)


def _compact_token(text: str) -> str:
    return _SPACE_PUNCT_RE.sub("", text).casefold()


def normalize_pattern_label(label: str | None) -> str:
    """对权威 HRCTPattern 标签做空白标点折叠与大小写归一化。"""
    if not label:
        return ""
    return _compact_token(label)


def normalize_etiology_label(label: str | None) -> str:
    """对慢性/主要 ILD 病因标签做通用字符清洗与通用后缀剥离（零病种词典）。"""
    if not label:
        return ""
    compact = _compact_token(label)
    if not compact:
        return ""
    for suffix in _GENERIC_ETIOLOGY_SUFFIXES:
        if compact.endswith(suffix) and len(compact) > len(suffix):
            compact = compact[: -len(suffix)]
            break
    return compact


def _probe_params(params: LLMParams) -> LLMParams:
    """名称等价判定沿用独立评估模型的参数，降低推理开销。"""
    return params.model_copy(update={"reasoning_effort": "low"})


def _equivalent_names(reference, names, *, model, config, on_progress) -> set[str]:
    # 同一批的每个候选只需一次是非判断，疾病原名留在程序端。
    candidates = {f"candidate_{i}": name for i, name in enumerate(names, 1)}
    comparison = create_model("EtiologyComparison", **{key: (bool, ...) for key in candidates})
    payload = json.dumps(
        {"reference": reference, "candidates": candidates},
        ensure_ascii=False, separators=(",", ":"),
    )
    with managed_specialist_model("independent", model, config) as (
        resolved_model,
        params,
    ):
        probe_params = _probe_params(params)
        agent = Agent(
            model=resolved_model,
            output_type=comparison,
            system_prompt=_EQUIVALENCE_SYSTEM_PROMPT,
            retries=probe_params.max_retries,
        )
        run_result = run_agent_sync(
            agent,
            payload,
            model_settings=probe_params.model_settings(),
            usage_limits=UsageLimits(
                request_limit=max(2, probe_params.max_retries + 2)
            ),
            on_progress=on_progress,
            label="independent:equivalence",
        )
    return {candidates[key] for key, same in run_result.output.model_dump().items() if same}


def compare_states(
    baseline: DiagnosticAxisState,
    perturbed: Sequence[DiagnosticAxisState],
    *,
    check_pattern: bool = True,
    check_etiology: bool = True,
    semantic_check: bool = True,
    model: Model | None = None,
    config: LLMConfig | LLMParams | None = None,
    on_progress: ProgressCallback | None = None,
) -> list[list[FlippedAxis]]:
    """每批共用参照病因。先按名称去重，仅将字面无法判定的名称交给独立评估。"""
    base = normalize_etiology_label(baseline.primary_etiology)
    candidates = {normalize_etiology_label(s.primary_etiology): s.primary_etiology for s in perturbed}
    equivalent = {base}
    names = [v for k, v in candidates.items() if k and k != base]
    if check_etiology and semantic_check and base and names:
        matches = _equivalent_names(
            baseline.primary_etiology, names, model=model, config=config, on_progress=on_progress,
        )
        equivalent.update(k for k, v in candidates.items() if v in matches)

    comparisons = []
    for state in perturbed:
        flipped: list[FlippedAxis] = []
        if check_pattern and normalize_pattern_label(baseline.imaging_pattern) != normalize_pattern_label(state.imaging_pattern):
            flipped.append("imaging_pattern")
        if check_etiology and normalize_etiology_label(state.primary_etiology) not in equivalent:
            flipped.append("primary_etiology")
        if baseline.anchor_stable and not state.anchor_stable:
            flipped.append("anchor_stable")
        comparisons.append(flipped)
    return comparisons


def states_differ(baseline, perturbed, *, semantic_check=False, **kwargs) -> list[FlippedAxis]:
    return compare_states(baseline, [perturbed], semantic_check=semantic_check, **kwargs)[0]


def verified_imaging(state: SharedMDDState, reading) -> dict:
    """按所见原句及来源绑定本次回填。换片后相同序号不会覆盖新观察。"""
    if reading is None or "radiology" not in state.latest_opinions:
        return {}
    findings = state.latest_opinions["radiology"].objective_findings
    by_number = {
        str(i): (f.statement, tuple(sorted(set(f.supporting_fact_ids))))
        for i, f in enumerate(findings, 1)
    }
    return {
        by_number[n.finding_number]: n.observed
        for n in reading.clarifications
    }


def observation_index(state: SharedMDDState) -> dict[str, ObservedEvidenceItem]:
    """按原始事实去重。CT 观察可含多种征象，按观察对象区分，避免一次删除整段阅片。"""
    index: dict[str, ObservedEvidenceItem] = {}
    for spec, op in state.latest_opinions.items():
        refs = set(collect_opinion_fact_ids(op))
        for rnd in state.arbitration_rounds:
            for reply in rnd.responses:
                if reply.target_specialty == spec:
                    refs.update(reply.supporting_fact_ids)
        for fid in sorted(refs & state.source_facts.keys()):
            if fid not in index:
                index[fid] = ObservedEvidenceItem(
                    evidence_id=fid,
                    statement=state.source_facts[fid],
                    supporting_fact_ids=[fid],
                    sources=[spec],
                )
            elif spec not in index[fid].sources:
                index[fid].sources.append(spec)
        for item in op.objective_findings:
            ids = sorted(set(item.supporting_fact_ids))
            if (
                not ids
                or set(ids).intersection(state.pending_facts)
                or set(ids) <= state.source_facts.keys()
            ):
                continue
            key = item.statement
            matches = next(
                (
                    e
                    for e in index.values()
                    if e.statement == key and e.supporting_fact_ids == ids
                ),
                None,
            )
            if matches:
                if spec not in matches.sources:
                    matches.sources.append(spec)
                continue
            eid = f"obs{len(index) + 1}"
            index[eid] = ObservedEvidenceItem(
                evidence_id=eid, statement=key, supporting_fact_ids=ids, sources=[spec]
            )
    before_review: dict[str, str] = {}
    if state.falsification_result:
        # 复核可能增删同一 CT 段中的征象。按观察内容与来源匹配，避免序号偏移误删。
        result = state.falsification_result
        original = {e.evidence_id: e for e in result.observations}
        by_source = {
            (e.statement, tuple(e.supporting_fact_ids)): e for e in index.values()
        }
        for pivot in result.pivots:
            group = []
            for eid in pivot.removed_ids:
                old = original[eid]
                current = by_source.get((old.statement, tuple(old.supporting_fact_ids)))
                if current:
                    group.append(current)
            if not group:
                continue
            if pivot.withdrawn:
                for item in group:
                    index.pop(item.evidence_id, None)
                continue
            # 同源转述只保留一次，仍可追溯全部引用专科。
            first, *retellings = group
            first.sources = list(
                dict.fromkeys(spec for e in group for spec in e.sources)
            )
            for item in retellings:
                index.pop(item.evidence_id, None)
            # 限定理由留在复核记录里。只交接影像科核对过的所见，已重新阅片的条目沿用新记录。
            if pivot.verified_observation and first is by_source.get(
                (pivot.evidence.statement, tuple(pivot.evidence.supporting_fact_ids))
            ):
                before_review[first.evidence_id] = pivot.verified_observation
    for item in index.values():
        if "radiology" in item.sources:
            origin = item.statement, tuple(item.supporting_fact_ids)
            # 先用未替换的原句查最新核实表。未再次核实时才沿用 B 介入前的限制。
            item.statement = state.verified_imaging.get(
                origin, before_review.get(item.evidence_id, item.statement)
            )
    return index


def build_anchor_free_evidence_snapshot(
    state: SharedMDDState, index: dict[str, ObservedEvidenceItem]
) -> dict[str, Any]:
    """仅传客观观察。诊断、专科摘要、讨论文字和原图长文都不进入探针。"""
    return {
        "base_anchors": state.base_anchors.model_dump(exclude_none=True),
        "has_hrct": state.has_hrct,
        "observations": {k: v.statement for k, v in index.items()},
    }


def without_observations(snapshot: dict[str, Any], ids: set[str]) -> dict[str, Any]:
    return {
        **snapshot,
        "observations": {
            k: v for k, v in snapshot["observations"].items() if k not in ids
        },
    }


def run_boundary_probe(
    evidence_snapshot: dict[str, Any],
    *,
    model: Model | None = None,
    config: LLMConfig | LLMParams | None = None,
    label: str = BASELINE_LABEL,
    on_progress: ProgressCallback | None = None,
) -> DiagnosticAxisState:
    """执行单次隔离反事实决策边界探针，返回扰动后的核心诊断轴状态。"""
    system_prompt = _PROMPT_PATH.read_text(encoding="utf-8").strip()
    user_prompt = json.dumps(
        evidence_snapshot, ensure_ascii=False, separators=(",", ":")
    )
    with managed_specialist_model("independent", model, config) as (
        resolved_model,
        params,
    ):
        full = label == BASELINE_LABEL
        agent = Agent(
            model=resolved_model,
            output_type=DiagnosticAxisState if full else PerturbedAxis,
            capabilities=[reference_choices(
                "support_ids", "opposing_ids", "alternative_ids",
                choices=evidence_snapshot["observations"],
            )] if full else [],
            system_prompt=system_prompt,
            retries=params.max_retries,
        )

        if full:
            @agent.output_validator
            def _bind(axis: DiagnosticAxisState) -> DiagnosticAxisState:
                anchors = evidence_snapshot.get("base_anchors") or {}
                validate_patient_description(anchors.get("sex"), axis.rationale)
                validate_fact_ids(
                    [*axis.support_ids, *axis.opposing_ids, *axis.alternative_ids],
                    set(evidence_snapshot["observations"]),
                    context_label="客观观察",
                )
                return axis

        run_result = run_agent_sync(
            agent,
            user_prompt,
            model_settings=params.model_settings(),
            usage_limits=UsageLimits(request_limit=max(2, params.max_retries + 2)),
            on_progress=on_progress,
            label=label,
        )
    return DiagnosticAxisState.model_validate(run_result.output.model_dump())


def run_boundary_probes_batch(
    probes: Sequence[tuple[dict[str, Any], str]],
    *,
    model: Model | None = None,
    config: LLMConfig | LLMParams | None = None,
    on_progress: ProgressCallback | None = None,
    max_workers: int = 4,
) -> list[DiagnosticAxisState]:
    """并发执行多条隔离边界探针，保持上下文传播以统一记账 llm_calls。"""
    if not probes:
        return []
    with ThreadPoolExecutor(max_workers=min(max_workers, len(probes))) as pool:
        futures = [
            pool.submit(
                copy_context().run,
                run_boundary_probe,
                snapshot,
                model=model,
                config=config,
                label=label,
                on_progress=on_progress,
            )
            for snapshot, label in probes
        ]
        return [fut.result() for fut in futures]
