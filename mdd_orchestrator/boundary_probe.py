"""机制 B 与机制 C 共用的隔离反事实决策边界探针。"""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
import json
from pathlib import Path
import re
from typing import Any, Literal

from pydantic import BaseModel, Field
from pydantic_ai import Agent, UsageLimits
from pydantic_ai.models import Model

from agents.specialist_runtime import (
    collect_opinion_fact_ids,
    managed_specialist_model,
    validate_fact_ids,
)
from configs.llm_config import LLMConfig, LLMParams
from llm.client import ProgressCallback, run_agent_sync
from schemas.mdd_state import DiagnosticAxisState, SharedMDDState, ObservedEvidenceItem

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

_EQUIVALENCE_SYSTEM_PROMPT = "判断两个名称是否指向同一主要病因。忽略语言、简称和表型修饰的差别，保留实质病因差异。"


class EtiologyEquivalenceVerdict(BaseModel):
    """两个慢性/主要 ILD 诊断名称是否指代同一临床疾病实体。"""

    equivalent: bool = Field(
        description="两个临床诊断名称是否指代同一慢性/主要 ILD 疾病实体。"
    )
    reason: str = Field(default="", description="一句简明理由。")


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


def are_etiologies_equivalent(
    label_a: str,
    label_b: str,
    *,
    model: Model | None = None,
    config: LLMConfig | LLMParams | None = None,
    on_progress: ProgressCallback | None = None,
) -> bool:
    """判断两个慢性/主要 ILD 诊断名称是否等价；仅字面不同且均非空时调用轻量无状态判定。"""
    norm_a = normalize_etiology_label(label_a)
    norm_b = normalize_etiology_label(label_b)
    if norm_a == norm_b:
        return True
    if not norm_a or not norm_b:
        return False

    payload = json.dumps(
        {"label_a": label_a.strip(), "label_b": label_b.strip()},
        ensure_ascii=False,
        separators=(",", ":"),
    )
    with managed_specialist_model("independent", model, config) as (
        resolved_model,
        params,
    ):
        probe_params = _probe_params(params)
        agent: Agent[None, EtiologyEquivalenceVerdict] = Agent(
            model=resolved_model,
            output_type=EtiologyEquivalenceVerdict,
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
    return run_result.output.equivalent


def states_differ(
    baseline: DiagnosticAxisState,
    perturbed: DiagnosticAxisState,
    *,
    check_pattern: bool = True,
    check_etiology: bool = True,
    semantic_check: bool = False,
    model: Model | None = None,
    config: LLMConfig | LLMParams | None = None,
    on_progress: ProgressCallback | None = None,
) -> list[FlippedAxis]:
    """比较基线与扰动后核心诊断轴状态，返回发生翻转的轴名列表。"""
    flipped: list[FlippedAxis] = []
    if check_pattern and (
        normalize_pattern_label(baseline.imaging_pattern)
        != normalize_pattern_label(perturbed.imaging_pattern)
    ):
        flipped.append("imaging_pattern")
    if check_etiology:
        norm_base = normalize_etiology_label(baseline.primary_etiology)
        norm_pert = normalize_etiology_label(perturbed.primary_etiology)
        if norm_base != norm_pert:
            if semantic_check and norm_base and norm_pert:
                if not are_etiologies_equivalent(
                    baseline.primary_etiology,
                    perturbed.primary_etiology,
                    model=model,
                    config=config,
                    on_progress=on_progress,
                ):
                    flipped.append("primary_etiology")
            else:
                flipped.append("primary_etiology")
    if baseline.anchor_stable and not perturbed.anchor_stable:
        flipped.append("anchor_stable")
    return flipped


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
                or set(ids).intersection(state.pending_fact_ids)
                or set(ids) <= state.source_facts.keys()
            ):
                continue
            key = f"{item.dimension}　{item.finding}".strip()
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
            a = pivot.assessment
            if a and a.action == "limit":
                first.statement += f"（{a.finding}）"
            if (
                a
                and a.action == "correct"
                and first.evidence_id not in state.source_facts
            ):
                first.statement = a.finding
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
        agent: Agent[None, DiagnosticAxisState] = Agent(
            model=resolved_model,
            output_type=DiagnosticAxisState,
            system_prompt=system_prompt,
            retries=params.max_retries,
        )

        @agent.output_validator
        def _bind(axis: DiagnosticAxisState) -> DiagnosticAxisState:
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
    return run_result.output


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
