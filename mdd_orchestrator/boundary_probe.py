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

from agents.specialist_runtime import managed_specialist_model
from configs.llm_config import LLMConfig, LLMParams
from llm.client import ProgressCallback, run_agent_sync
from schemas.mdd_state import DiagnosticAxisState, SharedMDDState
from tools.ct_quant.schema import format_quant_for_prompt

_PROMPT_PATH = Path(__file__).resolve().parent / "prompts" / "boundary_probe.md"

PerturbationKind = Literal["baseline", "remove_observed", "inject_worst_case"]
FlippedAxis = Literal["imaging_pattern", "primary_etiology"]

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
    "判断输入的两个临床诊断名称在医学上是否指代同一主要疾病实体。"
    "同一疾病的中英文、简称/全称写法差异，或一方附带同一疾病内部的血清学抗体、表型或影像修饰说明"
    "（如括号标注“（抗PL-7型）”或纤维化表型）而主病因归属不变时，视为等价。"
    "仅当主病因归属发生实质改变（例如由特发性转为特定继发/结缔组织病、"
    "由某结缔组织病转为另一种结缔组织病或重叠综合征、转为药物/放疗/职业/感染/肿瘤归因，"
    "或一方宽泛到无法归类而另一方确立特定病因）时，视为不等价。"
    "仅依据通用医学命名规则判定，不臆测病例信息。"
)

_PATTERN_MATCH_SYSTEM_PROMPT = (
    "判断输入的专科诊断文本中是否直接、显式陈述了目标 HRCT 影像模式。"
    "只有当诊断文本明确写出该影像模式或其公认中英文缩写/全称时才判定为 matched=true；"
    "严禁将纯临床病因名称（如“抗合成酶综合征”“类风湿关节炎”“系统性硬化病”等未显式指明影像模式的诊断）"
    "隐式翻译或推测为某种影像模式。"
    "仅依据字面与通用影像模式命名判定，不臆测病例信息。"
)


class EtiologyEquivalenceVerdict(BaseModel):
    """两个慢性/主要 ILD 诊断名称是否指代同一临床疾病实体。"""

    equivalent: bool = Field(
        description="两个临床诊断名称是否指代同一慢性/主要 ILD 疾病实体。"
    )
    reason: str = Field(default="", description="一句简明理由。")


class PatternMatchVerdict(BaseModel):
    """专科诊断文本是否直接显式陈述了目标 HRCT 影像模式。"""

    matched: bool = Field(
        description="诊断文本是否直接、显式陈述了目标影像模式（不得将纯临床病因名隐式翻译为影像模式）。"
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
    """探针复用 chair 模型配置，仅压低推理强度以控制延迟，保留 configs/llm.yaml 的 max_tokens。"""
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
    with managed_specialist_model("chair", model, config) as (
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
            usage_limits=UsageLimits(request_limit=max(2, probe_params.max_retries + 2)),
            on_progress=on_progress,
            label="chair:boundary_probe:equivalence",
        )
    return run_result.output.equivalent


def does_diagnosis_match_imaging_pattern(
    diagnosis: str,
    pattern_label: str,
    *,
    model: Model | None = None,
    config: LLMConfig | LLMParams | None = None,
    on_progress: ProgressCallback | None = None,
) -> bool:
    """判断专科诊断文本是否直接显式陈述目标影像模式；仅字面不等且均非空时调用轻量无状态判定。"""
    norm_diag = normalize_pattern_label(diagnosis)
    norm_pat = normalize_pattern_label(pattern_label)
    if not norm_diag or not norm_pat:
        return False
    if norm_diag == norm_pat:
        return True

    payload = json.dumps(
        {"diagnosis": diagnosis.strip(), "target_imaging_pattern": pattern_label.strip()},
        ensure_ascii=False,
        separators=(",", ":"),
    )
    with managed_specialist_model("chair", model, config) as (
        resolved_model,
        params,
    ):
        probe_params = _probe_params(params)
        agent: Agent[None, PatternMatchVerdict] = Agent(
            model=resolved_model,
            output_type=PatternMatchVerdict,
            system_prompt=_PATTERN_MATCH_SYSTEM_PROMPT,
            retries=probe_params.max_retries,
        )
        run_result = run_agent_sync(
            agent,
            payload,
            model_settings=probe_params.model_settings(),
            usage_limits=UsageLimits(request_limit=max(2, probe_params.max_retries + 2)),
            on_progress=on_progress,
            label="chair:boundary_probe:pattern_match",
        )
    return run_result.output.matched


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
    return flipped


_CONCLUSION_DIMENSION_RE = re.compile(
    r"模式识别|综合模式|影像模式判定|鉴别诊断|鉴别结论|诊断归类|结论|收口|主次排序|病因归属|最终归类"
)


def _is_conclusion_dimension(dimension: str) -> bool:
    return bool(_CONCLUSION_DIMENSION_RE.search(dimension or ""))


def are_etiologies_equivalent_batch(
    pairs: Sequence[tuple[str, str]],
    *,
    model: Model | None = None,
    config: LLMConfig | LLMParams | None = None,
    on_progress: ProgressCallback | None = None,
    max_workers: int = 4,
) -> dict[tuple[str, str], bool]:
    """去重并并发判定多组慢性/主要 ILD 诊断名称是否等价。"""
    results: dict[tuple[str, str], bool] = {}
    unique_to_call: dict[tuple[str, str], tuple[str, str]] = {}
    norm_to_originals: dict[tuple[str, str], list[tuple[str, str]]] = {}

    for raw_a, raw_b in pairs:
        pair = (raw_a, raw_b)
        if pair in results:
            continue
        norm_a = normalize_etiology_label(raw_a)
        norm_b = normalize_etiology_label(raw_b)
        if norm_a == norm_b:
            results[pair] = True
            continue
        if not norm_a or not norm_b:
            results[pair] = False
            continue
        canon_key = (norm_a, norm_b) if norm_a <= norm_b else (norm_b, norm_a)
        norm_to_originals.setdefault(canon_key, []).append(pair)
        unique_to_call.setdefault(canon_key, pair)

    if not unique_to_call:
        return results

    keys = list(unique_to_call.keys())
    workers = max(1, min(max_workers, len(keys)))

    def _eval_one(canon_key: tuple[str, str]) -> tuple[tuple[str, str], bool]:
        a_text, b_text = unique_to_call[canon_key]
        verdict = are_etiologies_equivalent(
            a_text,
            b_text,
            model=model,
            config=config,
            on_progress=on_progress,
        )
        return canon_key, verdict

    # 外部传入已绑定单一事件循环的异步客户端时退回串行，避免跨线程共享 event loop
    if workers == 1 or model is not None:
        evaluated = [_eval_one(k) for k in keys]
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(copy_context().run, _eval_one, k) for k in keys]
            evaluated = [fut.result() for fut in futures]

    for canon_key, verdict in evaluated:
        for orig_pair in norm_to_originals[canon_key]:
            results[orig_pair] = verdict
    return results


def build_anchor_free_evidence_snapshot(state: SharedMDDState) -> dict[str, Any]:
    """构建去锚定的客观证据摘要快照（剥离各科主候选结论名称与纯总结维度，减少自我锚定）。"""
    observations_by_specialty: dict[str, Any] = {}
    for spec, opinion in state.latest_opinions.items():
        objective_findings = [
            {
                "dimension": item.dimension,
                "finding": item.finding,
                "fact_ids": list(item.supporting_fact_ids),
            }
            for item in opinion.reasoning_chain
            if not _is_conclusion_dimension(item.dimension)
        ]
        # 若过滤后为空，保留原始维度以防极端测试或精简意见丢失全部证据
        if not objective_findings and opinion.reasoning_chain:
            objective_findings = [
                {
                    "dimension": item.dimension,
                    "finding": item.finding,
                    "fact_ids": list(item.supporting_fact_ids),
                }
                for item in opinion.reasoning_chain
            ]
        observations_by_specialty[spec] = {
            "reasoning_findings": objective_findings,
        }

    snapshot: dict[str, Any] = {
        "case_id": state.case_id,
        "has_hrct": state.has_hrct,
        "active_specialties": list(state.active_specialties),
        "observations_by_specialty": observations_by_specialty,
    }
    if state.pending_fact_ids:
        snapshot["pending_fact_ids"] = list(state.pending_fact_ids)
    if state.ct_quant is not None:
        snapshot["ct_quant_summary"] = format_quant_for_prompt(state.ct_quant)
    if state.arbitration_rounds:
        recheck_answers = [
            {
                "target_specialty": resp.target_specialty,
                "status": resp.status,
                "supporting_fact_ids": list(resp.supporting_fact_ids),
                "answer": resp.answer,
            }
            for rnd in state.arbitration_rounds
            for resp in rnd.responses
        ]
        if recheck_answers:
            snapshot["recheck_verification_replies"] = recheck_answers
    return snapshot


def run_boundary_probe(
    evidence_snapshot: dict[str, Any],
    *,
    perturbation_kind: PerturbationKind,
    perturbation_description: str,
    model: Model | None = None,
    config: LLMConfig | LLMParams | None = None,
    label: str = "chair:boundary_probe",
    on_progress: ProgressCallback | None = None,
) -> DiagnosticAxisState:
    """执行单次隔离反事实决策边界探针，返回扰动后的核心诊断轴状态。"""
    system_prompt = _PROMPT_PATH.read_text(encoding="utf-8").strip()
    payload = {
        "evidence_snapshot": evidence_snapshot,
        "perturbation": {
            "kind": perturbation_kind,
            "instruction": perturbation_description,
        },
    }
    user_prompt = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))

    with managed_specialist_model("chair", model, config) as (
        resolved_model,
        params,
    ):
        probe_params = _probe_params(params)
        agent: Agent[None, DiagnosticAxisState] = Agent(
            model=resolved_model,
            output_type=DiagnosticAxisState,
            system_prompt=system_prompt,
            retries=probe_params.max_retries,
        )
        run_result = run_agent_sync(
            agent,
            user_prompt,
            model_settings=probe_params.model_settings(),
            usage_limits=UsageLimits(request_limit=max(2, probe_params.max_retries + 2)),
            on_progress=on_progress,
            label=label,
        )
    return run_result.output


def run_boundary_probes_batch(
    evidence_snapshot: dict[str, Any],
    perturbations: Sequence[tuple[PerturbationKind, str, str]],
    *,
    model: Model | None = None,
    config: LLMConfig | LLMParams | None = None,
    on_progress: ProgressCallback | None = None,
    max_workers: int = 4,
) -> list[DiagnosticAxisState]:
    """并发执行多条隔离边界探针，保持上下文传播以统一记账 llm_calls。"""
    if not perturbations:
        return []
    workers = max(1, min(max_workers, len(perturbations)))
    if workers == 1:
        return [
            run_boundary_probe(
                evidence_snapshot,
                perturbation_kind=kind,
                perturbation_description=desc,
                model=model,
                config=config,
                label=label,
                on_progress=on_progress,
            )
            for kind, desc, label in perturbations
        ]

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [
            pool.submit(
                copy_context().run,
                run_boundary_probe,
                evidence_snapshot,
                perturbation_kind=kind,
                perturbation_description=desc,
                model=model,
                config=config,
                label=label,
                on_progress=on_progress,
            )
            for kind, desc, label in perturbations
        ]
        return [fut.result() for fut in futures]
