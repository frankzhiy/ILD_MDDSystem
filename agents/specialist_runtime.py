"""专科 Agent 共用的受限工具循环运行时原语（模型解析、人群护栏、指南检索与引用校验）。"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, field
import json
import re
from typing import Any, Protocol

from pydantic import BaseModel, Field
from pydantic_ai import Agent, ModelRetry, RunContext, UsageLimits
from pydantic_ai.models import Model

from configs.llm_config import LLMConfig, LLMParams, load_llm_config, load_llm_params
from llm.client import create_model
from schemas.mdd_state import SpecialistRecheckResult, TargetedQuery
from schemas.specialist_opinion import SpecialistOpinion, Specialty
from tools.ragflow.retrieve import (
    DiagnosticClinicalStage,
    DiseaseDomain,
    PopulationGroup,
    RagFlowRetriever,
    RetrievalFilter,
    RetrievalResult,
    SpecialScenario,
)

_YEARS_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:岁|years?|yrs?|y\b)", re.IGNORECASE)
_SUB_YEAR_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*(?:个?月|months?|mos?|周|weeks?|天|days?)",
    re.IGNORECASE,
)


class GuidelineRetriever(Protocol):
    """指南检索接口契约，供正式 RAGFlow 检索器与单测替身共用。"""

    def retrieve(self, query: str, filt: RetrievalFilter | None = None) -> RetrievalResult: ...


class SpecialistRunResult(BaseModel):
    """专科初评完整产出，含结构化意见与本轮检索留痕。"""

    opinion: SpecialistOpinion
    retrieval_trace: list[RetrievalResult] = Field(default_factory=list)


class SpecialistRecheckRunResult(BaseModel):
    """专科复核完整产出，含逐条答复、更新后意见与本轮检索留痕。"""

    result: SpecialistRecheckResult
    retrieval_trace: list[RetrievalResult] = Field(default_factory=list)


@dataclass
class SpecialistRagDeps:
    """挂载指南检索工具的专科单次运行依赖容器。"""

    retriever: GuidelineRetriever
    population_group: PopulationGroup
    retrieval_trace: list[RetrievalResult] = field(default_factory=list)


def infer_population_group(age: str | None) -> PopulationGroup:
    """根据基础锚点年龄判定指南检索人群护栏（未满 18 岁转入儿科隔离）。"""
    if not age or not age.strip():
        return "adult"

    text = age.strip()
    year_match = _YEARS_RE.search(text)
    if year_match:
        return "pediatric" if float(year_match.group(1)) < 18.0 else "adult"

    if _SUB_YEAR_RE.search(text):
        return "pediatric"

    if text.isdigit():
        return "pediatric" if int(text) < 18 else "adult"

    return "adult"


def resolve_specialist_model(
    role: str,
    model: Model | None,
    config: LLMConfig | LLMParams | None,
) -> tuple[Model, LLMParams]:
    """解析指定专科角色的 LLM 实例与采样参数。"""
    if model is None:
        if isinstance(config, LLMConfig):
            return create_model(config)
        overrides = config.model_dump() if config is not None else {}
        return create_model(load_llm_config(role, **overrides))

    params = config if config is not None else load_llm_params(role)
    return model, params


def resolve_effective_max_steps(
    role: str,
    params: LLMParams,
    max_steps: int | None,
) -> int:
    """校验并确定单次专科运行的最大请求步数上限。"""
    effective = max_steps if max_steps is not None else params.max_steps
    if effective is None or effective < 1:
        raise ValueError(f"{role} 角色必须配置有效的正整数 max_steps")
    return effective


def execute_guideline_search(
    deps: SpecialistRagDeps,
    *,
    query: str,
    disease_domains: Sequence[DiseaseDomain],
    allowed_domains: Sequence[DiseaseDomain],
    special_scenarios: Sequence[SpecialScenario] | None = None,
    clinical_stages: Sequence[DiagnosticClinicalStage] | None = None,
    empty_domains_hint: str,
) -> str:
    """带硬护栏与留痕记录的指南检索执行。"""
    if not disease_domains:
        raise ModelRetry(empty_domains_hint)
    filt = RetrievalFilter(
        disease_domains=list(disease_domains),
        special_scenarios=list(special_scenarios) if special_scenarios is not None else None,
        clinical_stages=list(clinical_stages) if clinical_stages is not None else None,
        population_group=deps.population_group,
        allowed_domains=list(allowed_domains),
    )
    result = deps.retriever.retrieve(query, filt)
    deps.retrieval_trace.append(result)
    return result.format_for_agent()


def collect_valid_chunk_ids(retrieval_traces: Sequence[RetrievalResult]) -> set[str]:
    """汇总检索留痕中出现过的所有真实指南片段编号。"""
    return {
        chunk.chunk_id
        for result in retrieval_traces
        for chunk in result.chunks
    }


def validate_chunk_ids(
    referenced_ids: Sequence[str],
    retrieval_traces: Sequence[RetrievalResult],
) -> None:
    """校验引用的 chunk_id 全部来自给定检索留痕，否则触发重试。"""
    valid_chunk_ids = collect_valid_chunk_ids(retrieval_traces)
    unknown_ids = sorted(set(referenced_ids) - valid_chunk_ids)
    if unknown_ids:
        raise ModelRetry(
            f"存在未实际检索返回过的 chunk_id: {unknown_ids}。"
            "仅允许引用真实返回过的指南片段；若未检索到，请清空对应引用。"
        )


def validate_guideline_citations(
    output: SpecialistOpinion,
    retrieval_trace: Sequence[RetrievalResult],
) -> SpecialistOpinion:
    """校验输出引用的所有 chunk_id 均来自本轮真实指南召回，否则触发重试。"""
    referenced_ids = [c.chunk_id for c in output.cited_guidelines] + [
        cid for item in output.reasoning_chain for cid in item.cited_chunk_ids
    ]
    validate_chunk_ids(referenced_ids, retrieval_trace)
    return output


def validate_recheck_output(
    result: SpecialistRecheckResult,
    *,
    expected_queries: Sequence[TargetedQuery],
    retrieval_traces: Sequence[RetrievalResult],
) -> SpecialistRecheckResult:
    """校验复核答复覆盖全部核查问题，且所有指南引用均真实可溯源。"""
    expected_ids = [q.query_id for q in expected_queries]
    responded_ids = [r.query_id for r in result.responses]
    missing_ids = [qid for qid in expected_ids if qid not in set(responded_ids)]
    if missing_ids:
        raise ModelRetry(
            f"缺少对核查请求 {missing_ids} 的答复，请逐条回复收到的全部核查问题。"
        )
    unexpected_ids = [qid for qid in responded_ids if qid not in set(expected_ids)]
    if unexpected_ids:
        raise ModelRetry(
            f"存在未派发过的核查请求编号 {unexpected_ids}，请仅使用本次下发的请求编号。"
        )

    referenced_ids = (
        [cid for resp in result.responses for cid in resp.cited_chunk_ids]
        + [c.chunk_id for c in result.updated_opinion.cited_guidelines]
        + [
            cid
            for item in result.updated_opinion.reasoning_chain
            for cid in item.cited_chunk_ids
        ]
    )
    validate_chunk_ids(referenced_ids, retrieval_traces)
    return result


def align_recheck_result(
    result: SpecialistRecheckResult,
    *,
    case_id: str,
    specialty: Specialty,
) -> SpecialistRecheckResult:
    """强制对齐复核产出中的病例编号与专科归属。"""
    aligned_responses = [
        resp.model_copy(update={"target_specialty": specialty})
        for resp in result.responses
    ]
    aligned_opinion = result.updated_opinion.model_copy(
        update={"case_id": case_id, "specialty": specialty}
    )
    return result.model_copy(
        update={
            "responses": aligned_responses,
            "updated_opinion": aligned_opinion,
        }
    )


def format_targeted_queries(queries: Sequence[TargetedQuery]) -> str:
    """将待核查问题格式化为去偏置的临床核查包。"""
    payload = [
        {
            "query_id": query.query_id,
            "question": query.question,
            "objective_context": query.objective_context,
        }
        for query in queries
    ]
    return json.dumps(payload, ensure_ascii=False, indent=2)


def run_clinical_recheck_session(
    *,
    role: Specialty,
    case_id: str,
    age: str | None,
    view_json: str,
    prior_opinion: SpecialistOpinion,
    queries: Sequence[TargetedQuery],
    system_prompt: str,
    register_tools: Callable[[Agent[SpecialistRagDeps, SpecialistRecheckResult]], None],
    prior_retrieval_trace: Sequence[RetrievalResult] = (),
    model: Model | None = None,
    config: LLMConfig | LLMParams | None = None,
    retriever: GuidelineRetriever | None = None,
    max_steps: int | None = None,
) -> SpecialistRecheckRunResult:
    """执行临床专科受控解封复核的共用运行时。"""
    if not queries:
        raise ValueError("queries 不能为空")

    resolved_model, params = resolve_specialist_model(role, model, config)
    effective_max_steps = resolve_effective_max_steps(role, params, max_steps)

    agent: Agent[SpecialistRagDeps, SpecialistRecheckResult] = Agent(
        model=resolved_model,
        deps_type=SpecialistRagDeps,
        output_type=SpecialistRecheckResult,
        system_prompt=system_prompt,
    )
    register_tools(agent)

    @agent.output_validator
    def _validate_outputs(
        ctx: RunContext[SpecialistRagDeps],
        output: SpecialistRecheckResult,
    ) -> SpecialistRecheckResult:
        return validate_recheck_output(
            output,
            expected_queries=queries,
            retrieval_traces=[*prior_retrieval_trace, *ctx.deps.retrieval_trace],
        )

    user_prompt = (
        f"case_id: {case_id}\n\n"
        f"clinical_record:\n{view_json}\n\n"
        f"prior_opinion:\n{prior_opinion.model_dump_json(indent=2)}\n\n"
        f"targeted_queries:\n{format_targeted_queries(queries)}"
    )
    population_group = infer_population_group(age)

    cm = nullcontext(retriever) if retriever is not None else RagFlowRetriever()
    with cm as active_retriever:
        deps = SpecialistRagDeps(
            retriever=active_retriever,
            population_group=population_group,
        )
        run_result = agent.run_sync(
            user_prompt,
            deps=deps,
            model_settings=params.model_settings(),
            usage_limits=UsageLimits(request_limit=effective_max_steps),
        )

    aligned = align_recheck_result(
        run_result.output,
        case_id=case_id,
        specialty=role,
    )
    return SpecialistRecheckRunResult(
        result=aligned,
        retrieval_trace=list(deps.retrieval_trace),
    )
