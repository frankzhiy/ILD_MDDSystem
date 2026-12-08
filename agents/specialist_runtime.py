"""专科 Agent 共用的受限工具循环运行时原语（模型解析、人群护栏、指南检索与引用校验）。"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
import re
from typing import Protocol

from pydantic import BaseModel, Field
from pydantic_ai import ModelRetry
from pydantic_ai.models import Model

from configs.llm_config import LLMConfig, LLMParams, load_llm_config, load_llm_params
from llm.client import create_model
from schemas.specialist_opinion import SpecialistOpinion
from tools.ragflow.retrieve import (
    DiagnosticClinicalStage,
    DiseaseDomain,
    PopulationGroup,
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


def validate_guideline_citations(
    output: SpecialistOpinion,
    retrieval_trace: Sequence[RetrievalResult],
) -> SpecialistOpinion:
    """校验输出引用的所有 chunk_id 均来自本轮真实指南召回，否则触发重试。"""
    valid_chunk_ids = {
        chunk.chunk_id
        for result in retrieval_trace
        for chunk in result.chunks
    }
    referenced_ids = [c.chunk_id for c in output.cited_guidelines] + [
        cid for item in output.reasoning_chain for cid in item.cited_chunk_ids
    ]
    unknown_ids = sorted(set(referenced_ids) - valid_chunk_ids)
    if unknown_ids:
        raise ModelRetry(
            f"存在本轮指南检索未返回过的 chunk_id: {unknown_ids}。"
            "仅允许引用本轮 search_guidelines 实际返回的片段；若未检索到，请清空对应引用。"
        )
    return output
