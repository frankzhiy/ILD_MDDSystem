"""风湿免疫专科 Agent 初评入口（仅消费 RheumatologyView，输出 SpecialistOpinion）。"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal, get_args

from pydantic_ai import Agent, RunContext
from pydantic_ai.models import Model

from agents.specialist_runtime import (
    GuidelineRetriever,
    SpecialistRagDeps,
    SpecialistRecheckRunResult,
    SpecialistRunResult,
    clinical_prompt,
    execute_guideline_search,
    infer_population_group,
    run_clinical_recheck_session,
    run_clinical_review_session,
)
from configs.llm_config import LLMConfig, LLMParams
from llm.client import ProgressCallback
from schemas.case_views import RheumatologyView
from schemas.mdd_state import TargetedQuery
from schemas.specialist_opinion import SpecialistOpinion
from tools.ragflow.retrieve import (
    DiagnosticClinicalStage,
    RetrievalResult,
    SpecialScenario,
)

# 仅开放风湿免疫相关 ILD 与通用规范域，避免在缺肺功能与暴露史时越界评估纯呼吸域疾病
RheumatologyDiseaseDomain = Literal[
    "风湿免疫相关ILD",
    "通用ILD",
]
_RHEUMATOLOGY_ALLOWED_DOMAINS: tuple[RheumatologyDiseaseDomain, ...] = get_args(
    RheumatologyDiseaseDomain
)
RheumatologyRunResult = SpecialistRunResult

_PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"


def build_system_prompt(mode: Literal["initial", "recheck"] = "initial") -> str:
    return clinical_prompt(_PROMPTS_DIR, mode)


def _register_rag_tool(agent: Agent[SpecialistRagDeps, Any]) -> None:
    @agent.tool
    def search_guidelines(
        ctx: RunContext[SpecialistRagDeps],
        query: str,
        disease_domains: list[RheumatologyDiseaseDomain],
        special_scenarios: list[SpecialScenario] | None = None,
        clinical_stages: list[DiagnosticClinicalStage] | None = None,
    ) -> str:
        """检索 CTD-ILD / SARD-ILD、IPAF 及通用 ILD 诊断与评估指南片段。

        Args:
            query: 临床检索问句，聚焦风湿病分类标准、自身抗体判读、筛查指征或 IPAF 细则，建议同时包含中英文核心医学术语。
            disease_domains: 必传非空列表；检索 CTD-ILD / SARD-ILD / 肌炎相关 ILD / IPAF 指南请传 ["风湿免疫相关ILD"]，检索通用术语或肺高血压规范请传 ["通用ILD"]。
            special_scenarios: 可选特殊情境过滤，仅在明确涉及急性加重/快速进展或合并肺高血压等情境时传入，非必要不叠加以免过度收窄。
            clinical_stages: 可选诊断阶段过滤，仅在明确聚焦筛查或检查判读时传入，通常可留空以免过度筛选。
        """
        return execute_guideline_search(
            ctx.deps,
            query=query,
            disease_domains=disease_domains,
            allowed_domains=_RHEUMATOLOGY_ALLOWED_DOMAINS,
            special_scenarios=special_scenarios,
            clinical_stages=clinical_stages,
            empty_domains_hint=(
                "disease_domains 不能为空，请至少指定 1 个疾病领域："
                "检索 CTD-ILD / SARD-ILD / IPAF 指南请传 ['风湿免疫相关ILD']，"
                "检索通用术语或肺高血压规范请传 ['通用ILD']。"
            ),
        )


def run_rheumatology_review(
    case_id: str,
    view: RheumatologyView,
    *,
    model: Model | None = None,
    config: LLMConfig | LLMParams | None = None,
    retriever: GuidelineRetriever | None = None,
    max_steps: int | None = None,
    on_progress: ProgressCallback | None = None,
) -> RheumatologyRunResult:
    """执行风湿免疫科独立初评。"""
    return run_clinical_review_session(
        role="rheumatology",
        case_id=case_id,
        view=view,
        context_label="风湿免疫科视图",
        system_prompt=build_system_prompt("initial"),
        register_tools=_register_rag_tool,
        model=model,
        config=config,
        retriever=retriever,
        max_steps=max_steps,
        on_progress=on_progress,
    )


def run_rheumatology_recheck(
    case_id: str,
    view: RheumatologyView,
    *,
    prior_opinion: SpecialistOpinion,
    queries: Sequence[TargetedQuery],
    prior_retrieval_trace: Sequence[RetrievalResult] = (),
    model: Model | None = None,
    config: LLMConfig | LLMParams | None = None,
    retriever: GuidelineRetriever | None = None,
    max_steps: int | None = None,
    on_progress: ProgressCallback | None = None,
) -> SpecialistRecheckRunResult:
    """执行风湿免疫专科受控解封复核，逐条回复定向核查并更新评估意见。"""
    return run_clinical_recheck_session(
        role="rheumatology",
        case_id=case_id,
        view=view,
        prior_opinion=prior_opinion,
        queries=queries,
        system_prompt=build_system_prompt("recheck"),
        register_tools=_register_rag_tool,
        prior_retrieval_trace=prior_retrieval_trace,
        model=model,
        config=config,
        retriever=retriever,
        max_steps=max_steps,
        on_progress=on_progress,
    )
