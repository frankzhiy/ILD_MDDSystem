"""呼吸专科 Agent 初评入口（仅消费 PulmonologyView，输出 SpecialistOpinion）。"""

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
from schemas.case_views import PulmonologyView
from schemas.mdd_state import TargetedQuery
from schemas.specialist_opinion import SpecialistOpinion
from tools.ragflow.retrieve import (
    DiagnosticClinicalStage,
    RetrievalResult,
    SpecialScenario,
)

# 物理排除 "风湿免疫相关ILD"，守住呼吸与风湿的检索边界
PulmonologyDiseaseDomain = Literal[
    "通用ILD",
    "间质性肺异常(ILA)",
    "纤维化性ILD与IPF/PPF",
    "过敏性肺炎",
    "结节病",
    "其他特发性间质性肺炎",
    "罕见与遗传性ILD",
    "职业与粉尘相关ILD",
    "药物与放疗相关肺损伤",
    "感染相关ILD",
]
_PULMONOLOGY_ALLOWED_DOMAINS: tuple[PulmonologyDiseaseDomain, ...] = get_args(
    PulmonologyDiseaseDomain
)
PulmonologyRunResult = SpecialistRunResult

_PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"


def build_system_prompt(mode: Literal["initial", "recheck"] = "initial") -> str:
    return clinical_prompt(_PROMPTS_DIR, mode)


def _register_rag_tool(agent: Agent[SpecialistRagDeps, Any]) -> None:
    @agent.tool
    def search_guidelines(
        ctx: RunContext[SpecialistRagDeps],
        query: str,
        disease_domains: list[PulmonologyDiseaseDomain],
        special_scenarios: list[SpecialScenario] | None = None,
        clinical_stages: list[DiagnosticClinicalStage] | None = None,
    ) -> str:
        """检索 ILD 诊断与评估指南片段。

        Args:
            query: 临床检索问句，聚焦诊断标准、鉴别要点或检查判读阈值，建议同时包含中英文核心医学术语。
            disease_domains: 必传非空列表，指定 1 个或多个与当前临床疑点最相关的疾病领域；检索通用定义、肺功能、BALF 或常规检查规范时传入 ["通用ILD"]。
            special_scenarios: 可选特殊情境过滤，仅在明确涉及急性加重/快速进展、合并肺高血压或合并肺癌等情境时传入，非必要不叠加以免过度收窄。
            clinical_stages: 可选诊断阶段过滤，仅在明确聚焦筛查或检查判读时传入，通常可留空以免过度筛选。
        """
        return execute_guideline_search(
            ctx.deps,
            query=query,
            disease_domains=disease_domains,
            allowed_domains=_PULMONOLOGY_ALLOWED_DOMAINS,
            special_scenarios=special_scenarios,
            clinical_stages=clinical_stages,
            empty_domains_hint=(
                "disease_domains 不能为空，请至少指定 1 个与当前临床问题最相关的疾病领域；"
                "检索通用定义、肺功能或常规检查判读规范时请传 ['通用ILD']。"
            ),
        )


def run_pulmonology_review(
    case_id: str,
    view: PulmonologyView,
    *,
    model: Model | None = None,
    config: LLMConfig | LLMParams | None = None,
    retriever: GuidelineRetriever | None = None,
    max_steps: int | None = None,
    on_progress: ProgressCallback | None = None,
) -> PulmonologyRunResult:
    """执行呼吸科独立初评。"""
    return run_clinical_review_session(
        role="pulmonology",
        case_id=case_id,
        view=view,
        context_label="呼吸科视图",
        system_prompt=build_system_prompt("initial"),
        register_tools=_register_rag_tool,
        model=model,
        config=config,
        retriever=retriever,
        max_steps=max_steps,
        on_progress=on_progress,
    )


def run_pulmonology_recheck(
    case_id: str,
    view: PulmonologyView,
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
    """执行呼吸专科受控解封复核，逐条回复定向核查并更新评估意见。"""
    return run_clinical_recheck_session(
        role="pulmonology",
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
