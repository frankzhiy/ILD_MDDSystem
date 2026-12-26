"""病理专科 Agent 初评入口（条件激活，仅消费 PathologyView，输出 SpecialistOpinion）。"""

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
from schemas.case_views import PathologyView
from schemas.mdd_state import TargetedQuery
from schemas.specialist_opinion import SpecialistOpinion
from tools.ragflow.retrieve import (
    DiagnosticClinicalStage,
    RetrievalResult,
    SpecialScenario,
)

# 排除纯影像早期筛查概念 "间质性肺异常(ILA)"，开放通用活检规范与跨病种病理诊断域
PathologyDiseaseDomain = Literal[
    "通用ILD",
    "纤维化性ILD与IPF/PPF",
    "风湿免疫相关ILD",
    "过敏性肺炎",
    "结节病",
    "其他特发性间质性肺炎",
    "罕见与遗传性ILD",
    "职业与粉尘相关ILD",
    "药物与放疗相关肺损伤",
    "感染相关ILD",
]
_PATHOLOGY_ALLOWED_DOMAINS: tuple[PathologyDiseaseDomain, ...] = get_args(
    PathologyDiseaseDomain
)
PathologyRunResult = SpecialistRunResult

_PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"


def build_system_prompt(mode: Literal["initial", "recheck"] = "initial") -> str:
    return clinical_prompt(_PROMPTS_DIR, mode)


def _register_rag_tool(agent: Agent[SpecialistRagDeps, Any]) -> None:
    @agent.tool
    def search_guidelines(
        ctx: RunContext[SpecialistRagDeps],
        query: str,
        disease_domains: list[PathologyDiseaseDomain],
        special_scenarios: list[SpecialScenario] | None = None,
        clinical_stages: list[DiagnosticClinicalStage] | None = None,
    ) -> str:
        """检索 ILD 活检病理规范、形态学分级标准与分类指南片段。

        Args:
            query: 病理检索问句，聚焦组织形态学分级标准、活检标本评估或鉴别要点，建议同时包含中英文核心术语。
            disease_domains: 必传非空列表；检索活检规范、冷冻肺活检判读或通用形态学分类更新时请传 ["通用ILD"]，查特定病种病理标准时按形态学疑点选择对应疾病领域。
            special_scenarios: 可选特殊情境过滤，仅在指向明确时传入，非必要不叠加以免过度收窄。
            clinical_stages: 可选诊断阶段过滤，仅在明确聚焦检查判读或诊断鉴别时传入，通常可留空以免过度筛选。
        """
        return execute_guideline_search(
            ctx.deps,
            query=query,
            disease_domains=disease_domains,
            allowed_domains=_PATHOLOGY_ALLOWED_DOMAINS,
            special_scenarios=special_scenarios,
            clinical_stages=clinical_stages,
            empty_domains_hint=(
                "disease_domains 不能为空，请至少指定 1 个与当前病理疑点最相关的疾病领域；"
                "检索活检规范、冷冻肺活检判读或通用形态分类标准时请传 ['通用ILD']。"
            ),
        )


def run_pathology_review(
    case_id: str,
    view: PathologyView,
    *,
    model: Model | None = None,
    config: LLMConfig | LLMParams | None = None,
    retriever: GuidelineRetriever | None = None,
    max_steps: int | None = None,
    on_progress: ProgressCallback | None = None,
) -> PathologyRunResult:
    """执行病理科独立初评。"""
    return run_clinical_review_session(
        role="pathology",
        case_id=case_id,
        view=view,
        context_label="病理科视图",
        system_prompt=build_system_prompt("initial"),
        register_tools=_register_rag_tool,
        model=model,
        config=config,
        retriever=retriever,
        max_steps=max_steps,
        on_progress=on_progress,
    )


def run_pathology_recheck(
    case_id: str,
    view: PathologyView,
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
    """执行病理专科受控解封复核，逐条回复定向核查并更新评估意见。"""
    return run_clinical_recheck_session(
        role="pathology",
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
