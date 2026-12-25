"""风湿免疫专科 Agent 初评入口（仅消费 RheumatologyView，输出 SpecialistOpinion）。"""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Literal, get_args

from pydantic_ai import Agent, ModelRetry, RunContext, UsageLimits
from pydantic_ai.models import Model

from agents import load_shared_mental_model
from agents.specialist_runtime import (
    clinical_record_json,
    GuidelineRetriever,
    SpecialistRagDeps,
    SpecialistRecheckRunResult,
    SpecialistRunResult,
    collect_opinion_fact_ids,
    clinical_output,
    fact_choices,
    guideline_choices,
    execute_guideline_search,
    infer_population_group,
    managed_specialist_model,
    resolve_effective_max_steps,
    run_clinical_recheck_session,
    validate_fact_ids,
    validate_guideline_citations,
    validate_pending_status,
)
from configs.llm_config import LLMConfig, LLMParams
from llm.client import ProgressCallback, run_agent_sync
from schemas.case_views import RheumatologyView, normalize_case_id
from schemas.mdd_state import TargetedQuery
from schemas.specialist_opinion import SpecialistOpinion
from tools.ragflow.retrieve import (
    DiagnosticClinicalStage,
    RagFlowRetriever,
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


def _prompt_files(mode: Literal["initial", "recheck"] = "initial") -> tuple[str, ...]:
    task_file = "initial_review.md" if mode == "initial" else "recheck_review.md"
    return ("clinical_reasoning.md", "rag_tool.md", task_file)


def _load_prompt_sections(mode: Literal["initial", "recheck"] = "initial") -> list[str]:
    return [
        (_PROMPTS_DIR / filename).read_text(encoding="utf-8").strip()
        for filename in _prompt_files(mode)
    ]


def build_system_prompt(mode: Literal["initial", "recheck"] = "initial") -> str:
    """拼接全队静态规约与风湿科模块化提示词（临床推理 + RAG 工具 + 任务要求）。"""
    sections = [load_shared_mental_model(), *_load_prompt_sections(mode)]
    return "\n\n".join(sections)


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


def _rheumatology_fact_ids(view: RheumatologyView) -> list[str]:
    return [fact.fact_id for fact in view.clinical_facts]


def _build_agent(
    model: Model,
    *,
    valid_fact_ids: Sequence[str],
    pending: dict[str, str],
    retries: int,
) -> Agent[SpecialistRagDeps, SpecialistOpinion]:
    agent = Agent(
        model=model,
        deps_type=SpecialistRagDeps,
        output_type=SpecialistOpinion,
        capabilities=[clinical_output("rheumatology"), fact_choices(valid_fact_ids), guideline_choices()],
        system_prompt=build_system_prompt("initial"),
        retries=retries,
    )
    _register_rag_tool(agent)

    @agent.output_validator
    def _validate_outputs(
        ctx: RunContext[SpecialistRagDeps],
        output: SpecialistOpinion,
    ) -> SpecialistOpinion:
        if output.pattern_candidates:
            raise ModelRetry("请仅登记本科鉴别与事实，不另行提名影像模式")
        validated = validate_guideline_citations(output, ctx.deps.retrieval_trace)
        validate_pending_status(validated, pending)
        validate_fact_ids(
            collect_opinion_fact_ids(validated),
            valid_fact_ids,
            context_label="风湿免疫科视图",
        )
        return validated

    return agent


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
    """执行风湿免疫专科独立初评，返回强校验 SpecialistOpinion 与 RAG 检索记录。"""
    case_id = normalize_case_id(case_id)
    with managed_specialist_model("rheumatology", model, config) as (
        resolved_model,
        params,
    ):
        effective_max_steps = resolve_effective_max_steps("rheumatology", params, max_steps)

        agent = _build_agent(
            resolved_model,
            valid_fact_ids=_rheumatology_fact_ids(view),
            pending={f.fact_id: f.content for f in view.clinical_facts if f.polarity == "pending"},
            retries=params.max_retries,
        )
        user_prompt = f"case_id: {case_id}\n\n{clinical_record_json(view.model_dump(mode='json'))}"
        population_group = infer_population_group(view.base_anchors.age)

        cm = nullcontext(retriever) if retriever is not None else RagFlowRetriever()
        with cm as active_retriever:
            deps = SpecialistRagDeps(
                retriever=active_retriever,
                population_group=population_group,
            )
            run_result = run_agent_sync(
                agent,
                user_prompt,
                deps=deps,
                model_settings=params.model_settings(),
                usage_limits=UsageLimits(request_limit=effective_max_steps),
                on_progress=on_progress,
                label="rheumatology",
            )

    opinion = run_result.output.model_copy(
        update={"case_id": case_id, "specialty": "rheumatology"}
    )
    return RheumatologyRunResult(
        opinion=opinion,
        retrieval_trace=list(deps.retrieval_trace),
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
        age=view.base_anchors.age,
        view_json=view.model_dump_json(),
        prior_opinion=prior_opinion,
        queries=queries,
        system_prompt=build_system_prompt("recheck"),
        register_tools=_register_rag_tool,
        valid_fact_ids=_rheumatology_fact_ids(view),
        prior_retrieval_trace=prior_retrieval_trace,
        model=model,
        config=config,
        retriever=retriever,
        max_steps=max_steps,
        on_progress=on_progress,
    )
