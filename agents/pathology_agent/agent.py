"""病理专科 Agent 初评入口（条件激活，仅消费 PathologyView，输出 SpecialistOpinion）。"""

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
from schemas.case_views import PathologyView, normalize_case_id
from schemas.mdd_state import TargetedQuery
from schemas.specialist_opinion import SpecialistOpinion
from tools.ragflow.retrieve import (
    DiagnosticClinicalStage,
    RagFlowRetriever,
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


def _prompt_files(mode: Literal["initial", "recheck"] = "initial") -> tuple[str, ...]:
    task_file = "initial_review.md" if mode == "initial" else "recheck_review.md"
    return ("clinical_reasoning.md", "rag_tool.md", task_file)


def _load_prompt_sections(mode: Literal["initial", "recheck"] = "initial") -> list[str]:
    return [
        (_PROMPTS_DIR / filename).read_text(encoding="utf-8").strip()
        for filename in _prompt_files(mode)
    ]


def build_system_prompt(mode: Literal["initial", "recheck"] = "initial") -> str:
    """拼接全队静态规约与病理科模块化提示词（评估框架 + RAG 工具 + 任务要求）。"""
    sections = [load_shared_mental_model(), *_load_prompt_sections(mode)]
    return "\n\n".join(sections)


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


def _pathology_fact_ids(view: PathologyView) -> list[str]:
    return [fact.fact_id for fact in view.pathology_facts]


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
        capabilities=[clinical_output("pathology"), fact_choices(valid_fact_ids), guideline_choices()],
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
            context_label="病理科视图",
        )
        return validated

    return agent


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
    """执行病理专科条件初评，仅接收含已回报组织病理记录的 PathologyView。"""
    if not any(fact.polarity != "pending" for fact in view.pathology_facts):
        raise ValueError(
            "PathologyView 不含已回报（非 pending）的肺/纵隔组织病理记录，病理科不应被激活"
        )

    case_id = normalize_case_id(case_id)
    with managed_specialist_model("pathology", model, config) as (
        resolved_model,
        params,
    ):
        effective_max_steps = resolve_effective_max_steps("pathology", params, max_steps)

        agent = _build_agent(
            resolved_model,
            valid_fact_ids=_pathology_fact_ids(view),
            pending={f.fact_id: f.content for f in view.pathology_facts if f.polarity == "pending"},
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
                label="pathology",
            )

    opinion = run_result.output.model_copy(
        update={"case_id": case_id, "specialty": "pathology"}
    )
    return PathologyRunResult(
        opinion=opinion,
        retrieval_trace=list(deps.retrieval_trace),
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
    if not any(fact.polarity != "pending" for fact in view.pathology_facts):
        raise ValueError(
            "PathologyView 不含已回报（非 pending）的肺/纵隔组织病理记录，病理科不应被激活"
        )
    return run_clinical_recheck_session(
        role="pathology",
        case_id=case_id,
        age=view.base_anchors.age,
        view_json=view.model_dump_json(),
        prior_opinion=prior_opinion,
        queries=queries,
        system_prompt=build_system_prompt("recheck"),
        register_tools=_register_rag_tool,
        valid_fact_ids=_pathology_fact_ids(view),
        prior_retrieval_trace=prior_retrieval_trace,
        model=model,
        config=config,
        retriever=retriever,
        max_steps=max_steps,
        on_progress=on_progress,
    )
