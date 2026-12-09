"""专科中立主持人（Chair）：团队仲裁组织、全局证据合并与基线决策深度裁决。"""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import nullcontext
import json
from pathlib import Path
from typing import Any, get_args

from pydantic import BaseModel, Field
from pydantic_ai import Agent, ModelRetry, RunContext, UsageLimits
from pydantic_ai.models import Model

from agents.specialist_runtime import (
    GuidelineRetriever,
    SpecialistRagDeps,
    infer_population_group,
    resolve_effective_max_steps,
    resolve_specialist_model,
    validate_chunk_ids,
)
from configs.llm_config import LLMConfig, LLMParams
from schemas.mdd_state import (
    ConflictRecord,
    GatingDecision,
    MergedEvidenceSummary,
    SharedMDDState,
    TargetedQuery,
)
from tools.ragflow.retrieve import (
    DiagnosticClinicalStage,
    DiseaseDomain,
    RagFlowRetriever,
    RetrievalFilter,
    RetrievalResult,
    SpecialScenario,
)

_PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"
_ALL_DISEASE_DOMAINS: tuple[DiseaseDomain, ...] = get_args(DiseaseDomain)


class ChairArbitrationPlan(BaseModel):
    """主持人在单轮会诊讨论后输出的仲裁与核查派发计划。"""

    consensus_points: list[str] = Field(
        default_factory=list,
        description="目前已达成一致的多学科共识要点。",
    )
    identified_conflicts: list[str] = Field(
        default_factory=list,
        description="新发现或尚未解决的跨专科分歧摘要。",
    )
    auto_resolved_queries: list[str] = Field(
        default_factory=list,
        description="已在共享板上由他科既有意见直接回答的跨科问题及答复摘要。",
    )
    dispatched_queries: list[TargetedQuery] = Field(
        default_factory=list,
        description="本轮需要派发给目标专科核实的定向核查请求；无需进一步核查时留空。",
    )
    conflicts: list[ConflictRecord] = Field(
        default_factory=list,
        description="当前全局分歧清单的最新状态（含已消解与仍未消解的分歧）。",
    )
    chair_notes: str = Field(
        default="",
        description="主持人对本轮讨论进展与后续收敛方向的简要汇总说明。",
    )


class ChairArbitrationRunResult(BaseModel):
    """主持人单轮仲裁产出及检索留痕。"""

    plan: ChairArbitrationPlan
    retrieval_trace: list[RetrievalResult] = Field(default_factory=list)


class EvidenceMergeRunResult(BaseModel):
    """全局证据合并产出。"""

    merged: MergedEvidenceSummary


class BaselineGatingRunResult(BaseModel):
    """基线决策深度裁决产出及检索留痕。"""

    decision: GatingDecision
    retrieval_trace: list[RetrievalResult] = Field(default_factory=list)


def _load_chair_prompt(*filenames: str) -> str:
    sections = [
        (_PROMPTS_DIR / name).read_text(encoding="utf-8").strip()
        for name in filenames
    ]
    return "\n\n".join(sections)


def _register_chair_rag_tool(agent: Agent[SpecialistRagDeps, Any]) -> None:
    @agent.tool
    def search_guidelines(
        ctx: RunContext[SpecialistRagDeps],
        query: str,
        disease_domains: list[DiseaseDomain],
        special_scenarios: list[SpecialScenario] | None = None,
        clinical_stages: list[DiagnosticClinicalStage] | None = None,
    ) -> str:
        """检索全领域 ILD 多学科诊断标准、鉴别要点与检查规范指南片段。

        Args:
            query: 检索问句，建议同时包含中英文核心医学术语。
            disease_domains: 必传非空列表；查通用标准或跨病种分类传 ["通用ILD"]，查特定病种标准选对应领域。
            special_scenarios: 可选特殊情境过滤，非必要不叠加。
            clinical_stages: 可选诊断阶段过滤，非必要不叠加。
        """
        if not disease_domains:
            raise ModelRetry(
                "disease_domains 不能为空，请至少指定 1 个领域；"
                "检索通用规范与多学科定义请传 ['通用ILD']。"
            )
        filt = RetrievalFilter(
            disease_domains=list(disease_domains),
            special_scenarios=list(special_scenarios) if special_scenarios is not None else None,
            clinical_stages=list(clinical_stages) if clinical_stages is not None else None,
            population_group=ctx.deps.population_group,
            allowed_domains=list(_ALL_DISEASE_DOMAINS),
        )
        result = ctx.deps.retriever.retrieve(query, filt)
        ctx.deps.retrieval_trace.append(result)
        return result.format_for_agent()


def _serialize_opinions(state: SharedMDDState) -> dict[str, Any]:
    return {
        specialty: opinion.model_dump()
        for specialty, opinion in state.latest_opinions.items()
    }


def run_chair_arbitration(
    state: SharedMDDState,
    *,
    age: str | None = None,
    model: Model | None = None,
    config: LLMConfig | LLMParams | None = None,
    retriever: GuidelineRetriever | None = None,
    max_steps: int | None = None,
) -> ChairArbitrationRunResult:
    """执行单轮团队仲裁：核销可当场回答的跨科问题，或派发去偏置定向核查。"""
    resolved_model, params = resolve_specialist_model("chair", model, config)
    effective_max_steps = resolve_effective_max_steps("chair", params, max_steps)
    next_round = state.current_round + 1
    can_dispatch = next_round <= state.max_rounds
    active_set = set(state.active_specialties)

    agent: Agent[SpecialistRagDeps, ChairArbitrationPlan] = Agent(
        model=resolved_model,
        deps_type=SpecialistRagDeps,
        output_type=ChairArbitrationPlan,
        system_prompt=_load_chair_prompt("arbitration.md", "rag_tool.md"),
        retries=params.max_retries,
    )
    _register_chair_rag_tool(agent)

    @agent.output_validator
    def _validate_plan(
        ctx: RunContext[SpecialistRagDeps],
        plan: ChairArbitrationPlan,
    ) -> ChairArbitrationPlan:
        del ctx
        if not can_dispatch and plan.dispatched_queries:
            raise ModelRetry(
                "当前已无剩余可派发复核轮次，请清空 dispatched_queries 并将未消解分歧保留在 conflicts 中。"
            )
        seen_ids: set[str] = set()
        for query in plan.dispatched_queries:
            if query.query_id in seen_ids:
                raise ModelRetry(
                    f"存在重复的 query_id: {query.query_id!r}，请保证每条核查请求编号唯一。"
                )
            seen_ids.add(query.query_id)
            if query.target_specialty not in active_set:
                raise ModelRetry(
                    f"目标专科 {query.target_specialty!r} 本次未参会（当前参会专科：{sorted(active_set)}），禁止向其派发核查。"
                )
            if query.target_specialty == "radiology" and not state.has_hrct:
                raise ModelRetry(
                    "当前病例缺失本次胸部 HRCT 影像，禁止向影像科派发影像复核请求。"
                )
        return plan

    board_payload = {
        "case_id": state.case_id,
        "next_round": next_round,
        "max_rounds": state.max_rounds,
        "can_dispatch_queries": can_dispatch,
        "active_specialties": list(state.active_specialties),
        "has_hrct": state.has_hrct,
        "latest_opinions": _serialize_opinions(state),
        "prior_rounds": [r.model_dump() for r in state.arbitration_rounds],
        "current_conflicts": [c.model_dump() for c in state.conflicts],
    }
    user_prompt = json.dumps(board_payload, ensure_ascii=False, indent=2)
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

    return ChairArbitrationRunResult(
        plan=run_result.output,
        retrieval_trace=list(deps.retrieval_trace),
    )


def run_evidence_merge(
    state: SharedMDDState,
    *,
    model: Model | None = None,
    config: LLMConfig | LLMParams | None = None,
    max_steps: int | None = None,
) -> EvidenceMergeRunResult:
    """在共享板层全局合并各科结构化证据，核销假缺失并锁定真缺失。"""
    resolved_model, params = resolve_specialist_model("chair", model, config)
    effective_max_steps = resolve_effective_max_steps("chair", params, max_steps)

    agent: Agent[None, MergedEvidenceSummary] = Agent(
        model=resolved_model,
        output_type=MergedEvidenceSummary,
        system_prompt=_load_chair_prompt("evidence_merge.md"),
        retries=params.max_retries,
    )

    merge_payload = {
        "case_id": state.case_id,
        "active_specialties": list(state.active_specialties),
        "has_hrct": state.has_hrct,
        "latest_opinions": _serialize_opinions(state),
        "arbitration_rounds": [r.model_dump() for r in state.arbitration_rounds],
        "conflicts": [c.model_dump() for c in state.conflicts],
    }
    user_prompt = json.dumps(merge_payload, ensure_ascii=False, indent=2)
    run_result = agent.run_sync(
        user_prompt,
        model_settings=params.model_settings(),
        usage_limits=UsageLimits(request_limit=effective_max_steps),
    )
    return EvidenceMergeRunResult(merged=run_result.output)


def run_baseline_gating(
    state: SharedMDDState,
    *,
    age: str | None = None,
    prior_retrieval_traces: Sequence[RetrievalResult] = (),
    model: Model | None = None,
    config: LLMConfig | LLMParams | None = None,
    retriever: GuidelineRetriever | None = None,
    max_steps: int | None = None,
) -> BaselineGatingRunResult:
    """强基线 A 决策深度裁决：由主持人综合合并后证据与指南收敛至 Stage 1–3。"""
    if state.merged_evidence is None:
        raise ValueError("执行决策深度裁决前必须先完成全局证据合并（merged_evidence 不能为空）")

    resolved_model, params = resolve_specialist_model("chair", model, config)
    effective_max_steps = resolve_effective_max_steps("chair", params, max_steps)

    agent: Agent[SpecialistRagDeps, GatingDecision] = Agent(
        model=resolved_model,
        deps_type=SpecialistRagDeps,
        output_type=GatingDecision,
        system_prompt=_load_chair_prompt("baseline_gating.md", "rag_tool.md"),
        retries=params.max_retries,
    )
    _register_chair_rag_tool(agent)

    @agent.output_validator
    def _validate_citations(
        ctx: RunContext[SpecialistRagDeps],
        decision: GatingDecision,
    ) -> GatingDecision:
        referenced_ids = (
            [c.chunk_id for c in decision.stage_cited_guidelines]
            + [
                c.chunk_id
                for item in decision.conclusions
                for c in item.cited_guidelines
            ]
            + [
                c.chunk_id
                for workup in decision.recommended_workups
                for c in workup.cited_guidelines
            ]
        )
        validate_chunk_ids(
            referenced_ids,
            [*prior_retrieval_traces, *ctx.deps.retrieval_trace],
        )
        return decision

    gating_payload = {
        "case_id": state.case_id,
        "active_specialties": list(state.active_specialties),
        "has_hrct": state.has_hrct,
        "latest_opinions": _serialize_opinions(state),
        "arbitration_rounds": [r.model_dump() for r in state.arbitration_rounds],
        "conflicts": [c.model_dump() for c in state.conflicts],
        "merged_evidence": state.merged_evidence.model_dump(),
    }
    user_prompt = json.dumps(gating_payload, ensure_ascii=False, indent=2)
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

    return BaselineGatingRunResult(
        decision=run_result.output,
        retrieval_trace=list(deps.retrieval_trace),
    )
