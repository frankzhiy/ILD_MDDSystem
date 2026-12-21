"""专科中立主持人（Chair）：团队仲裁组织、全局证据合并与基线决策深度裁决。"""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import nullcontext
import json
from pathlib import Path
import re
from typing import Any, get_args

from pydantic import BaseModel, Field
from pydantic_ai import Agent, ModelRetry, RunContext, UsageLimits
from pydantic_ai.models import Model

from agents.specialist_runtime import (
    GuidelineRetriever,
    SpecialistRagDeps,
    collect_opinion_fact_ids,
    collect_valid_chunks_by_id,
    infer_population_group,
    managed_specialist_model,
    resolve_effective_max_steps,
    validate_fact_ids,
    validate_guideline_citation_items,
)
from configs.llm_config import LLMConfig, LLMParams
from llm.client import ProgressCallback, run_agent_sync
from schemas.mdd_state import (
    ConflictRecord,
    GatingDecision,
    MergedEvidenceSummary,
    SharedMDDState,
    TargetedQuery,
    dose_amounts,
)
from tools.ct_quant.schema import format_quant_for_prompt
from tools.ragflow.retrieve import (
    ClinicalStage,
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


def _register_chair_rag_tool(
    agent: Agent[SpecialistRagDeps, Any],
    *,
    allow_treatment: bool = False,
) -> None:
    if allow_treatment:

        @agent.tool
        def search_guidelines(
            ctx: RunContext[SpecialistRagDeps],
            query: str,
            disease_domains: list[DiseaseDomain],
            special_scenarios: list[SpecialScenario] | None = None,
            clinical_stages: list[ClinicalStage] | None = None,
        ) -> str:
            """检索全领域 ILD 诊断、治疗与干预、监测与随访及药学监护指南片段。

            Args:
                query: 检索问句，建议同时包含中英文核心医学术语。
                disease_domains: 必传非空列表；查通用标准或跨病种分类/药学监护传 ["通用ILD"]，查特定病种选对应领域。
                special_scenarios: 可选特殊情境过滤，非必要不叠加。
                clinical_stages: 可选阶段过滤；进入 Stage 3 用药指导时可按需传 ["治疗与干预"]、["监测与随访"] 或 ["支持照护与转诊"]。
            """
            if not disease_domains:
                raise ModelRetry(
                    "disease_domains 不能为空，请至少指定 1 个领域；"
                    "检索通用规范、多学科定义或药学监护请传 ['通用ILD']。"
                )
            filt = RetrievalFilter(
                disease_domains=list(disease_domains),
                special_scenarios=list(special_scenarios) if special_scenarios is not None else None,
                clinical_stages=list(clinical_stages) if clinical_stages is not None else None,
                allow_treatment_stages=True,
                population_group=ctx.deps.population_group,
                allowed_domains=list(_ALL_DISEASE_DOMAINS),
            )
            result = ctx.deps.retriever.retrieve(query, filt)
            ctx.deps.retrieval_trace.append(result)
            return result.format_for_agent()

    else:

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
                allow_treatment_stages=False,
                population_group=ctx.deps.population_group,
                allowed_domains=list(_ALL_DISEASE_DOMAINS),
            )
            result = ctx.deps.retriever.retrieve(query, filt)
            ctx.deps.retrieval_trace.append(result)
            return result.format_for_agent()


def _validate_active_specialties(
    specialties: Sequence[str],
    active_set: set[str],
    *,
    field_label: str,
) -> None:
    inactive = sorted(set(specialties) - active_set)
    if inactive:
        raise ModelRetry(
            f"{field_label}包含本次未参会专科 {inactive}（当前参会专科：{sorted(active_set)}），"
            "请仅引用实际参会专科。"
        )


def _collect_board_fact_ids(state: SharedMDDState) -> set[str]:
    """汇总共享状态板上各参会专科已引用的全部合法事实、CT 观察及三维定量编号。"""
    fact_ids: set[str] = set()
    if state.ct_quant is not None:
        fact_ids.add(state.ct_quant.obs_id)
    for opinion in state.latest_opinions.values():
        fact_ids.update(collect_opinion_fact_ids(opinion))
    for rnd in state.arbitration_rounds:
        for resp in rnd.responses:
            fact_ids.update(resp.supporting_fact_ids)
    return fact_ids.difference(state.pending_fact_ids)


_EXCERPT_PUNCT_TABLE = str.maketrans(
    {
        "（": "(",
        "）": ")",
        "，": ",",
        "。": ".",
        "：": ":",
        "；": ";",
        "～": "~",
        "－": "-",
        "–": "-",
        "—": "-",
        "“": '"',
        "”": '"',
        "‘": "'",
        "’": "'",
    }
)


def _normalize_excerpt_text(text: str) -> str:
    return "".join(text.split()).translate(_EXCERPT_PUNCT_TABLE).casefold()


def _excerpt_matches_chunk(excerpt: str, chunk_content: str) -> bool:
    segments = [
        _normalize_excerpt_text(part)
        for part in re.split(r"(?:\.{3,}|…+)", excerpt)
    ]
    segments = [seg for seg in segments if seg]
    if not segments:
        return False
    norm_chunk = _normalize_excerpt_text(chunk_content)
    cursor = 0
    for seg in segments:
        pos = norm_chunk.find(seg, cursor)
        if pos == -1:
            return False
        cursor = pos + len(seg)
    return True


def _align_and_validate_conflicts(
    previous: Sequence[ConflictRecord],
    current: Sequence[ConflictRecord],
    active_set: set[str],
) -> list[ConflictRecord]:
    prev_by_id = {c.conflict_id: c for c in previous}
    by_id: dict[str, ConflictRecord] = {}
    aligned: list[ConflictRecord] = []
    for conflict in current:
        if conflict.conflict_id in by_id:
            raise ModelRetry("同一分歧只保留一条，编号与主题不得重复")
        _validate_active_specialties(
            conflict.involved_specialties, active_set, field_label=f"分歧 {conflict.topic!r} "
        )
        old = prev_by_id.get(conflict.conflict_id)
        if old is not None:
            # 程序直接锁定既有分歧的 topic 与 is_core，避免因措辞微调打回整轮仲裁。
            conflict = conflict.model_copy(update={"topic": old.topic, "is_core": old.is_core})
        by_id[conflict.conflict_id] = conflict
        aligned.append(conflict)
    for old in previous:
        if old.conflict_id not in by_id:
            raise ModelRetry(
                f"禁止删减或更改既有分歧编号 {old.conflict_id}，请保留全部已有分歧并仅更新状态与依据"
            )
    if len({c.topic for c in aligned}) != len(aligned):
        raise ModelRetry("同一分歧只保留一条，编号与主题不得重复")
    return aligned


def _serialize_opinions(state: SharedMDDState) -> dict[str, Any]:
    return {
        specialty: opinion.model_dump()
        for specialty, opinion in state.latest_opinions.items()
    }


def _serialize_gating_payload(state: SharedMDDState) -> dict[str, Any]:
    """精简裁决阶段输入，去掉重复快照与空字段，保留全部有效证据与溯源编号。"""
    assert state.merged_evidence is not None
    compact_opinions: dict[str, Any] = {}
    for specialty, opinion in state.latest_opinions.items():
        dumped = opinion.model_dump(
            exclude={
                "case_id",
                "specialty",
                "open_questions_for_other_specialties",
                "uncertainties",
            },
            exclude_none=True,
        )
        compact_opinions[specialty] = {
            k: v for k, v in dumped.items() if v != [] and v != ""
        }

    recheck_responses: list[dict[str, Any]] = []
    for rnd in state.arbitration_rounds:
        query_map = {q.query_id: q for q in rnd.dispatched_queries}
        for resp in rnd.responses:
            entry: dict[str, Any] = {
                "round": rnd.round_index,
                "query_id": resp.query_id,
                "target_specialty": resp.target_specialty,
            }
            query = query_map.get(resp.query_id)
            if query is not None:
                entry["question"] = query.question
            entry["status"] = resp.status
            entry["answer"] = resp.answer
            if resp.supporting_fact_ids:
                entry["supporting_fact_ids"] = list(resp.supporting_fact_ids)
            if resp.cited_chunk_ids:
                entry["cited_chunk_ids"] = list(resp.cited_chunk_ids)
            recheck_responses.append(entry)

    payload: dict[str, Any] = {
        "case_id": state.case_id,
        "active_specialties": list(state.active_specialties),
        "has_hrct": state.has_hrct,
        "latest_opinions": compact_opinions,
        "merged_evidence": state.merged_evidence.model_dump(exclude_none=True),
    }
    if state.pending_fact_ids:
        payload["pending_fact_ids"] = list(state.pending_fact_ids)
    if recheck_responses:
        payload["recheck_responses"] = recheck_responses
    if not state.merged_evidence.updated_conflicts and state.conflicts:
        payload["conflicts"] = [c.model_dump(exclude_none=True) for c in state.conflicts]
    if state.ct_quant is not None:
        payload["ct_quant_summary"] = format_quant_for_prompt(state.ct_quant)
    return payload


def run_chair_arbitration(
    state: SharedMDDState,
    *,
    age: str | None = None,
    model: Model | None = None,
    config: LLMConfig | LLMParams | None = None,
    retriever: GuidelineRetriever | None = None,
    max_steps: int | None = None,
    on_progress: ProgressCallback | None = None,
) -> ChairArbitrationRunResult:
    """执行单轮团队仲裁：核销可当场回答的跨科问题，或派发去偏置定向核查。"""
    with managed_specialist_model("chair", model, config) as (
        resolved_model,
        params,
    ):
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
            cleaned_queries: list[TargetedQuery] = []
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
                _validate_active_specialties(
                    query.source_specialties,
                    active_set,
                    field_label=f"核查请求 {query.query_id} 的 source_specialties ",
                )
                if query.target_specialty == "radiology":
                    clinical_ids = {fid for fid in _collect_board_fact_ids(state)
                                    if not fid.startswith("CT") and fid != "Q1"}
                    validate_fact_ids(query.context_fact_ids, clinical_ids, context_label="已引用的临床及病理事实")
                    for text in (query.question, query.clinical_hypothesis or ""):
                        if re.search(
                            r"(?:呼吸|风湿(?:免疫)?|病理)科(?:医生|专家)?(?:已|高度)?"
                            r"(?:考虑|认为|倾向|怀疑|判定|确诊)|置信度|诊断概率|请(?:改判|改诊|同意)",
                            text,
                        ):
                            raise ModelRetry("请去除他科判断、置信度或要求改判的措辞，保留独立核查问题")
                    if query.clinical_hypothesis and not query.context_fact_ids:
                        raise ModelRetry("请为影像复核的鉴别假设提供相关临床事实编号")
                    # 影像复核背景后续由工作流按 context_fact_ids 确定性回填，直接清空模型草填内容。
                    query = query.model_copy(update={"objective_context": ""})
                elif query.clinical_hypothesis or query.context_fact_ids or query.quantitative_only:
                    raise ModelRetry("鉴别假设、背景事实编号和纯定量标志仅用于影像复核")
                cleaned_queries.append(query)
            if (plan.identified_conflicts or any(q.intent == "verify_conflict" for q in cleaned_queries)) and not plan.conflicts:
                raise ModelRetry("已识别分歧或派发冲突复核，必须在分歧清单中登记，不能仅写摘要")
            aligned_conflicts = _align_and_validate_conflicts(
                state.conflicts, plan.conflicts, active_set
            )
            return plan.model_copy(
                update={
                    "conflicts": aligned_conflicts,
                    "dispatched_queries": cleaned_queries,
                }
            )

        board_payload: dict[str, Any] = {
            "case_id": state.case_id,
            "next_round": next_round,
            "max_rounds": state.max_rounds,
            "can_dispatch_queries": can_dispatch,
            "active_specialties": list(state.active_specialties),
            "has_hrct": state.has_hrct,
            "pending_fact_ids": state.pending_fact_ids,
            "latest_opinions": _serialize_opinions(state),
            "prior_rounds": [r.model_dump() for r in state.arbitration_rounds],
            "current_conflicts": [c.model_dump() for c in state.conflicts],
        }
        if state.ct_quant is not None:
            board_payload["ct_quant_summary"] = format_quant_for_prompt(state.ct_quant)
        user_prompt = json.dumps(board_payload, ensure_ascii=False, indent=2)
        population_group = infer_population_group(age)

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
                label=f"chair:arbitration:R{next_round}",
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
    on_progress: ProgressCallback | None = None,
) -> EvidenceMergeRunResult:
    """在共享板层全局合并各科结构化证据，核销假缺失并锁定真缺失。"""
    with managed_specialist_model("chair", model, config) as (
        resolved_model,
        params,
    ):
        effective_max_steps = resolve_effective_max_steps("chair", params, max_steps)
        active_set = set(state.active_specialties)

        agent: Agent[None, MergedEvidenceSummary] = Agent(
            model=resolved_model,
            output_type=MergedEvidenceSummary,
            system_prompt=_load_chair_prompt("evidence_merge.md"),
            retries=params.max_retries,
        )

        @agent.output_validator
        def _validate_merged(merged: MergedEvidenceSummary) -> MergedEvidenceSummary:
            for fg in merged.resolved_false_gaps:
                _validate_active_specialties(
                    [fg.original_specialty, fg.resolved_by_specialty],
                    active_set,
                    field_label=f"假缺失核销 {fg.item!r} ",
                )
            for gap in (*merged.pending_gaps, *merged.true_gaps):
                _validate_active_specialties(
                    gap.source_specialties,
                    active_set,
                    field_label=f"证据缺口 {gap.item!r} 的 source_specialties ",
                )
            aligned_conflicts = _align_and_validate_conflicts(
                state.conflicts, merged.updated_conflicts, active_set
            )
            if any(not g.is_pending for g in merged.pending_gaps) or any(g.is_pending for g in merged.true_gaps):
                raise ModelRetry("在途项目和未送检的真实缺失必须分开，状态须与所在清单一致")
            return merged.model_copy(update={"updated_conflicts": aligned_conflicts})

        merge_payload: dict[str, Any] = {
            "case_id": state.case_id,
            "active_specialties": list(state.active_specialties),
            "has_hrct": state.has_hrct,
            "pending_fact_ids": state.pending_fact_ids,
            "latest_opinions": _serialize_opinions(state),
            "arbitration_rounds": [r.model_dump() for r in state.arbitration_rounds],
            "conflicts": [c.model_dump() for c in state.conflicts],
        }
        if state.ct_quant is not None:
            merge_payload["ct_quant_summary"] = format_quant_for_prompt(state.ct_quant)
        user_prompt = json.dumps(merge_payload, ensure_ascii=False, indent=2)
        run_result = run_agent_sync(
            agent,
            user_prompt,
            model_settings=params.model_settings(),
            usage_limits=UsageLimits(request_limit=effective_max_steps),
            on_progress=on_progress,
            label="chair:evidence_merge",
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
    on_progress: ProgressCallback | None = None,
) -> BaselineGatingRunResult:
    """强基线 A 决策深度裁决：由主持人综合合并后证据与指南收敛至 Stage 1–3。"""
    if state.merged_evidence is None:
        raise ValueError("执行决策深度裁决前必须先完成全局证据合并（merged_evidence 不能为空）")

    with managed_specialist_model("chair", model, config) as (
        resolved_model,
        params,
    ):
        effective_max_steps = resolve_effective_max_steps("chair", params, max_steps)
        active_set = set(state.active_specialties)
        board_fact_ids = _collect_board_fact_ids(state)

        agent: Agent[SpecialistRagDeps, GatingDecision] = Agent(
            model=resolved_model,
            deps_type=SpecialistRagDeps,
            output_type=GatingDecision,
            system_prompt=_load_chair_prompt("baseline_gating.md", "rag_tool.md"),
            retries=params.max_retries,
        )
        _register_chair_rag_tool(agent, allow_treatment=True)

        @agent.output_validator
        def _validate_decision(
            ctx: RunContext[SpecialistRagDeps],
            decision: GatingDecision,
        ) -> GatingDecision:
            all_citations = (
                list(decision.stage_cited_guidelines)
                + [c for item in decision.conclusions for c in item.cited_guidelines]
                + [c for workup in decision.recommended_workups for c in workup.cited_guidelines]
                + (
                    list(decision.treatment_guidance.cited_guidelines)
                    if decision.treatment_guidance is not None
                    else []
                )
            )
            validate_guideline_citation_items(
                all_citations,
                [*prior_retrieval_traces, *ctx.deps.retrieval_trace],
            )
            for item in decision.conclusions:
                _validate_active_specialties(
                    item.supporting_specialties,
                    active_set,
                    field_label=f"诊断结论 {item.diagnosis!r} 的 supporting_specialties ",
                )
                validate_fact_ids(
                    item.supporting_fact_ids,
                    board_fact_ids,
                    context_label="共享状态板",
                )
            if decision.final_stage == 3:
                if any(c.is_core and not c.resolved for c in
                       [*state.conflicts, *state.merged_evidence.updated_conflicts]):
                    raise ModelRetry("尚有核心诊断分歧未解决，请依据现有证据重新判断决策深度")
                chunks = collect_valid_chunks_by_id([*prior_retrieval_traces, *ctx.deps.retrieval_trace])
                for medication in decision.treatment_guidance.medications:
                    validate_fact_ids(medication.supporting_fact_ids, board_fact_ids, context_label="共享状态板")
                    if medication.scope == "individualized" and not any(
                        fid != "Q1" and not fid.startswith(("CT", "B")) for fid in medication.supporting_fact_ids
                    ):
                        raise ModelRetry("个体化用药还需要患者的临床安全依据，不能仅凭影像或病理")
                    chunk = chunks[medication.chunk_id]
                    if "治疗与干预" not in chunk.meta.clinical_stages:
                        raise ModelRetry("具体用药必须引用包含治疗与干预阶段的指南")
                    if (not _excerpt_matches_chunk(medication.dose_excerpt, chunk.content)
                            or not dose_amounts(medication.dose_excerpt).issubset(dose_amounts(chunk.content))):
                        raise ModelRetry("请逐字摘录实际召回片段中支持剂量的原文")
            return decision

        gating_payload = _serialize_gating_payload(state)
        user_prompt = json.dumps(gating_payload, ensure_ascii=False, separators=(",", ":"))
        population_group = infer_population_group(age)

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
                label="chair:evidence_gating",
            )

    return BaselineGatingRunResult(
        decision=run_result.output,
        retrieval_trace=list(deps.retrieval_trace),
    )
