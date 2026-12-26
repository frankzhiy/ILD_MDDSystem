"""专科 Agent 共用的受限工具循环运行时原语（模型解析、人群护栏、指南检索与引用校验）。"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager, nullcontext
from copy import deepcopy
from dataclasses import dataclass, field, replace
import json
from pathlib import Path
import re
from typing import Literal, Protocol

from pydantic import BaseModel, Field
from pydantic_ai import Agent, ModelRetry, RunContext, UsageLimits
from pydantic_ai.capabilities import PrepareOutputTools
from pydantic_ai.models import Model

from agents import load_shared_mental_model
from configs.llm_config import LLMConfig, LLMParams, load_llm_config, load_llm_params
from llm.client import ProgressCallback, close_model, create_model, current_exploration, run_agent_sync
from schemas.case_views import ClinicalSharedView, PathologyView, normalize_case_id
from schemas.clinical_text import check_clinical_text
from schemas.mdd_state import RecheckDraft, SpecialistRecheckResult, TargetedQuery
from schemas.specialist_opinion import GuidelineCitation, SpecialistOpinion, Specialty
from tools.ragflow.retrieve import (
    ClinicalStage,
    DiseaseDomain,
    PopulationGroup,
    RagFlowRetriever,
    RetrievalFilter,
    RetrievalResult,
    RetrievedChunk,
    SpecialScenario,
)

_YEARS_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:岁|years?|yrs?|y\b)", re.IGNORECASE)
_SUB_YEAR_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*(?:个?月|months?|mos?|周|weeks?|天|days?)",
    re.IGNORECASE,
)


_PATIENT_SEX = re.compile(
    r"(?:^|[。；\n])\s*(?:(?:本例|患者|该患)(?:为|系|是)?[，、： ]*)?"
    r"(?:(?:\d{1,3}\s*岁|老年|中老年|中年|青年|年轻)[，、 ]*)?"
    r"([男女])性(?=[，、。；：\s]|$)"
)


def validate_patient_description(sex: str | None, *texts: str) -> None:
    """只核对病历式明确性别陈述。一般人群描述及未知值不作推断。"""
    if sex not in {"男", "女", "男性", "女性"}:
        return
    if any(m[1] != sex[0] for text in texts for m in _PATIENT_SEX.finditer(text)):
        raise ModelRetry(
            f"本例登记性别为{sex[0]}。请核对病例陈述与支持理由，区分一般人群特征和本例事实。"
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
    population_group: PopulationGroup | None
    retrieval_trace: list[RetrievalResult] = field(default_factory=list)
    seen_chunk_ids: set[str] = field(default_factory=set)


def infer_population_group(age: str | None) -> PopulationGroup | None:
    """只有年龄能确定检索人群时才开放对应文献。"""
    text = (age or "").strip()
    if match := _YEARS_RE.fullmatch(text):
        years = float(match[1])
    elif match := _SUB_YEAR_RE.fullmatch(text):
        unit = text[match.end(1):].strip().lower()
        if unit.startswith(("个", "月", "mo")):
            years = float(match[1]) / 12
        else:
            days = float(match[1]) * (7 if unit.startswith(("周", "week")) else 1)
            # 只有周龄或日龄时，接近 18 岁的边界需要出生日期才能判定。
            if 18 * 365 <= days < 18 * 365 + 5:
                return None
            years = days / 365
    elif text.isdecimal():
        years = int(text)
    else:
        return None
    return "pediatric" if years < 18 else "adult"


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


@contextmanager
def managed_specialist_model(
    role: str,
    model: Model | None,
    config: LLMConfig | LLMParams | None,
) -> Iterator[tuple[Model, LLMParams]]:
    """解析并托管单次运行的模型生命周期；仅关闭由本次调用自建的客户端。"""
    resolved_model, params = resolve_specialist_model(role, model, config)
    try:
        yield resolved_model, params
    finally:
        if model is None:
            close_model(resolved_model)


def resolve_effective_max_steps(
    role: str,
    params: LLMParams,
    max_steps: int | None,
) -> int | None:
    """校验并确定单次专科运行的最大请求步数上限。"""
    limits = current_exploration.get()
    if limits is not None:
        return limits.max_model_requests
    effective = max_steps if max_steps is not None else params.max_steps
    if effective is None or effective < 1:
        raise ValueError(f"{role} 角色必须配置有效的正整数 max_steps")
    return effective


def format_retrieval_for_agent(
    result: RetrievalResult,
    seen_chunk_ids: set[str],
) -> str:
    """格式化检索结果给 Agent 阅读；同会话内已返回过的片段仅回传短引用提示以节省上下文。"""
    if not result.chunks:
        return result.format_for_agent()

    parts: list[str] = []
    if result.note:
        parts.append(f"[检索说明] {result.note}")
    for chunk in result.chunks:
        if chunk.chunk_id in seen_chunk_ids:
            parts.append(
                f"[chunk_id: {chunk.chunk_id}]（本轮前序检索已返回完整原文，可直接沿用引用）\n"
                f"文档: {chunk.document_name} | 相关性: {chunk.similarity:.3f}"
            )
        else:
            seen_chunk_ids.add(chunk.chunk_id)
            parts.append(chunk.format_for_agent())
    return "\n\n---\n\n".join(parts)


def execute_guideline_search(
    deps: SpecialistRagDeps,
    *,
    query: str,
    disease_domains: Sequence[DiseaseDomain],
    allowed_domains: Sequence[DiseaseDomain],
    special_scenarios: Sequence[SpecialScenario] | None = None,
    clinical_stages: Sequence[ClinicalStage] | None = None,
    allow_treatment: bool = False,
    empty_domains_hint: str,
) -> str:
    """带硬护栏与留痕记录的指南检索执行。"""
    if not disease_domains:
        raise ModelRetry(empty_domains_hint)
    if deps.population_group is None:
        return "年龄未提供或无法确认适用人群，本次未执行指南检索。请保留证据限制。"
    filt = RetrievalFilter(
        allow_treatment_stages=allow_treatment,
        disease_domains=list(disease_domains),
        special_scenarios=list(special_scenarios) if special_scenarios is not None else None,
        clinical_stages=list(clinical_stages) if clinical_stages is not None else None,
        population_group=deps.population_group,
        allowed_domains=list(allowed_domains),
    )
    result = deps.retriever.retrieve(query, filt)
    deps.retrieval_trace.append(result)
    return format_retrieval_for_agent(result, deps.seen_chunk_ids)


def collect_valid_chunks_by_id(
    retrieval_traces: Sequence[RetrievalResult],
) -> dict[str, RetrievedChunk]:
    """汇总检索留痕中出现过的所有真实指南片段映射（chunk_id -> RetrievedChunk）。"""
    chunks_by_id: dict[str, RetrievedChunk] = {}
    for result in retrieval_traces:
        for chunk in result.chunks:
            if chunk.chunk_id and chunk.chunk_id not in chunks_by_id:
                chunks_by_id[chunk.chunk_id] = chunk
    return chunks_by_id


def collect_valid_chunk_ids(retrieval_traces: Sequence[RetrievalResult]) -> set[str]:
    """汇总检索留痕中出现过的所有真实指南片段编号。"""
    return set(collect_valid_chunks_by_id(retrieval_traces))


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


def validate_guideline_citation_items(
    citations: Sequence[GuidelineCitation],
    retrieval_traces: Sequence[RetrievalResult],
) -> list[GuidelineCitation]:
    """校验结构化指南引用的 chunk_id 真实存在，并按召回原文权威对齐 document_name。"""
    chunks_by_id = collect_valid_chunks_by_id(retrieval_traces)
    unknown_ids = sorted({c.chunk_id for c in citations} - set(chunks_by_id))
    if unknown_ids:
        raise ModelRetry(
            f"存在未实际检索返回过的 chunk_id: {unknown_ids}。"
            "仅允许引用真实返回过的指南片段；若未检索到，请清空对应引用。"
        )
    return [
        c.model_copy(update={"document_name": chunks_by_id[c.chunk_id].document_name})
        for c in citations
    ]


def reference_choices(*fields: str, choices) -> PrepareOutputTools:
    """在生成前把本次可选的引用写进输出工具。复核工具可在调用中增加观察。"""
    async def prepare(ctx, tools):
        available = choices(ctx.deps) if callable(choices) else choices
        ids = list(available) if isinstance(available, dict) else sorted(available)
        prepared = []
        for tool in tools:
            schema = deepcopy(tool.parameters_json_schema)
            for node in [schema, *schema.get("$defs", {}).values()]:
                properties = node.get("properties", {})
                for key in fields:
                    if key not in properties:
                        continue
                    prop = properties[key]
                    if ids:
                        # 映射类型按值约束引用，避免把整个 object 错绑到字符串枚举。
                        target = prop.get("additionalProperties", prop)
                        if isinstance(target, dict):
                            leaf = target.get("items", target)
                            if leaf.get("type") == "string" or "enum" in leaf:
                                leaf["enum"] = ids
                    elif "items" in prop:
                        prop["description"] = "本次无可引用记录，留空列表。"
            prepared.append(replace(tool, parameters_json_schema=schema))
        return prepared

    return PrepareOutputTools(prepare, id="refs_" + "_".join(fields))


def clinical_output(role: Specialty) -> PrepareOutputTools:
    """临床与病理初评不能提名影像模式。生成前只给本专科可填写的字段。"""
    async def prepare(ctx, tools):
        results = []
        for tool in tools:
            schema = deepcopy(tool.parameters_json_schema)
            props = schema["properties"]
            for name in ("pattern_candidates", "pattern_comparisons"):
                props.pop(name, None)
            schema.get("$defs", {}).pop("PatternCandidate", None)
            props["specialty"]["enum"] = [role]
            results.append(replace(tool, parameters_json_schema=schema))
        return results

    return PrepareOutputTools(prepare, id="clinical_output")


def fact_choices(choices) -> PrepareOutputTools:
    return reference_choices("supporting_fact_ids", "opposing_fact_ids", "left_ids", "right_ids",
                             "common_ids", "unexplained_ids", "pattern_fact_ids", "fact_ids", "fact_id",
                             "applicability_fact_ids", choices=choices)


def opinion_chunk_ids(opinion: SpecialistOpinion) -> set[str]:
    """本科署名中实际采信、复核时可以沿用的片段。"""
    return {c.chunk_id for c in opinion.cited_guidelines} | {
        cid for finding in opinion.objective_findings for cid in finding.cited_chunk_ids
    }


def recheck_history(opinion: SpecialistOpinion, traces: Sequence[RetrievalResult]) -> list[RetrievalResult]:
    """按片段筛选历史检索。同一次召回的其他片段不能随已采信内容一并转交。"""
    allowed = opinion_chunk_ids(opinion)
    result = []
    for trace in traces:
        chunks = [c for c in trace.chunks if c.chunk_id in allowed]
        if chunks:
            result.append(trace.model_copy(update={"chunks": chunks}))
    return result


def guideline_choices(prior: SpecialistOpinion | None = None) -> PrepareOutputTools:
    """本次检索可见的指南编号，复核时沿用原意见已经引用的片段。"""
    visible = opinion_chunk_ids(prior) if prior else set()
    return reference_choices(
        "chunk_id", "cited_chunk_ids", choices=lambda deps: visible | deps.seen_chunk_ids
    )


def collect_opinion_fact_ids(opinion: SpecialistOpinion) -> list[str]:
    """提取专科意见中客观发现与候选鉴别诊断引用的全部事实编号。"""
    return [
        fid
        for item in opinion.objective_findings
        for fid in item.supporting_fact_ids
    ] + [
        fid
        for candidate in [*opinion.differential_diagnoses, *opinion.pattern_candidates]
        for fid in (*candidate.supporting_fact_ids, *candidate.opposing_fact_ids)
    ] + [fid for pair in [*opinion.comparisons, *opinion.pattern_comparisons] for fid in pair.fact_ids]


def validate_fact_ids(
    referenced_ids: Sequence[str],
    valid_fact_ids: Sequence[str] | set[str],
    *,
    context_label: str = "当前专科视图",
) -> None:
    """校验所有 supporting_fact_ids 仅来自真实存在的事实或观察编号。"""
    valid_set = set(valid_fact_ids)
    unknown_ids = sorted(set(referenced_ids) - valid_set)
    if unknown_ids:
        if not valid_set:
            raise ModelRetry(
                f"{context_label}中不存在任何可引用的客观事实编号，禁止引用: {unknown_ids}。"
                "请清空 supporting_fact_ids。"
            )
        raise ModelRetry(
            f"{context_label}中存在未提供的客观事实编号: {unknown_ids}。"
            f"仅允许引用真实存在的事实编号: {sorted(valid_set)}。"
        )


def validate_guideline_citations(
    output: SpecialistOpinion,
    retrieval_trace: Sequence[RetrievalResult],
) -> SpecialistOpinion:
    """校验输出引用的所有 chunk_id 真实可溯源并权威对齐文件名，否则触发重试。"""
    aligned_citations = validate_guideline_citation_items(
        output.cited_guidelines,
        retrieval_trace,
    )
    finding_ids = [cid for item in output.objective_findings for cid in item.cited_chunk_ids]
    validate_chunk_ids(finding_ids, retrieval_trace)
    return output.model_copy(update={"cited_guidelines": aligned_citations})


def format_prior_opinion(opinion: SpecialistOpinion) -> str:
    """复核时按本次所见序号撤回，避免相同措辞误删其它部位的发现。"""
    data = opinion.model_dump(exclude_defaults=True)
    for n, finding in enumerate(data.get("objective_findings", []), 1):
        finding["序号"] = n
    for key, candidate in zip(opinion.pattern_map, data.get("pattern_candidates", []), strict=True):
        candidate["编号"] = key
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"))


_PENDING_ASSERTION = re.compile(
    r"(?<!未)(?<!是否)(?<!尚未)(?<!若)(?<!如)已(?:经)?(?:安排|送检|送出|申请|预约)"
    r"|正在等待.{0,16}(?:结果|回报)|(?<!是否)(?<!若)(?<!无)待回报$"
)


def validate_pending_status(
    opinion: SpecialistOpinion, pending: dict[str, str], responses=(),
) -> None:
    """在途状态只取自 T0，不能把检查建议或待回报编号当作实际结果。"""
    try:
        check_clinical_text(opinion.clinical_summary)
    except ValueError as exc:
        raise ModelRetry(
            f"{exc}。请修正 clinical_summary。用药史有临床意义时照实保留，具体历史剂量留在原始病史和客观发现中。"
        ) from exc
    if set(collect_opinion_fact_ids(opinion)).intersection(pending):
        raise ModelRetry("待回报资料只能记录为在途，不能作为已回报所见或诊断依据。")

    def check_claims(text: str, sources: Sequence[str]) -> None:
        # 送检状态逐条核对，不能让一项在途检查为其他检查背书。
        for clause in re.split(r"[，,。；;\n]", text):
            clause = clause.strip()
            if _PENDING_ASSERTION.search(clause) and not any(clause in source for source in sources):
                raise ModelRetry("已安排或送检须沿用对应在途记录原文。其他检查只能列为建议。")

    for text in (opinion.clinical_summary, *(f.statement for f in opinion.objective_findings),
                 *(d.rationale for d in opinion.differential_diagnoses)):
        check_claims(text, list(pending.values()))
    for gap in opinion.evidence_gaps:
        if gap.is_pending:
            if gap.pending_fact_id not in pending:
                raise ModelRetry("在途项目必须引用视图中真实待回报的编号。缺乏记录时只提出建议。")
            gap.item = pending[gap.pending_fact_id]
        elif gap.pending_fact_id or any(_PENDING_ASSERTION.search(s) for s in (gap.item, gap.reason_needed)):
            raise ModelRetry("没有在途来源，不能写作已安排或已送检。")
    for response in responses:
        refs = set(response.supporting_fact_ids).intersection(pending)
        if refs and response.status in ("confirmed", "excluded"):
            raise ModelRetry("待回报资料不能确认或排除结果。")
        check_claims(response.answer, [pending[fid] for fid in refs])


def validate_recheck_output(
    draft: RecheckDraft,
    *,
    prior_opinion: SpecialistOpinion,
    expected_queries: Sequence[TargetedQuery],
    retrieval_traces: Sequence[RetrievalResult],
    seen_chunk_ids: set[str] | None = None,
) -> SpecialistRecheckResult:
    """校验复核答复覆盖全部核查问题，且所有指南引用均真实可溯源。"""
    if any(i > len(prior_opinion.objective_findings) for i in draft.updated_opinion.withdrawn_findings):
        raise ModelRetry("请按本次提供的发现序号撤回旧所见。")
    try:
        result = SpecialistRecheckResult(
            responses=draft.responses, updated_opinion=draft.updated_opinion.apply(prior_opinion)
        )
    except ValueError as exc:
        raise ModelRetry(str(exc)) from exc
    # 工具模式中的 enum 仅帮助模型填写。此处按实际输入重新检验回执和更新后的署名。
    visible = opinion_chunk_ids(prior_opinion).union(seen_chunk_ids or ())
    cited = opinion_chunk_ids(result.updated_opinion)
    cited.update(cid for reply in result.responses for cid in reply.cited_chunk_ids)
    if cited - visible:
        raise ModelRetry("指南引用须来自本科上次署名中采信的片段或本次复核实际检索到的片段。")
    expected_ids = [q.query_id for q in expected_queries]
    responded_ids = [r.query_id for r in result.responses]
    if len(set(responded_ids)) != len(responded_ids):
        raise ModelRetry("同一核查问题只能答复一次")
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

    for reply in result.responses:
        if not reply.answer.strip():
            raise ModelRetry("每项复核须说明实际答复或未能核实的原因。")
        if reply.status in ("confirmed", "excluded") and not reply.supporting_fact_ids:
            raise ModelRetry("确认与排除须引用本次实际资料。没有可用依据时请说明未记录或检查受限。")
    aligned_citations = validate_guideline_citation_items(
        result.updated_opinion.cited_guidelines,
        retrieval_traces,
    )
    referenced_chunk_ids = [
        cid for resp in result.responses for cid in resp.cited_chunk_ids
    ] + [
        cid
        for item in result.updated_opinion.objective_findings
        for cid in item.cited_chunk_ids
    ]
    validate_chunk_ids(referenced_chunk_ids, retrieval_traces)
    aligned_opinion = result.updated_opinion.model_copy(
        update={"cited_guidelines": aligned_citations}
    )
    return result.model_copy(update={"updated_opinion": aligned_opinion})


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
            "intent": query.intent,
            "question": query.question,
            "objective_context": query.objective_context,
            **({"quantitative_only": True} if query.quantitative_only else {}),
            **({"required_ct_view": query.required_ct_view} if query.required_ct_view else {}),
        }
        for query in queries
    ]
    return json.dumps(payload, ensure_ascii=False, indent=2)


def clinical_prompt(directory: Path, mode: Literal["initial", "recheck"]) -> str:
    """初评和复核共用本科的推理与检索说明，任务指令按阶段切换。"""
    task = "initial_review.md" if mode == "initial" else "recheck_review.md"
    files = ("clinical_reasoning.md", "rag_tool.md", task)
    sections = [(directory / name).read_text(encoding="utf-8").strip() for name in files]
    return "\n\n".join([load_shared_mental_model(), *sections])


def _clinical_sources(role: Specialty, view: ClinicalSharedView | PathologyView) -> tuple[list[str], dict[str, str]]:
    """初评与复核始终从同一专科视图取得事实范围和在途原文。"""
    if role == "pathology" and isinstance(view, PathologyView):
        facts = view.pathology_facts
        if not any(f.polarity != "pending" for f in facts):
            raise ValueError("PathologyView 不含已回报（非 pending）的肺/纵隔组织病理记录，病理科不应被激活")
    elif role in ("pulmonology", "rheumatology") and isinstance(view, ClinicalSharedView):
        facts = view.clinical_facts
    else:
        raise ValueError("临床与病理视图不可互换")
    return [f.fact_id for f in facts], {f.fact_id: f.content for f in facts if f.polarity == "pending"}


def run_clinical_review_session(
    *,
    role: Specialty,
    case_id: str,
    view: ClinicalSharedView | PathologyView,
    context_label: str,
    system_prompt: str,
    register_tools: Callable[[Agent[SpecialistRagDeps, SpecialistOpinion]], None],
    model: Model | None = None,
    config: LLMConfig | LLMParams | None = None,
    retriever: GuidelineRetriever | None = None,
    max_steps: int | None = None,
    on_progress: ProgressCallback | None = None,
) -> SpecialistRunResult:
    """独立初评只使用本科视图、提示词和检索工具。"""
    valid_fact_ids, pending = _clinical_sources(role, view)
    case_id = normalize_case_id(case_id)
    with managed_specialist_model(role, model, config) as (resolved_model, params):
        effective_max_steps = resolve_effective_max_steps(role, params, max_steps)
        agent = Agent(
            model=resolved_model,
            deps_type=SpecialistRagDeps,
            output_type=SpecialistOpinion,
            capabilities=[clinical_output(role), fact_choices(valid_fact_ids), guideline_choices()],
            system_prompt=system_prompt,
            retries=params.max_retries,
        )
        register_tools(agent)

        @agent.output_validator
        def _validate_outputs(
            ctx: RunContext[SpecialistRagDeps],
            output: SpecialistOpinion,
        ) -> SpecialistOpinion:
            if output.pattern_candidates:
                raise ModelRetry("请仅登记本科鉴别与事实，不另行提名影像模式")
            validated = validate_guideline_citations(output, ctx.deps.retrieval_trace)
            validate_pending_status(validated, pending)
            validate_fact_ids(collect_opinion_fact_ids(validated), valid_fact_ids, context_label=context_label)
            return validated

        user_prompt = f"case_id: {case_id}\n\n{view.model_dump_json(indent=2)}"
        cm = nullcontext(retriever) if retriever is not None else RagFlowRetriever()
        with cm as active_retriever:
            deps = SpecialistRagDeps(
                retriever=active_retriever,
                population_group=infer_population_group(view.base_anchors.age),
            )
            run_result = run_agent_sync(
                agent,
                user_prompt,
                deps=deps,
                model_settings=params.model_settings(),
                usage_limits=UsageLimits(request_limit=effective_max_steps),
                on_progress=on_progress,
                label=role,
            )

    opinion = run_result.output.model_copy(update={"case_id": case_id, "specialty": role})
    return SpecialistRunResult(opinion=opinion, retrieval_trace=deps.retrieval_trace)


def run_clinical_recheck_session(
    *,
    role: Specialty,
    case_id: str,
    view: ClinicalSharedView | PathologyView,
    prior_opinion: SpecialistOpinion,
    queries: Sequence[TargetedQuery],
    system_prompt: str,
    register_tools: Callable[[Agent[SpecialistRagDeps, SpecialistRecheckResult]], None],
    prior_retrieval_trace: Sequence[RetrievalResult] = (),
    model: Model | None = None,
    config: LLMConfig | LLMParams | None = None,
    retriever: GuidelineRetriever | None = None,
    max_steps: int | None = None,
    on_progress: ProgressCallback | None = None,
) -> SpecialistRecheckRunResult:
    """执行临床专科受控解封复核的共用运行时。"""
    valid_fact_ids, pending = _clinical_sources(role, view)
    if not queries:
        raise ValueError("queries 不能为空")

    case_id = normalize_case_id(case_id)
    with managed_specialist_model(role, model, config) as (resolved_model, params):
        effective_max_steps = resolve_effective_max_steps(role, params, max_steps)

        agent: Agent[SpecialistRagDeps, SpecialistRecheckResult] = Agent(
            model=resolved_model,
            deps_type=SpecialistRagDeps,
            output_type=RecheckDraft,
            capabilities=[guideline_choices(prior_opinion), fact_choices(valid_fact_ids)],
            system_prompt=system_prompt,
            retries=params.max_retries,
        )
        register_tools(agent)

        @agent.output_validator
        def _validate_outputs(
            ctx: RunContext[SpecialistRagDeps],
            output: RecheckDraft,
        ) -> SpecialistRecheckResult:
            validated = validate_recheck_output(
                output,
                prior_opinion=prior_opinion,
                expected_queries=queries,
                retrieval_traces=[*prior_retrieval_trace, *ctx.deps.retrieval_trace],
                seen_chunk_ids=ctx.deps.seen_chunk_ids,
            )
            validate_pending_status(validated.updated_opinion, pending, validated.responses)
            all_fact_ids = [
                fid for resp in validated.responses for fid in resp.supporting_fact_ids
            ] + collect_opinion_fact_ids(validated.updated_opinion)
            validate_fact_ids(all_fact_ids, valid_fact_ids)
            return validated

        user_prompt = (
            f"case_id: {case_id}\n\n"
            f"clinical_record:\n{view.model_dump_json(indent=2)}\n\n"
            f"prior_opinion:\n{format_prior_opinion(prior_opinion)}\n\n"
            f"targeted_queries:\n{format_targeted_queries(queries)}"
        )
        cm = nullcontext(retriever) if retriever is not None else RagFlowRetriever()
        with cm as active_retriever:
            deps = SpecialistRagDeps(
                retriever=active_retriever,
                population_group=infer_population_group(view.base_anchors.age),
            )
            run_result = run_agent_sync(
                agent,
                user_prompt,
                deps=deps,
                model_settings=params.model_settings(),
                usage_limits=UsageLimits(request_limit=effective_max_steps),
                on_progress=on_progress,
                label=f"{role}:recheck",
                validated_type=SpecialistRecheckResult,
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
