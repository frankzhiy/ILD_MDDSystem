"""B 在两次综合时按事实组织署名主张，核对主持人选择的来源。"""

from collections import defaultdict
import json
from pathlib import Path
import re
from typing import Literal

from pydantic import Field

from pydantic_ai import Agent, ModelRetry, UsageLimits

from agents.specialist_runtime import managed_specialist_model, reference_choices
from llm.client import run_agent_sync

from mdd_orchestrator.discussion import replies
from schemas.deliberation import (
    Attribution, EvidenceMap, EvidenceSelection, LocatedClaim, ScopeSelection, SignedClaims, StatedPosition, Statement,
)
from schemas.mdd_state import (
    ClinicalConclusion,
    ClinicalJudgment,
    ConclusionPriority,
    DiagnosticConclusion,
    EstablishedPhenotype,
    SharedMDDState,
)


def build_evidence_map(state: SharedMDDState) -> EvidenceMap:
    statements = {}
    by_fact = defaultdict(list)
    by_answer = defaultdict(list)

    def add(key: str, item: Statement) -> None:
        statements[key] = item
        for fid in dict.fromkeys(item.facts + item.opposing):
            if fid not in state.pending_facts:
                by_fact[fid].append(key)
        if item.origin:
            by_answer[item.origin].append(key)

    for role, op in sorted(state.latest_opinions.items()):
        for n, finding in enumerate(op.objective_findings, 1):
            add(
                f"{role}.f{n}",
                Statement(
                    role=role,
                    kind="finding",
                    text=finding.statement,
                    facts=finding.supporting_fact_ids,
                ),
            )
        for n, diagnosis in enumerate(op.differential_diagnoses, 1):
            add(
                f"{role}.d{n}",
                Statement(
                    role=role,
                    kind="candidate",
                    text=diagnosis.rationale or diagnosis.diagnosis,
                    candidate=diagnosis.diagnosis,
                    status=diagnosis.support_strength,
                    facts=diagnosis.supporting_fact_ids,
                    opposing=diagnosis.opposing_fact_ids,
                    qualifications=[
                        *diagnosis.against_or_limiting_points,
                        *diagnosis.cross_specialty_dependencies,
                    ],
                ),
            )
    for key, query, answer, origin in replies(state):
        add(
            key,
            Statement(
                role=answer.target_specialty,
                kind="answer",
                status=answer.status,
                text=f"{query.question} {answer.answer}",
                facts=answer.supporting_fact_ids,
                origin=origin or key,
            ),
        )
    if state.ct_quant and "radiology" in state.latest_opinions:
        add(
            "radiology.quant",
            Statement(
                role="radiology",
                kind="measurement",
                text="定量测量，具体数值见定量记录",
                facts=[state.ct_quant.obs_id],
            ),
        )
    return EvidenceMap(statements=statements, by_fact=by_fact, by_answer=by_answer)


def candidate_keys(graph: EvidenceMap) -> list[str]:
    """只接受末次专科的鉴别条目。答复、所见和定量均不能代替署名候选。"""
    return [key for key, item in graph.statements.items() if item.kind == "candidate" and item.candidate]


def verify_positions(state: SharedMDDState, graph: EvidenceMap, use: Attribution) -> None:
    """候选只证明被提出过。更强的署名须能逐字定位到本科表述，不接受问题中的引导语。"""
    if not use.positions:
        return
    answers = defaultdict(list)
    for _, _, reply, _ in replies(state):
        answers[reply.target_specialty].append(reply.answer)
    seen = set()
    for pos in use.positions:
        item = graph.statements.get(pos.candidate_id)
        key = (pos.candidate_id, pos.stance)
        if not item or item.kind != "candidate" or pos.candidate_id not in (use.same_claim or []) or key in seen:
            raise ModelRetry("positions 仅填写本项 same_claim 中明确表态的候选，每种表态一次。")
        seen.add(key)
        texts = [item.candidate, item.text, state.latest_opinions[item.role].clinical_summary, *answers[item.role]]
        if not any(text and pos.quote in text for text in texts):
            raise ModelRetry(
                f"{pos.candidate_id} 的表态须逐字出自本科末次候选名、理由、临床摘要或真实答复。"
                "无法核实的首选或升降请从归属与临床文字中撤去，仍可保留候选和独立推断。"
            )


def evidence_index(graph: EvidenceMap) -> dict:
    """意见及问答已另送全文。索引保留候选原名、强度、事实方向和共同来源。"""
    return graph.model_dump(
        exclude_defaults=True,
        exclude={"statements": {"__all__": {"text", "qualifications"}}},
    )


class SourcedDiagnosis(ClinicalJudgment, extra="forbid"):
    priority: ConclusionPriority
    evidence: EvidenceSelection


class SourcedPhenotype(ClinicalJudgment, extra="forbid"):
    support_strength: Literal["moderate", "strong"]
    priority: Literal["phenotype"] = "phenotype"
    evidence: EvidenceSelection = Field(description="仅选择直接支持已确认肺部病变的来源。")


def supporting_links(graph: EvidenceMap) -> dict[str, tuple[str, str]]:
    """把可引用的事实与原陈述绑定。模型无需重复抄录事实、条目和专科。"""
    result = {}
    for fid, keys in graph.by_fact.items():
        for key in keys:
            item = graph.statements[key]
            if fid in item.facts and item.status not in ("limited_by_exam", "not_recorded"):
                link = f"{fid}@{key}"
                if link in result:
                    raise ValueError("重复或歧义的来源编号")
                result[link] = (fid, key)
    return result


def resolve_selection(graph: EvidenceMap, draft: SourcedDiagnosis | SourcedPhenotype):
    index = supporting_links(graph)
    selected = draft.evidence
    links = list(dict.fromkeys(selected.links))
    if unknown := set(links) - index.keys():
        raise ModelRetry(f"请从 links 可选列表选择完整的事实@陈述，不能引用 {sorted(unknown)}。")
    facts, keys = zip(*(index[link] for link in links), strict=True)
    refs = selected.reinterpretations
    providers = [*keys, *(r.source for r in refs)]
    if set(providers) - graph.statements.keys():
        raise ModelRetry("反证须来自已有条目。")
    conclusion_type = EstablishedPhenotype if isinstance(draft, SourcedPhenotype) else DiagnosticConclusion
    conclusion = conclusion_type(
        **draft.model_dump(exclude={"evidence"}),
        supporting_fact_ids=list(dict.fromkeys([*facts, *(r.fact for r in refs)])),
        supporting_specialties=list(dict.fromkeys(graph.statements[k].role for k in providers)),
    )
    attribution = Attribution(
        **selected.model_dump(exclude={"links"}),
        sources=list(dict.fromkeys(keys)),
        links=links,
    )
    verify_attributions(graph, [conclusion], [attribution])
    return conclusion, attribution


def verify_attributions(
    evidence: EvidenceMap,
    conclusions: list[ClinicalConclusion],
    attributions: list[Attribution],
) -> None:
    """逐条核对事实和署名的连接。是否存在语义蕴含仍需另评。"""
    if len(conclusions) != len(attributions):
        raise ModelRetry("按结论顺序逐项提交来源归属，省略空结论。")
    for conclusion, use in zip(conclusions, attributions, strict=True):
        items = evidence.statements
        if use.same_claim is not None:
            if len(use.same_claim) != len(set(use.same_claim)) or set(use.same_claim) - set(candidate_keys(evidence)):
                raise ModelRetry("same_claim 只能列本组真实的末次署名候选编号，每条一次。没有同层次候选时填空列表。")
        keys = set(use.sources + use.reservations)
        if keys - items.keys():
            raise ModelRetry(f"请核对条目号 {sorted(keys - items.keys())}")
        facts = set(conclusion.supporting_fact_ids)
        if use.links:
            index = supporting_links(evidence)
            if set(use.links) - index.keys():
                raise ModelRetry("所选事实和陈述不匹配。")
            linked = {index[link] for link in use.links}
            if {key for _, key in linked} != set(use.sources) or (
                {fid for fid, _ in linked} | {r.fact for r in use.reinterpretations} != facts
            ):
                raise ModelRetry("逐条来源与事实或署名记录不一致。")
        covered, roles = set(), set()
        for key in dict.fromkeys(use.sources):
            item = items[key]
            eligible = facts.intersection(item.facts, evidence.by_fact)
            if not eligible or item.status in ("not_recorded", "limited_by_exam"):
                raise ModelRetry(f"{key} 不能提供所列支持事实。请核实事实方向和局限。")
            roles.add(item.role)
            covered.update(eligible)
        for ref in use.reinterpretations:
            item = items.get(ref.source)
            if (
                not item
                or item.kind != "candidate"
                or item.candidate == conclusion.diagnosis
                or ref.fact not in facts
                or ref.fact not in item.opposing
                or ref.fact not in evidence.by_fact
            ):
                raise ModelRetry("反证须来自另一个候选的原始反对依据，注明所引事实及重新解释的理由。")
            roles.add(item.role)
            covered.add(ref.fact)
        if missing := facts - covered:
            raise ModelRetry(f"请补充实际使用以下事实的来源条目 {sorted(missing)}。")
        if roles != set(conclusion.supporting_specialties):
            raise ModelRetry(
                f"{conclusion.diagnosis} 所选依据的实际提供科室为 {sorted(roles)}，核对来源及科室。"
            )
        conclusion.supporting_fact_ids = list(dict.fromkeys(conclusion.supporting_fact_ids))
        conclusion.supporting_specialties = list(dict.fromkeys(conclusion.supporting_specialties))


class AlignedDiagnosis(ClinicalJudgment, extra="forbid"):
    priority: ConclusionPriority
    evidence: ScopeSelection


def speaker_record(state: SharedMDDState, role: str) -> dict:
    """本次末次署名和本人的回答。切分用于定位，整段按原顺序提供，问题不作表态。"""
    op = state.latest_opinions[role]
    passages, candidates = {}, {}

    def add(prefix, text):
        for i, part in enumerate(re.split(r"(?<=[。！？])", text or ""), 1):
            if part.strip():
                passages[f"{prefix}:{i}"] = part.strip()

    for n, candidate in enumerate(op.differential_diagnoses, 1):
        key = f"{role}.d{n}"
        candidates[key] = candidate.support_strength
        add(key, candidate.diagnosis)
        add(f"{key}.reason", candidate.rationale)
    add("summary", op.clinical_summary)
    for key, _, answer, _ in replies(state):
        if answer.target_specialty == role:
            add(f"reply.{key}", answer.answer)
    return {"candidates": candidates, "passages": passages}


def locate_claims(record: dict, extracted: SignedClaims) -> list[LocatedClaim]:
    if {c.candidate_id for c in extracted.claims} != set(record["candidates"]):
        raise ModelRetry("仅覆盖所给 candidates，每个候选至少一行。")
    located = []
    for c in extracted.claims:
        source = c.passage.rsplit(":", 1)[0]
        quote = record["passages"].get(c.passage, "")
        if not quote or (c.stance != "mentioned" and len(quote) < 2) or not (
            source in (c.candidate_id, f"{c.candidate_id}.reason", "summary") or source.startswith("reply.")
        ):
            raise ModelRetry(f"{c.candidate_id} 的 passage 只能指向该候选本身、本科摘要或实际答复。")
        located.append(LocatedClaim(**c.model_dump(), quote=quote))
    return located


def extract_scopes(state: SharedMDDState, *, model=None, config=None, on_progress=None) -> dict[str, LocatedClaim]:
    scopes = {}
    for role in sorted(state.latest_opinions):
        record = speaker_record(state, role)
        if not record["candidates"]:
            continue
        with managed_specialist_model("independent", model, config) as (resolved, params):
            agent = Agent(
                resolved, output_type=SignedClaims, retries=params.max_retries,
                system_prompt=Path(__file__).with_name("prompts").joinpath("signed_claims.md").read_text(),
                capabilities=[
                    reference_choices("candidate_id", choices=record["candidates"]),
                    reference_choices("passage", choices=record["passages"]),
                ],
            )

            @agent.output_validator
            def check(result: SignedClaims) -> SignedClaims:
                locate_claims(record, result)
                return result

            result = run_agent_sync(
                agent, json.dumps(record, ensure_ascii=False), model_settings=params.model_settings(),
                usage_limits=UsageLimits(request_limit=params.max_retries + 1),
                label=f"independent:scope:{role}", on_progress=on_progress,
            ).output
        for claim in locate_claims(record, result):
            scopes[f"b{len(scopes) + 1}"] = claim
    return scopes


def resolve_scopes(graph: EvidenceMap, draft: AlignedDiagnosis, scopes: dict[str, LocatedClaim]):
    """主持人只能引用实际抽取的同层表态。原句与署名由索引还原，不给来源计票。"""
    ids = draft.evidence.scope_ids
    if len(set(ids)) != len(ids) or set(ids) - scopes.keys():
        raise ModelRetry("只能引用本组有效的 scope_ids，每条一次。")
    rows = [scopes[k] for k in ids]
    if len({row.level for row in rows}) > 1:
        raise ModelRetry(f"{ids} 的表态不在同一层次。只保留与 proposition 相符的同层主张。")
    positions = []
    seen = set()
    for row in rows:
        if row.stance != "mentioned":
            key = row.candidate_id, row.stance
            if key in seen:
                raise ModelRetry("同一候选的同种表态只选一条最切题的原句。")
            seen.add(key)
            positions.append(StatedPosition(candidate_id=row.candidate_id, stance=row.stance, quote=row.quote))
    selection = EvidenceSelection(
        **draft.evidence.model_dump(exclude={"scope_ids"}),
        same_claim=list(dict.fromkeys(row.candidate_id for row in rows)), positions=positions,
    )
    conclusion, use = resolve_selection(
        graph, SourcedDiagnosis(**draft.model_dump(exclude={"evidence"}), evidence=selection),
    )
    return conclusion, use.model_copy(update={"scope_ids": ids})
