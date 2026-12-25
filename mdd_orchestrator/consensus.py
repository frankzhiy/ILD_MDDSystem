"""B 的第一阶段。在主持人看到署名意见之前，只呈现可共享的客观依据。"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import re
from typing import TYPE_CHECKING

from pydantic_ai import Agent, ModelRetry, UsageLimits

from agents.specialist_runtime import managed_specialist_model, reference_choices
from llm.client import run_agent_sync
from mdd_orchestrator.mechanism_b import build_evidence_map
from schemas.consensus import ConsensusAudit, EvidenceFirst, EvidenceProjection, SourceUse
from schemas.deliberation import EvidenceMap
from schemas.mdd_state import SharedMDDState
from tools.ct_metadata import is_usable_observation
from tools.ct_quant.schema import format_quant_for_prompt

if TYPE_CHECKING:
    from schemas.mdd_decision import MDDTrace


_NO_MATERIAL = "共享板没有可核对的已回报原文、客观影像所见或定量测量。"

# 候选名称和影像客观所见按既有契约不得夹带表态。发现显式表态时整项留到第二阶段，
# 不猜测删去限定语后还能否表达原意。自由文本语义仍需人工审阅。
_STANCE = re.compile(
    r"首选|首位|优先|第一|次选|次位|排在|并列|排序|倾向|可能性|考虑|推荐|把握|"
    r"赞同|支持|反对|一致认为|共识|上调|下调|风湿科|风湿免疫科|影像科|放射科|呼吸科|病理科|"
    r"pulmonology|rheumatology|radiology|pathology|\b(strong|moderate|weak|preferred)\b", re.I,
)


def _use(graph: EvidenceMap, facts: tuple[str, ...]) -> SourceUse:
    refs = sorted({key for fid in facts for key in graph.by_fact[fid]})
    roles = {graph.statements[key].role for key in refs}
    candidates = {key: graph.statements[key] for key in refs if graph.statements[key].kind == "candidate"}
    return SourceUse(
        facts=list(facts),
        references=refs,
        supporting=[key for key, item in candidates.items() if set(facts).intersection(item.facts)],
        opposing=[key for key, item in candidates.items() if set(facts).intersection(item.opposing)],
        unique_to=next(iter(roles)) if len(roles) == 1 else None,
    )


def _project(state: SharedMDDState, raw_ct_observations):
    graph = state.evidence_map
    if graph is None or "B" not in state.ablation_mode:
        raise ValueError("独立综合仅用于已经建立本组来源索引的 B 分支")
    shared = set(graph.by_fact) - state.pending_facts.keys()
    # 身份按事实编号判断。相同正文、不同编号的记录不自动合并。
    material = defaultdict(set)
    for fid in shared.intersection(state.source_facts):
        material[(fid,)].add(state.source_facts[fid])
    quant = state.ct_quant
    if quant and quant.obs_id in shared:
        material[(quant.obs_id,)].add(format_quant_for_prompt(quant).removeprefix(f"[{quant.obs_id}] "))

    # 视觉模型原始问答留在影像科。团队只可见其已公开的客观所见。
    # 同一所见引用多个观察时保留整组依据，禁止将其拆成多次独立发现。
    visual = {r.obs_id for r in raw_ct_observations if is_usable_observation(r)} & shared
    eligible = visual | ({quant.obs_id} if quant and quant.obs_id in shared else set())
    options = set()
    for item in graph.statements.values():
        if item.kind == "candidate" and item.candidate and not _STANCE.search(item.candidate):
            options.add(item.candidate.strip())
        if (
            item.kind == "finding" and item.role == "radiology" and set(item.facts) <= eligible
            and visual.intersection(item.facts) and not _STANCE.search(item.text)
        ):
            material[tuple(sorted(set(item.facts)))].add(item.text)

    observations, sources = {}, {}
    for i, (facts, texts) in enumerate(sorted(material.items()), 1):
        key = f"obs{i}"
        observations[key] = "\n".join(sorted(texts))
        sources[key] = _use(graph, facts)
    missing = shared - {fid for facts in material for fid in facts}
    unprojected = {fid: "没有可独立呈现的客观原文，留至署名综合时核实。" for fid in sorted(missing)}
    projection = EvidenceProjection(anchors=state.base_anchors, observations=observations, options=sorted(options))
    return projection, sources, unprojected


def form_consensus(
    state: SharedMDDState, *, raw_ct_observations=(), model=None, config=None, on_progress=None,
) -> ConsensusAudit:
    projection, sources, unprojected = _project(state, raw_ct_observations)
    if not sources:
        return ConsensusAudit(projection=projection, sources={}, unprojected=unprojected, skipped=_NO_MATERIAL)
    with managed_specialist_model("chair", model, config) as (resolved, params):
        agent = Agent(
            resolved, output_type=EvidenceFirst, retries=params.max_retries,
            system_prompt=Path(__file__).with_name("prompts").joinpath("evidence_first.md").read_text(),
            capabilities=[reference_choices("basis", "counterevidence", choices=projection.observations)],
        )

        @agent.output_validator
        def check(result: EvidenceFirst):
            if set(result.basis + result.counterevidence) - projection.observations.keys():
                raise ModelRetry("basis 和 counterevidence 请仅选择本次 observations 列出的编号。")
            return result

        preliminary = run_agent_sync(
            agent, projection.model_dump_json(), model_settings=params.model_settings(),
            usage_limits=UsageLimits(request_limit=params.max_retries + 1),
            label="chair:evidence_first", on_progress=on_progress,
        ).output
    return ConsensusAudit(projection=projection, sources=sources, unprojected=unprojected, preliminary=preliminary)


def verify_consensus(trace: MDDTrace, audit: ConsensusAudit) -> None:
    """从本组实际记录重建投影，避免以审计表自身证明来源。"""
    views = trace.case_views
    facts = (
        *views.pulmonology_view.clinical_facts,
        *views.rheumatology_view.clinical_facts,
        *(views.pathology_view.pathology_facts if views.pathology_view else []),
    )
    state = SharedMDDState(
        case_id=trace.case_id, ablation_mode=trace.ablation_mode,
        base_anchors=views.radiology_view.base_anchors,
        source_facts={f.fact_id: f.content for f in facts if f.polarity != "pending"},
        pending_facts={f.fact_id: f.content for f in facts if f.polarity == "pending"},
        ct_quant=trace.ct_quant, latest_opinions=trace.latest_opinions,
        arbitration_rounds=trace.arbitration_rounds,
    )
    state.evidence_map = build_evidence_map(state)
    if not trace.integration or trace.integration.evidence != state.evidence_map:
        raise ValueError("本组来源索引与实际署名和答复不一致")
    projection, sources, unprojected = _project(state, trace.raw_ct_observations)
    expected = ConsensusAudit(
        projection=projection, sources=sources, unprojected=unprojected,
        preliminary=audit.preliminary, skipped=None if sources else _NO_MATERIAL,
    )
    if audit != expected:
        raise ValueError("首次综合材料或引用关系与本组实际来源不一致")
