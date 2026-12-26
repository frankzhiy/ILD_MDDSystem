"""同一套比较、准入与证据变化核对，用于模型返回和已保存结果的重放。"""
from __future__ import annotations

from collections.abc import Mapping

from agents.specialist_runtime import collect_opinion_fact_ids
from schemas.comparison import validate_diagnoses
from schemas.radiology_reading import CT_OBSERVATION_ID
from tools.ragflow.retrieve import DIAGNOSTIC_CLINICAL_STAGES


def active_fact_ids(opinions, rounds, quant):
    """保留获准临床原文，CT 只接受现行客观所见和确切答复，排除仅见于历史候选的引用。"""
    refs = {fid for opinion in opinions.values() for fid in collect_opinion_fact_ids(opinion)}
    rad = opinions.get("radiology")
    image_ids = {fid for finding in (rad.objective_findings if rad else ())
                 if finding.finding.strip() for fid in finding.supporting_fact_ids}
    for rnd in rounds:
        for response in rnd.responses:
            refs.update(response.supporting_fact_ids)
            if response.target_specialty == "radiology" and response.status in ("confirmed", "excluded"):
                image_ids.update(response.supporting_fact_ids)
    if quant:
        refs.add(quant.obs_id)
    return {fid for fid in refs if not CT_OBSERVATION_ID.fullmatch(fid) or fid in image_ids}


def check_evidence(row, *, facts, pending, opinions, polarities, guidelines, conflicts, gaps, groups=None):
    """证据按本版本投影；不将未参与比较的意见、指南或推演当成患者事实。"""
    stage = getattr(row, "reviewed_stage", None)
    diagnoses = row.ordered_diagnoses if stage else row.conclusions
    stage = stage or row.final_stage
    names = {c.diagnosis for c in diagnoses if c.priority != "phenotype"}
    observed = set(facts) - set(pending)
    if stage == 3:
        for opinion in opinions.values():
            for candidate in opinion.differential_diagnoses:
                name = candidate.diagnosis
                if name in names and (set(candidate.opposing_fact_ids) & observed) - set(row.opposing_fact_ids.get(name, ())):
                    raise ValueError(f"主要判断须处理已署名且仍可见的反证：{name}")
    guides = {
        key for key, chunk in guidelines.items()
        if DIAGNOSTIC_CLINICAL_STAGES.intersection(chunk["stages"] if isinstance(chunk, dict) else chunk.meta.clinical_stages)
    }
    if groups is None:
        groups = {fid: fid if fid in polarities else "本次胸部CT" for fid in observed}
    available = {k: facts[k] for k in observed} if isinstance(facts, Mapping) else observed
    validate_diagnoses(stage, diagnoses, row.comparisons, row.opposing_fact_ids, row.admission,
                       facts=available, pending=pending, gaps=gaps, conflicts=conflicts,
                       guidelines=guides, source_groups=groups, polarities=polarities)


def check_synthesis(row, shared, facts, guidelines, groups):
    row.synthesis.selected_pattern(shared.initial_opinions.get("radiology"), facts)
    check_evidence(row, facts=facts, pending=shared.pending_facts, opinions=shared.latest_opinions,
                   polarities=shared.polarities, guidelines=guidelines, conflicts=row.synthesis.updated_conflicts,
                   gaps=row.synthesis.true_gaps, groups=groups)


def clinical_content(row):
    """修订和差异记录共用同一份判断。仅改问题标题、切换焦点或登记回执不算修订。"""
    s = row.synthesis
    return {
        "候选及依据": {
            d.diagnosis: (i, d.priority, sorted(d.supporting_fact_ids), sorted(d.supporting_specialties),
                          d.cited_guidelines, d.rationale, d.limiting_points)
            for i, d in enumerate(row.ordered_diagnoses)
        },
        "反证": row.opposing_fact_ids,
        "鉴别依据及前提": {
            " / ".join(sorted((p.left, p.right))): p
            for p in [*row.comparisons, *s.pattern_comparisons]
        },
        "问题": {i.id: (i.status, i.reason, i.revisit, i.affects, i.sources) for i in row.issues},
        "判断与行动条件": {
            "影像取舍": (s.pattern_choice, s.pattern_order, s.pattern_fact_ids, s.pattern_reason, s.pattern_withdrawals),
            "已确认病变": s.established_phenotype, "主要诊断成立条件": row.admission,
            "已确认所见": s.confirmed_key_findings, "病因限制": s.etiology_limitation,
            "核心分歧及处理": s.updated_conflicts, "实际缺口": s.true_gaps, "已核销缺口": s.resolved_false_gaps,
            "用药前提": s.safety_holds, "判断局限": row.limits, "决策深度": row.reviewed_stage,
            "当下安排": (row.action_items, row.plan_if_stop),
        },
    }


def changes_since(previous, current, facts):
    """列出版本差异供核对。差异本身不判定进展，更不决定是否停止。"""
    if previous is None:
        return {}
    result = {}

    for label, keys in (("新增事实", facts.keys() - previous.facts.keys()),
                        ("撤回或不再共享", previous.facts.keys() - facts.keys()),
                        ("原事实表述变化", {k for k in facts.keys() & previous.facts.keys() if facts[k] != previous.facts[k]})):
        if keys:
            result[label] = sorted(keys)
    updated = clinical_content(current)
    for label, before in clinical_content(previous).items():
        after = updated[label]
        items = [k for k in sorted(before.keys() | after.keys()) if before.get(k) != after.get(k)]
        if items:
            result[label] = items
    return result
