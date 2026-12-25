"""按已共享来源重建策略输入。独立会话从白名单开始，不能靠删减整块讨论记录实现。"""

from collections import defaultdict
from collections.abc import Sequence
from hashlib import sha256
import json
import re
import unicodedata

from agents.specialist_runtime import collect_opinion_fact_ids
from schemas.mdd_state import SharedMDDState
from schemas.strategies import Activity, Task
from tools.ct_metadata import is_usable_observation
from tools.ct_quant.schema import format_quant_for_prompt


# 原文中的显式立场无法安全拆分时保留在署名侧，不能删词改变原意。
STANCE = re.compile(
    r"首选|首位|次选|次位|优先|排在|排序|倾向|投票|共识|赞同|反对|主张|"
    r"支持.{0,8}诊断|诊断为|可能性|置信度|把握度|意见|结果预期|监控|主持人|"
    r"(?:风湿(?:免疫)?|影像|放射|呼吸|病理)科|pulmonology|rheumatology|radiology|pathology|"
    r"\b(strong|moderate|weak|preferred|ranked|leading)\b", re.I,
)


def digest(payload) -> str:
    return sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def _answers(shared, history):
    # 首次执行和 Trace 读回时，有的上层调用只持有其一。
    answers = {r.query_id: r for rnd in shared.arbitration_rounds for r in rnd.responses}
    answers.update({r.query_id: r for activity in history for r in activity.responses})
    return answers.values()


def _rows(shared: SharedMDDState, history, *, blind=False):
    """一条客观所见可依赖一组编号。禁止拆成多张独立赞成票。"""
    ids = {fid for op in shared.latest_opinions.values() for fid in collect_opinion_fact_ids(op)}
    rows = set()
    for reply in _answers(shared, history):
        definite = reply.status in ("confirmed", "excluded")
        # 受限或未记录针对核查目标。仍可核对答复明确引用的已回报原文，不能把回答当成影像实证。
        ids.update(reply.supporting_fact_ids)
        # 回答可以混入解释。独立调用仅用签署过的客观发现和原始记录。
        if definite and not blind and reply.target_specialty == "radiology" and reply.supporting_fact_ids:
            rows.add((tuple(sorted(set(reply.supporting_fact_ids))), reply.answer))
    for fid in ids.intersection(shared.source_facts).difference(shared.pending_facts):
        rows.add(((fid,), shared.source_facts[fid]))
    quant = shared.ct_quant
    if quant:
        rows.add(((quant.obs_id,), format_quant_for_prompt(quant).removeprefix(f"[{quant.obs_id}] ")))
    rad = shared.latest_opinions.get("radiology")
    for finding in rad.objective_findings if rad else []:
        support = tuple(sorted(set(finding.supporting_fact_ids)))
        if not (quant and support == (quant.obs_id,)):
            rows.add((support, finding.statement))
    return sorted(rows)


def shared_facts(shared: SharedMDDState, history: Sequence[Activity] = ()) -> dict[str, str]:
    grouped = defaultdict(list)
    for refs, text in _rows(shared, history):
        if set(refs).intersection(shared.pending_facts):
            continue
        for fid in refs:
            grouped[fid].append(("共同依据 " + "、".join(refs) + "　" if len(refs) > 1 else "") + text)
    return {fid: "\n".join(dict.fromkeys(grouped[fid])) for fid in sorted(grouped)}


def source_groups(shared: SharedMDDState, history: Sequence[Activity] = ()) -> dict[str, str]:
    # 同次 CT 的多个序列、观察、测量保留各自编号；统计来源时仍是一次检查。
    return {fid: fid if fid in shared.source_facts else "本次胸部CT"
            for fid in shared_facts(shared, history)}


def role_sources(shared, history, owner):
    """仅解释本科已有引用。临床两科可核对原本可见的共享临床记录。"""
    roles = {"pulmonology", "rheumatology"} if owner in ("pulmonology", "rheumatology") else {owner}
    ids = {
        fid for role, op in shared.latest_opinions.items() if role in roles
        for fid in collect_opinion_fact_ids(op)
    }
    if owner == "radiology" and shared.ct_quant:
        ids.add(shared.ct_quant.obs_id)
    for r in _answers(shared, history):
        if r.target_specialty in roles:
            ids.update(r.supporting_fact_ids)
    return ids


def initial_patterns(shared):
    initial = shared.initial_opinions.get("radiology")
    return initial.pattern_map if initial else {}


def names(task, shared):
    if task.subject == "pattern":
        patterns = initial_patterns(shared)
        # 编号体现初始排序。独立重评按名称排序，只看完整候选，不携带初评次序和理由。
        return sorted({c.label for k, c in patterns.items()
                       if not task.hypotheses or k in task.hypotheses or c.label in task.hypotheses})
    if task.hypotheses:
        return sorted(set(task.hypotheses))
    opinions = shared.latest_opinions
    return sorted({
        d.diagnosis for role, op in opinions.items() if task.owner in (role, "chair")
        for d in op.differential_diagnoses if not STANCE.search(d.diagnosis)
    })


def _text_key(text):
    # 仅比较格式差异，保留小数点、量纲、正负号及不等号，不改送入模型的原文。
    folded = unicodedata.normalize("NFKC", text).casefold()
    return re.sub(r"[\s,:;、。‘’“”]+|(?<!\d)\.|\.(?!\d)", "", folded)


def _fresh(task: Task, shared, history, raw_ct, limits):
    allowed = set(shared.source_facts) | {r.obs_id for r in raw_ct if is_usable_observation(r)}
    if shared.ct_quant:
        allowed.add(shared.ct_quant.obs_id)
    remove = set(task.withdraw)
    # 原始来源为可分离的最小单位。合并表述中有一个撤去编号时，整条不送；
    # 同次 CT 仍可保留其他单独有据的观察，不能传入原解释或以它为唯一依据的推断。
    rows = _rows(shared, history, blind=True)
    withheld = {_text_key(text) for ids, text in rows if remove.intersection(ids)}
    copies = set()
    material = []
    for ids, text in rows:
        if remove.intersection(ids):
            continue
        if _text_key(text) in withheld:
            copies.update(ids)
            continue
        if set(ids) - allowed or STANCE.search(text):
            limits.append("部分原文或所见无法与立场、无效观察可靠分离，未纳入重算。")
            continue
        material.append({"ids": list(ids), "text": text})
    visible = {fid for row in material for fid in row["ids"]}
    if set(shared_facts(shared, history)) - visible - remove:
        limits.append("存在缺少可独立呈现原文的引用，结果仅适用于本次投影。")
    options = names(task, shared)
    if task.method == "premise":
        # 同一编号兼引被撤依据的复述和其他所见时，原始所见可读，不能据此恢复依赖不明的推断。
        residual = visible - copies
        remaining = {
            c.diagnosis for op in shared.latest_opinions.values()
            for c in op.differential_diagnoses if set(c.supporting_fact_ids) & residual and not STANCE.search(c.diagnosis)
        }
        if task.subject == "pattern":
            remaining = {c.label for c in initial_patterns(shared).values()
                         if set(c.supporting_fact_ids) & residual}
        requested = {_text_key(name) for name in options}
        options = sorted(name for name in remaining if _text_key(name) in requested)
    data = {"observations": material, "hypotheses": options}
    if task.method == "premise":
        # 不回传问题原话，问题中常会逐字提到需排除的前提。
        data["question"] = "限于这些材料，重新判断相关解释的次序、成立条件和行动条件。"
        if not task.independent and task.subject != "pattern":
            # 普通前提检验允许保留另有依据的署名位置，不能带出候选理由或已移除的依赖。
            data["remaining_claims"] = {
                role: [
                    {"name": c.diagnosis, "support": sorted(set(c.supporting_fact_ids) & residual),
                     "against": sorted(set(c.opposing_fact_ids) & residual)}
                    for c in op.differential_diagnoses
                    if set(c.supporting_fact_ids) & residual and not STANCE.search(c.diagnosis)
                ] for role, op in sorted(shared.latest_opinions.items())
            }
    else:
        data["question"] = task.question
    data["focus_ids"] = sorted(set(task.sources) & visible)
    return data, visible


def analysis_input(task: Task, shared, history, judgment, raw_ct):
    limits = []
    if task.independent or task.method == "premise":
        data, ids = _fresh(task, shared, history, raw_ct, limits)
    else:
        facts = shared_facts(shared, history)
        roles = shared.latest_opinions if task.owner == "chair" else {task.owner: shared.latest_opinions[task.owner]}
        if task.owner != "chair":
            permitted = role_sources(shared, history, task.owner)
            facts = {fid: text for fid, text in facts.items() if fid in permitted}
        ids = set(facts)
        data = {"question": task.question, "facts": facts, "focus_ids": task.sources}
        if task.method == "verify":
            data["pending"] = shared.pending_facts
        elif task.method in ("clarify", "hypothesize"):
            data["signed"] = {
                role: op.model_dump(exclude={"case_id"}, exclude_defaults=True)
                for role, op in sorted(roles.items())
            }
            if task.owner == "chair":
                data["team_judgment"] = {
                    key: judgment[key] for key in ("ordered_diagnoses", "opposing_fact_ids", "plan_if_stop", "synthesis")
                    if key in judgment
                }
        elif task.method == "differentiate":
            data["hypotheses"] = names(task, shared)
    if task.subject == "pattern":
        data["subject"] = "仅对照所给完整影像候选，观察不足时说明限制。"
        data.setdefault("hypotheses", names(task, shared))
    data["anchors"] = shared.base_anchors.model_dump(exclude_none=True)
    groups = source_groups(shared, history)
    data["source_groups"] = {k: v for k, v in groups.items() if k in ids}
    return data, sorted(ids), list(dict.fromkeys(limits))
