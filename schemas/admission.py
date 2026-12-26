"""五组共用的第三阶段诊断准入。诊断依据的临床意义仍由主持人判断。

程序逐项验证证明路径、来源、反证与尚待解决的问题。用药安全另行校验。
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Annotated, Literal

from pydantic import BaseModel, Field, StringConstraints, model_validator


Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Evidence = Annotated[list[Text], Field(min_length=1)]


class Condition(BaseModel, extra="forbid"):
    criterion: Text = Field(description="能从患者资料核对的单一事实命题，按肯定形式书写。")
    required: Literal["present", "excluded"] = Field(description="成立条件要求命题存在或经检查排除。")
    observed: Literal["present", "excluded", "pending", "unknown", "limited"]
    fact_ids: list[Text] = Field(description="明确存在或排除时填写直接证据，其他情形留空。")
    min_sources: int = Field(default=1, ge=1, description="标准明确要求独立来源时填写，不能按复述次数凑足。")

    @model_validator(mode="after")
    def evidence(self):
        if (self.observed in ("present", "excluded")) != bool(self.fact_ids):
            raise ValueError("明确存在或排除必须有患者实证，待回报、未查及受限不得充当实证")
        return self


class DiagnosticRoute(BaseModel, extra="forbid"):
    all_of: list[Condition] = Field(min_length=1, description="同一路径的全部必要条件，必须逐项成立。")


class Rebuttal(BaseModel, extra="forbid"):
    fact_id: Text = Field(description="原反证编号。")
    fact_ids: Evidence = Field(description="能解释或限定这条反证的患者事实编号。")
    explanation: Text = Field(description="说明反证仍有何影响、为何未推翻此诊断。")


class Alternative(BaseModel, extra="forbid"):
    diagnosis: Text
    relation: Literal["disfavored", "coexisting"]
    fact_ids: Evidence = Field(description="引用既有比较中使主诊断胜出的实质区分依据，或支持独立并存的实证。")
    explanation: Text = Field(description="为何该解释不足以替代主诊断，或为何属于有独立依据的并存过程。")


class DiagnosticCase(BaseModel, extra="forbid"):
    diagnosis: Text = Field(description="对应且仅对应一项 primary 的原诊断名。")
    basis: Text = Field(description="适用的诊断标准或临床判据，注明必要条件及替代路径的依据。")
    applicability: Text = Field(description="结合患者及病程说明采用该标准或判据的适用范围和限制。")
    applicability_fact_ids: Evidence
    guideline_ids: list[Text] = Field(default_factory=list, description="引用指南时用可见诊断片段的 chunk_id。")
    any_of: list[DiagnosticRoute] = Field(min_length=1, description="可替代的完整诊断路径，至少一条成立。")
    counterevidence: list[Rebuttal] = Field(default_factory=list)
    alternatives: list[Alternative] = Field(default_factory=list)


class GapDisposition(BaseModel, extra="forbid"):
    source: Literal["pending", "missing"]
    item: Text = Field(description="pending 填在途事实编号，missing 填 true_gaps 的原项目名。")
    impact: Literal["diagnosis", "treatment", "noncritical"] = Field(
        description="决定诊断能否成立、启动个体化治疗前必须核实、或仅影响后续观察。"
    )
    reason: Text = Field(description="指出缺项会改变什么决定，何以影响或不影响主诊断成立。")


class Resolution(BaseModel, extra="forbid"):
    conflict_id: Text
    fact_ids: Evidence = Field(description="直接消解此项分歧的患者证据，不能引用意见或投票。")
    explanation: Text = Field(description="核对哪些相反判断及其依据后消解。")


class Stage3Assessment(BaseModel, extra="forbid"):
    cases: list[DiagnosticCase] = Field(min_length=1, description="每项主要病因各一份证明。")
    gaps: list[GapDisposition] = Field(default_factory=list)
    resolutions: list[Resolution] = Field(default_factory=list)

    @property
    def guideline_ids(self) -> list[str]:
        return list(dict.fromkeys(cid for case in self.cases for cid in case.guideline_ids))

    @property
    def treatment_holds(self) -> list[GapDisposition]:
        return [gap for gap in self.gaps if gap.impact == "treatment"]


ADMISSION_PROMPT = """仅第 3 阶段提交 admission，第 1、2 阶段填 null。对每项 primary 分别在 cases 说明采用的诊断判据、
适用理由和患者事实，引用指南时填写可见的诊断片段编号。any_of 中列可替代路径，每条路径 all_of 列全必要条件。
条件按肯定命题表述，分别给出所需方向 required 与实见状态 observed。明确存在或排除必须有患者实证，
未查、受限、待回报均不能当作阴性。同源复述不能增加来源数。至少一条路径全部满足，含直接支持该病因的正向事实。
counterevidence 逐条回应原反证并给出化解依据。alternatives 逐项说明其余病因，用比较中实际胜出的区分依据，
有独立实证的并存过程单列。gaps 逐项列出在途编号及真实缺口原名，解释影响诊断、仅影响治疗或非关键的理由。
resolutions 逐项引用已消解分歧的实证。有未解核心分歧、决定性诊断缺口或未分清的竞争解释时不能进入第 3 阶段。
treatment 表示启动前必须核实的条件，保留诊断，可以给参考方案或暂缓，不得个体化给药。"""


def _index(rows, key, label):
    result = {key(r): r for r in rows}
    if len(result) != len(rows):
        raise ValueError(f"{label}重复")
    return result


def _cover(actual, expected, label):
    actual, expected = set(actual), set(expected)
    if actual != expected:
        raise ValueError(f"须逐项对应{label}，缺少 {sorted(expected - actual)}，多出 {sorted(actual - expected)}")


def validate_admission(
    stage: int,
    admission: Stage3Assessment | None,
    conclusions,
    *,
    facts: Mapping[str, str] | Iterable[str] | None = None,
    pending: Iterable[str] | None = None,
    gaps=None,
    conflicts=None,
    opposing: Mapping[str, Iterable[str]] | None = None,
    rivals: Mapping[str, Iterable[str]] | None = None,
    comparisons: Mapping[tuple[str, str], Iterable[str]] | None = None,
    coexisting: Iterable[tuple[str, str]] | None = None,
    guidelines: Iterable[str] | None = None,
    source_groups: Mapping[str, str] | None = None,
    polarities: Mapping[str, str] | None = None,
) -> None:
    """模型组装时校验内部关系，主持人和审计再传入本版实际上下文。空集合与未传入不同。"""
    if stage != 3:
        if admission is not None:
            raise ValueError("仅 Stage 3 可以提交诊断准入评估。第 1、2 阶段请将 admission 设为 null")
        return
    if admission is None:
        raise ValueError("Stage 3 必须提交主诊断成立依据 admission")
    # 校验已载入的模型时也检查嵌套字段，不能靠 model_copy 或事后变动绕过非空约束。
    admission = Stage3Assessment.model_validate(admission.model_dump())

    diagnoses = _index([d for d in conclusions if d.priority != "phenotype"], lambda d: d.diagnosis, "病因候选")
    primary = {name for name, d in diagnoses.items() if d.priority == "primary"}
    if not primary:
        raise ValueError("Stage 3 必须有主要病因，单独表型或待排方向不能通过")
    cases = _index(admission.cases, lambda x: x.diagnosis, "主要诊断证明")
    _cover(cases, primary, "每项主要诊断")

    dispositions = _index(admission.gaps, lambda g: (g.source, g.item), "缺口处置")
    waiting = {item for source, item in dispositions if source == "pending"}
    if pending is not None:
        _cover(waiting, pending, "在途事实")
    if gaps is not None:
        _cover({item for source, item in dispositions if source == "missing"},
               {g if isinstance(g, str) else g.item for g in gaps}, "真实缺口")
    if any(g.impact == "diagnosis" for g in admission.gaps):
        raise ValueError("仍有决定性诊断缺口，不能进入 Stage 3")

    available = set(facts) if facts is not None else None
    valid_guides = set(guidelines) if guidelines is not None else None
    polarity = polarities or {}
    coexistence = {frozenset(p) for p in coexisting} if coexisting is not None else None

    def check(ids):
        refs = set(ids)
        if not refs or len(refs) != len(ids):
            raise ValueError("患者证据不能为空或重复")
        if available is not None and not refs <= available:
            raise ValueError("只能引用本版已共享且可用的患者证据")
        if refs & waiting or any(polarity.get(k) in (
            "pending", "unknown", "limited", "not_recorded", "limited_by_exam", "unassessable",
        ) for k in refs):
            raise ValueError("未查、受限或在途记录不能作为确证依据")
        if isinstance(facts, Mapping) and any(not facts[k] or not str(facts[k]).strip() for k in refs):
            raise ValueError("患者证据不能只有编号而无可见内容")
        return refs

    resolved = _index(admission.resolutions, lambda r: r.conflict_id, "分歧处置")
    if conflicts is not None:
        conflicts = list(conflicts)
        if any(c.is_core and not c.resolved for c in conflicts):
            raise ValueError("未解核心分歧不能进入 Stage 3")
        _cover(resolved, {c.conflict_id for c in conflicts if c.resolved}, "已消解分歧")
    for resolution in resolved.values():
        check(resolution.fact_ids)

    for name, case in cases.items():
        support = check(diagnoses[name].supporting_fact_ids)
        check(case.applicability_fact_ids)
        if valid_guides is not None and not set(case.guideline_ids) <= valid_guides:
            raise ValueError("判据只能引用当前可见的适用诊断指南片段")
        objections = _index(case.counterevidence, lambda r: r.fact_id, "反证")
        if opposing is not None:
            _cover(objections, opposing.get(name, ()), f"{name}的反证")
        for fid, item in objections.items():
            check([fid])
            if not check(item.fact_ids).difference(objections):
                raise ValueError("必须引用反证以外的实证解释反证")

        satisfied = False
        states = {}
        for route in case.any_of:
            conditions = _index(route.all_of, lambda c: c.criterion, "同路径必要条件")
            complete = True
            anchored = False
            for criterion, term in conditions.items():
                if states.setdefault(criterion, term.observed) != term.observed:
                    raise ValueError("同一判据的实见状态前后矛盾")
                if term.required != term.observed:
                    complete = False
                if not term.fact_ids:
                    continue
                refs = check(term.fact_ids)
                contrary = "negative" if term.observed == "present" else "positive"
                if any(polarity.get(fid) == contrary for fid in refs):
                    raise ValueError("判据实见方向与记录的已知极性矛盾")
                groups = refs if source_groups is None else {source_groups[k] for k in refs if source_groups.get(k)}
                if term.min_sources > 1 and len(groups) < term.min_sources:
                    complete = False
                if term.required == term.observed == "present" and (refs & support).difference(objections):
                    anchored = True
            if complete and anchored:
                satisfied = True
        if not satisfied:
            raise ValueError(f"{name}缺少同时满足所有必要条件且有正向患者依据的诊断路径")

        others = _index(case.alternatives, lambda x: x.diagnosis, "竞争或并存解释")
        expected = set(diagnoses) - {name}
        if rivals is not None:
            expected.update(rivals.get(name, ()))
        _cover(others, expected, f"{name}的竞争或并存解释")
        for other, item in others.items():
            refs = check(item.fact_ids)
            pair = (name, other)
            coexist = item.relation == "coexisting"
            if coexistence is not None and coexist != (frozenset(pair) in coexistence):
                raise ValueError("并存关系与已核对的病因比较不一致")
            if coexist:
                if comparisons is not None and (comparisons.get(pair) or comparisons.get((other, name))):
                    raise ValueError("已作为竞争解释作出取舍，不能改称并存")
                if other not in diagnoses or not refs.intersection(diagnoses[other].supporting_fact_ids):
                    raise ValueError("并存解释缺少该候选的患者依据")
            elif other in primary:
                raise ValueError("相互竞争且尚需取舍的病因不能同时列为主要诊断")
            elif comparisons is not None and not refs <= set(comparisons.get(pair, ())):
                raise ValueError("竞争解释未被实际区分，须引用主诊断胜出的直接依据")
