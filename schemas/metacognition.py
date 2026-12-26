"""团队认知契约。提交给模型的是本次角色所需的投影，完整记录只用于审计。"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from schemas.admission import Stage3Assessment
from schemas.comparison import PairComparison, validate_diagnoses
from schemas.mdd_state import (
    DecisionStage, DiagnosticConclusion, EvidenceSynthesis, NonBlank,
)
from schemas.protocol import Group
from schemas.strategies import Activity, Method, METHODS, Task


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class MetaBudget(Record):
    model_config = ConfigDict(frozen=True)
    max_batches: int | None = Field(default=None, ge=0)
    max_reselect: int | None = Field(default=None, ge=0)
    max_model_requests: int | None = Field(default=None, ge=1, exclude_if=lambda v: v is None)
    strategies: tuple[Method, ...] = METHODS

    @model_validator(mode="after")
    def unique_methods(self):
        if len(set(self.strategies)) != len(self.strategies):
            raise ValueError("策略开关重复")
        return self


class Issue(Record):
    id: NonBlank
    question: NonBlank
    affects: list[NonBlank] = Field(min_length=1, description="具体受影响的判断或行动")
    status: Literal["open", "resolved", "external", "redirected"]
    reason: NonBlank
    sources: list[NonBlank] = Field(default_factory=list)
    linked: list[NonBlank] = Field(default_factory=list, description="本版 issues 中与本问题关联的问题编号")
    revisit: str = Field(default="", description="留待外部资料时须说明何时重评")

    @model_validator(mode="after")
    def disposition(self):
        if self.status == "external" and not self.revisit:
            raise ValueError("外部资料问题须给出重评条件")
        return self


class Uptake(Record):
    activity_id: NonBlank
    issue_id: NonBlank
    effect: NonBlank = Field(description="实际答复及其对原依据、结论和安排的影响，未答部分明示")


class Synthesis(Record):
    """当前临床判断。工作诊断由程序从 ordered_diagnoses 的第一主诊断投影。"""
    focus: NonBlank | None = Field(description="当前最重要的 open 问题编号。仅待外部资料或无须继续时填 null。")
    issues: list[Issue]
    synthesis: EvidenceSynthesis
    admission: Stage3Assessment | None = None
    comparisons: list[PairComparison] = Field(default_factory=list, description="逐对比较病因候选，按原名引用。")
    ordered_diagnoses: list[DiagnosticConclusion] = Field(description="按顺序列出本次有依据的病因、待排及并存诊断")
    opposing_fact_ids: dict[str, list[NonBlank]] = Field(
        default_factory=dict, description="按判断名称列出反证的患者事实编号，不确定性写入 limiting_points"
    )
    reviewed_stage: DecisionStage
    plan_if_stop: NonBlank = Field(description="面向医生的综合判断，说明当前证据能作何决定及理由，不写内部阶段或过程")
    action_items: list[NonBlank] = Field(description="医生可直接阅读的检查或复核项目简称。不要重复临床目的和依据，具体执行条件交终判落实。第1、2阶段至少一项")
    limits: list[NonBlank]
    update_reason: NonBlank = Field(description="当前取舍依据。改动时指出原目标去向和判断撤回、修订或保留的原因")
    uptake: list[Uptake] = Field(default_factory=list, description="对上一批每一行动和每个所涉问题分别核对")

    @model_validator(mode="after")
    def consistency(self):
        ids = {row.id for row in self.issues}
        if len(ids) != len(self.issues):
            raise ValueError("本版 issues 中的问题编号不能重复")
        active = [row.id for row in self.issues if row.status == "open"]
        if self.focus is not None and self.focus not in active:
            raise ValueError(f"focus={self.focus} 不是本版开放问题。请从 {active} 选择，或填 null")
        for row in self.issues:
            if unknown := set(row.linked) - ids:
                raise ValueError(f"{row.id} 的 linked 引用了本版 issues 中不存在的编号 {sorted(unknown)}")
        primary = [d for d in self.ordered_diagnoses if d.priority == "primary"]
        if len(set(self.action_items)) != len(self.action_items):
            raise ValueError("后续项目不可重复")
        if self.reviewed_stage < 3 and not self.action_items:
            raise ValueError("需列出至少一项实际检查或复核安排")
        if self.reviewed_stage == 1 and primary:
            raise ValueError("尚无主要方向时仅列 secondary 待排")
        if self.reviewed_stage == 2 and not self.ordered_diagnoses:
            raise ValueError("形成初步判断时需给出候选")
        validate_diagnoses(self.reviewed_stage, self.ordered_diagnoses, self.comparisons, self.opposing_fact_ids,
                           self.admission, gaps=self.synthesis.true_gaps, conflicts=self.synthesis.updated_conflicts)
        self.synthesis.working_diagnosis = primary[0] if primary else None
        return self


class TeamState(Synthesis):
    version: int = Field(ge=1)
    activity_ids: list[str]
    facts: dict[str, str]
    source_groups: dict[str, str]
    source_ids: list[str]
    retrieval_counts: dict[str, int] = Field(default_factory=dict, exclude_if=lambda v: not v)
    guideline_ids: list[str] = Field(default_factory=list, exclude_if=lambda v: not v)
    changes: dict[str, list[str]] = Field(default_factory=dict)
    lost_support: dict[str, list[str]] = Field(default_factory=dict)


Verdict = Literal["成立", "不成立", "依据不足"]


def progress(relevance: Verdict, validity: Verdict, materiality: Verdict) -> str:
    tests = (relevance, validity, materiality)
    if "不成立" in tests:
        return "no_value"
    return "uncertain" if "依据不足" in tests else "valuable"


class Criterion(Record):
    verdict: Verdict
    reason: NonBlank
    sources: list[NonBlank] = Field(min_length=1)


class Finding(Record):
    id: NonBlank
    issue_id: NonBlank | None = Field(description="关联现有问题编号。全局风险或新遗漏可空")
    change: NonBlank
    status: Literal["initial", "unchanged", "changed", "unprocessed"]
    sources: list[NonBlank] = Field(min_length=1)
    relevance: Criterion | None = None
    validity: Criterion | None = None
    materiality: Criterion | None = None
    risks: list[NonBlank]
    obstacle: str
    remaining_sources: list[NonBlank]
    needs_response: bool = Field(description="影响取舍的纠错、异议和重要遗漏需逐项回应")

    def result(self) -> str:
        if self.status != "changed":
            return "not_applicable" if self.status == "initial" else self.status
        return progress(self.relevance.verdict, self.validity.verdict, self.materiality.verdict)

    @model_validator(mode="after")
    def complete(self):
        if self.status == "changed" and not all([self.relevance, self.validity, self.materiality]):
            raise ValueError("发生变化时逐项给出三项判据、理由与出处")
        return self


class Inspection(Record):
    findings: list[Finding] = Field(min_length=1)
    goal_check: NonBlank
    stop_check: NonBlank


class Review(Inspection):
    before: int | None
    after: int
    results: dict[str, str]


class Response(Record):
    finding_id: NonBlank
    disposition: Literal["accept", "partial", "disagree"]
    rationale: NonBlank
    sources: list[NonBlank] = Field(min_length=1)
    residual_risk: str = Field(default="", description="有异议时保留剩余影响与限制")
    requires_revision: bool = Field(description="若维持本版的事实、判断、前提或安排会有实质错误，则必须修订。只补充既定安排执行细节时为假")


class Option(Record):
    task: Task
    outcomes: list[NonBlank] = Field(min_length=1, description="合理结果及各自如何改变或确认具体决定")
    inconclusive: NonBlank = Field(description="仍不能区分时的限度")
    advantage_over_stop: NonBlank
    rejection: str = Field(default="", description="未选的原因。入选留空")


class Deferral(Record):
    issue_id: NonBlank
    reason: NonBlank
    revisit: NonBlank


class Proposal(Record):
    rationale: NonBlank
    deferred: list[Deferral] = Field(default_factory=list)
    handoff: list[NonBlank] = Field(
        default_factory=list, exclude_if=lambda v: not v,
        description="终判落实原有安排时需注意的条件，只限执行细节，不得据此增删检查、修正事实、改变诊断或处置。",
    )
    blocked_by: str = Field(
        default="", exclude_if=lambda v: not v,
        description="仅在已无额度且仍有实质错误使当前判断无法安全交付时说明原因。将终止运行，不生成纪要。",
    )
    revision: str = Field(default="", description="确需重新综合时指明应修正的判断和依据，消耗一批。与 stop_reason 互斥，无修订留空")
    stop_reason: str = Field(default="", description="只有无需再修订且没有选中行动时填写结束原因，其他情况留空")
    resource_limited: bool = Field(default=False, description="仅因行动额度用尽而无法继续时为真")
    independent_batch: bool = Field(default=False, description="多任务仅在相互独立且均有必要时同时入选并置真")

    def tasks(self) -> list[Task]:
        return self.selected


class DirectChoice(Proposal):
    selected: list[Task]


class FeedbackChoice(DirectChoice):
    responses: list[Response]


class CompareChoice(Proposal):
    if_stop: NonBlank
    options: list[Option] = Field(description="只列有理由考虑的候选，允许没有可行行动")
    selected: list[NonBlank] = Field(description="入选的 task.id 列表")

    def tasks(self) -> list[Task]:
        candidates = {option.task.id: option.task for option in self.options}
        if len(candidates) != len(self.options) or set(self.selected) - candidates.keys():
            raise ValueError("候选编号须唯一，入选编号必须在候选中")
        if any(bool(o.rejection) == (o.task.id in self.selected) for o in self.options):
            raise ValueError("逐项说明未选原因，入选项 rejection 留空")
        return [candidates[key] for key in self.selected]


class FullChoice(CompareChoice):
    responses: list[Response]


def choice_type(group: Group):
    return (FullChoice if group.feedback else CompareChoice) if group.compare else (
        FeedbackChoice if group.feedback else DirectChoice
    )


Selection = FullChoice | FeedbackChoice | CompareChoice | DirectChoice


class Choice(Record):
    state_version: int
    proposal: Selection
    rejected_proposals: list[Selection] = Field(default_factory=list, exclude_if=lambda v: not v)
    rejected_attempts: list[str] = Field(default_factory=list)
    activity_ids: list[str] = Field(default_factory=list)


class Reopen(Record):
    state_version: int
    reason: NonBlank
    retrieval_indices: list[int] = Field(default_factory=list, exclude_if=lambda v: not v)


class MetaAudit(Record):
    budget: MetaBudget
    max_ct_probes: int | None = Field(ge=0)
    usual_rounds: int | None = Field(ge=0)
    initial_retrieval_counts: dict[str, int] = Field(default_factory=dict, exclude_if=lambda v: not v)
    usual_retrieval_counts: list[dict[str, int]] = Field(default_factory=list, exclude_if=lambda v: not v)
    states: list[TeamState] = Field(default_factory=list)
    reviews: list[Review] = Field(default_factory=list)
    choices: list[Choice] = Field(default_factory=list)
    activities: list[Activity] = Field(default_factory=list)
    reopened: list[Reopen] = Field(default_factory=list)
    final_retrieval_start: int | None = Field(
        default=None, ge=0, exclude_if=lambda v: v is None,
        description="最后一次终判开始前，主持人已有的检索记录条数。",
    )
    stop_kind: Literal["normal", "resource_limited"] = "normal"
    stop_reason: str = ""
