"""合并前的专科分歧与复议变化，和主持人随后作出的判断分开记录。"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, Field, model_validator

from schemas.deliberation import ClinicalRole, Text
from schemas.specialist_opinion import SpecialistOpinion, Specialty

if TYPE_CHECKING:
    from schemas.mdd_decision import MDDTrace
    from schemas.mdd_state import SharedMDDState


class Passage(BaseModel, extra="forbid"):
    role: Specialty
    phase: Literal["before", "event", "after", "current"]
    text: Text


class Disagreement(BaseModel, extra="forbid"):
    question: Text
    left: Text = Field(description="一科最能说明其立场或限制的原话编号")
    right: Text = Field(description="另一科对同一问题最有影响的不同意见编号")
    left_basis: Text
    right_basis: Text


class DissentReview(BaseModel, extra="forbid"):
    disagreement: Disagreement | None
    limits: Text = Field(description="没有实质分歧的理由，或所选分歧的适用范围")


Relation = Literal["ahead", "behind", "equal", "unstated"]


class Reconsideration(BaseModel, extra="forbid"):
    role: ClinicalRole
    target: Text = Field(description="固定的判断对象和对照解释，始终按同一方向比较")
    before: Text = Field(description="复议前最近的本科表态编号")
    event: Text = Field(description="确实转交给本科的答复编号")
    after: Text = Field(description="本科复议答复或更新后署名编号")
    prior_relation: Relation
    later_relation: Relation
    strength: Literal["stable", "stronger", "weaker", "unclear"]
    bearing: Literal["relative", "shared", "action_only", "correction", "unclear"]
    reasoning: Text = Field(description="原有优势依赖什么，实际材料改变了哪一步。若变化缺乏根据，指出缺口。")


class ChangeReview(BaseModel, extra="forbid"):
    changes: list[Reconsideration]
    limits: Text


class ReviewResponse(BaseModel, extra="forbid"):
    point: Text
    basis: Text = Field(description="分别核实两边的关键依据及其局限，说明哪些真的改变了相对判断。")
    consequence: Text = Field(description="对当前判断及行动的实质影响，若未采用则说明原因。")


class ProcessReview(BaseModel, extra="forbid"):
    dissent: DissentReview | None = None
    reconsideration: ChangeReview | None = None
    passages: dict[str, Passage] = Field(default_factory=dict)
    merge: list[ReviewResponse] = Field(default_factory=list)
    decision: list[ReviewResponse] = Field(default_factory=list)

    def points(self) -> dict[str, Disagreement | Reconsideration]:
        points = {}
        if self.dissent and self.dissent.disagreement:
            points["B1"] = self.dissent.disagreement
        if self.reconsideration:
            points.update({f"C{i}": row for i, row in enumerate(self.reconsideration.changes, 1)})
        return points

    def references(self) -> set[str]:
        return {ref for row in self.points().values() for ref in references(row)}

    def check_responses(self, responses: list[ReviewResponse]) -> None:
        expected = sorted(self.points())
        if sorted(r.point for r in responses) != expected:
            raise ValueError(f"process_points 的各项须分别核实一次，仅回应 {expected}。")

    @model_validator(mode="after")
    def _verify(self):
        if self.references() != self.passages.keys():
            raise ValueError("引文范围与核查内容不符")
        for row in self.points().values():
            entries = [self.passages[k] for k in references(row)]
            if isinstance(row, Disagreement):
                if entries[0].role == entries[1].role or any(p.phase != "current" for p in entries):
                    raise ValueError("分歧应引用两科的当次发言")
            elif [p.phase for p in entries] != ["before", "event", "after"] or any(p.role != row.role for p in entries):
                raise ValueError("复议须对照同一接收科的前后署名和收到的答复")
        return self


def references(row: Disagreement | Reconsideration) -> tuple[str, ...]:
    if isinstance(row, Disagreement):
        return row.left, row.right
    return row.before, row.event, row.after


def _signature(records, phase, role, op):
    if op.specialty != role:
        raise ValueError("发言人与署名专科不一致")
    prefix = f"{phase}.{role}"
    records[prefix] = Passage(role=role, phase=phase, text=op.clinical_summary)
    for index, item in enumerate(op.differential_diagnoses, 1):
        text = " / ".join([item.diagnosis, item.support_strength, item.rationale, *item.against_or_limiting_points])
        records[f"{prefix}.d{index}"] = Passage(role=role, phase=phase, text=text)


def _reply(records, phase, rnd, index, reply):
    role = reply.target_specialty
    key = f"{phase}.{role}.r{rnd.round_index}.{index}"
    records[key] = Passage(role=role, phase=phase, text=f"{reply.status} / {reply.answer}")


def current_sources(state: SharedMDDState | MDDTrace) -> dict[str, Passage]:
    records = {}
    for role, op in sorted(state.latest_opinions.items()):
        _signature(records, "current", role, op)
    for rnd in state.arbitration_rounds:
        for i, reply in enumerate(rnd.responses, 1):
            _reply(records, "current", rnd, i, reply)
    return records


def change_sources(state: SharedMDDState | MDDTrace, prior: dict[Specialty, SpecialistOpinion]) -> dict[str, Passage]:
    """按实际派发界定边界。来源问题的建议、未传达事件和其他科意见不作复议输入。"""
    records = {}
    roles = set()
    for rnd in state.arbitration_rounds:
        if rnd.round_source != "revision":
            continue
        queries = {q.query_id: q for q in rnd.dispatched_queries}
        for i, reply in enumerate(rnd.responses, 1):
            q = queries.pop(reply.query_id, None)
            role = reply.target_specialty
            if not q or q.target_specialty != role or role not in ("pulmonology", "rheumatology"):
                raise ValueError("复议回执不能对应到接收科")
            roles.add(role)
            context = json.loads(q.objective_context)
            if not isinstance(context, dict) or not {"结论", "答复"} <= context.keys():
                raise ValueError("缺少实际转交内容")
            records[f"event.{role}.r{rnd.round_index}.{i}"] = Passage(
                role=role, phase="event", text=f"{context['结论']} / {context['答复']}",
            )
            _reply(records, "after", rnd, i, reply)
        if queries:
            raise ValueError("复议派发缺少回执")
    if not roles <= prior.keys() or not roles <= state.latest_opinions.keys():
        raise ValueError("复议前后缺少对应科室的署名")
    for role in sorted(roles):
        _signature(records, "before", role, prior[role])
        _signature(records, "after", role, state.latest_opinions[role])
    for rnd in state.arbitration_rounds:
        if rnd.round_source == "chair":
            for i, reply in enumerate(rnd.responses, 1):
                if reply.target_specialty in roles:
                    _reply(records, "before", rnd, i, reply)
    return records
