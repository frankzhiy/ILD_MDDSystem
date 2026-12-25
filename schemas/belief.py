"""只记录核查前的条件预期及按回执触发的局部重评，不给临床证据赋分。"""

from typing import Literal

from pydantic import BaseModel, Field, model_validator

from schemas.deliberation import Text
from schemas.process_review import Relation
from schemas.specialist_opinion import DifferentialCandidate, Specialty, SupportStrength


class Expected(BaseModel, extra="forbid"):
    """均为对核查前状态的条件性预期，不能当作回执的医学解读。"""

    strength: Literal["stable", "stronger", "weaker", "reassess"]
    relation: Literal["stable", "gain", "lose", "reassess"]
    action: Literal["unchanged", "proceed", "restrict", "redirect", "wait", "reassess"]
    path: Literal["unchanged", "reinforce", "weaken", "withdraw", "limit", "review"] = Field(
        description="只针对所引前提与该判断之间的一条联系，不能据此撤销整条原始记录或整个诊断。"
    )
    reason: Text = Field(description="预期变化的条件和界限，一句。")


class ForecastEdge(BaseModel, extra="forbid"):
    claim: Text
    premise: Text = Field(description="一项可核实的原判断前提，陈述核查的对象与方向。")
    linked_facts: list[Text] = Field(description="前提失效会直接影响的该候选所引事实编号，纯条件性前提可留空。")
    alternative: Text | None = Field(description="可比较的同层解释，无则 null。")
    prior_relation: Relation
    action: Text | None = Field(description="受影响的具体行动，同一行动使用相同的简短名称；无则 null。")
    confirmed: Expected
    excluded: Expected
    uncertain: Expected

    @model_validator(mode="after")
    def _scope(self):
        if not self.alternative and self.prior_relation != "unstated":
            raise ValueError("无比较对象时先后关系必须为 unstated")
        if len(set(self.linked_facts)) != len(self.linked_facts):
            raise ValueError("依赖的原依据不重复计入")
        if self.uncertain.path == "withdraw":
            raise ValueError("无法核实不能当作撤销依据，改用 limit 或 review")
        return self


class Prediction(BaseModel, extra="forbid"):
    query_id: Text
    binary: bool = Field(description="只有单一命题且确认和否定的方向清楚时填 true，数值、混合、开放式问题填 false。")
    edges: list[ForecastEdge]
    skip_reason: Text | None

    @model_validator(mode="after")
    def _coverage(self):
        if bool(self.edges) == bool(self.skip_reason):
            raise ValueError("只有未找到对应候选时填写跳过原因，不能同时给出依赖")
        if len({edge.claim for edge in self.edges}) != len(self.edges):
            raise ValueError("同一问题与候选只连一次，合并同一候选的相关条件")
        return self


class ForecastPlan(BaseModel, extra="forbid"):
    predictions: list[Prediction]


class ForecastRound(ForecastPlan):
    round_index: int = Field(ge=1)
    # 时点固定在发问前。候选编号只在本轮生效，传播后映射到全程版本号。
    candidates: dict[str, DifferentialCandidate]
    input_digest: Text
    plan_digest: Text


class BeliefUpdate(BaseModel, extra="forbid"):
    event: Text
    claim: Text
    role: Specialty
    target: Text
    premise: Text
    prior_strength: SupportStrength
    prior_relation: Relation
    alternative: Text | None
    action: Text | None
    answer_status: Text
    response_facts: list[str]
    branch: Literal["confirmed", "excluded", "uncertain", "review", "duplicate"]
    expected: Expected
    linked_facts: list[str]
    effect: Literal["unchanged", "reinforce", "weaken", "withdraw", "limit", "review", "duplicate"]
    route: bool
    remaining_support: list[str]
    remaining_opposition: list[str]
    signature_changed: bool = Field(description="该轮原科署名是否更新，不推断实际改判方向。")


class BeliefAudit(BaseModel, extra="forbid"):
    forecasts: list[ForecastRound]
    replies_digest: Text
    updates: list[BeliefUpdate]
    skipped: dict[str, Text]
    action_groups: dict[str, list[int]] = Field(description="每一具体行动对应 updates 的下标。")
    stop_reason: Text

    def impacted(self) -> set[tuple[str, str]]:
        return {(u.event, u.claim) for u in self.updates if u.route}

    def chair_input(self) -> dict:
        """仅有语义待核对的回执需要条件表。回执和判断按 event、claim 在 revision 中取回。"""
        conditions = {
            (f"r{rnd.round_index}.{p.query_id}", e.claim): e
            for rnd in self.forecasts for p in rnd.predictions for e in p.edges
        }
        return {
            "conditional_expectations": {
                f"u{i}": u.model_dump(mode="json") for i, u in enumerate(self.updates) if u.route
            },
            "only_if_review": {
                f"u{i}": {
                    branch: getattr(conditions[(u.event, u.role + "." + u.claim.rsplit(".", 1)[1])], branch).reason
                    for branch in ("confirmed", "excluded", "uncertain")
                }
                for i, u in enumerate(self.updates) if u.branch == "review"
            },
            "by_action": {a: [f"u{i}" for i in indexes] for a, indexes in self.action_groups.items()},
            "skipped": self.skipped,
            "stop_reason": self.stop_reason,
        }
