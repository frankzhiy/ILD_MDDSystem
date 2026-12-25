"""团队证据来源和判断更新的研究记录。"""

from typing import Annotated, Literal

from pydantic import BaseModel, Field, StringConstraints

from schemas.specialist_opinion import Specialty

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
ClinicalRole = Literal["pulmonology", "rheumatology"]


class Statement(BaseModel):
    role: Specialty
    kind: Literal["finding", "candidate", "answer", "measurement"]
    text: Text
    facts: list[str]
    opposing: list[str] = Field(default_factory=list)
    qualifications: list[str] = Field(default_factory=list)
    candidate: str | None = None
    status: str | None = None
    # 相同原答复只计一次。保留转述者对它的不同解释。
    origin: str | None = None


class EvidenceMap(BaseModel):
    statements: dict[str, Statement]
    by_fact: dict[str, list[str]]
    by_answer: dict[str, list[str]]


class Reinterpretation(BaseModel):
    source: Text
    fact: Text
    reason: Text = Field(description="该事实原来削弱哪一判断？为何另有独立依据支持当前解释？")


class StatedPosition(BaseModel, extra="forbid"):
    candidate_id: Text = Field(description="同一命题中作出明确表态的末次候选编号。")
    stance: Literal["preferred", "raised", "lowered"] = Field(description="明确首选、上调或下调。")
    quote: Text = Field(min_length=2, description="同一科末次候选、摘要或实际回复中能直接核实该表态的连续原话。")


class ClaimScope(BaseModel, extra="forbid"):
    candidate_id: Text
    level: Literal["pattern", "family", "cause", "episode", "triage", "other"]
    target: Text = Field(description="单一对象与适用条件，不扩大推断范围。")
    stance: Literal["mentioned", "preferred", "raised", "lowered"]
    passage: Text = Field(description="本科实际支持这项表态的原句编号。")


class SignedClaims(BaseModel, extra="forbid"):
    claims: list[ClaimScope] = Field(min_length=1)


class LocatedClaim(ClaimScope):
    quote: Text


class LinkedEvidence(BaseModel, extra="forbid"):
    links: list[Text] = Field(min_length=1, description="选择实际依据，使用可选列表中的完整 事实@陈述 编号。")
    reinterpretations: list[Reinterpretation] = Field(default_factory=list)
    reservations: list[Text] = Field(description="实际限制判断或提供反证的条目号。")
    interpretation: Text = Field(description="各来源支持到什么层次，哪些属于主持人的推断，保留哪些限制。")


class EvidenceSelection(LinkedEvidence):
    proposition: Text = Field(description="这条结论归属到哪一项具体主张，写清层次和必要限定，不把多个判断捆在一起。")
    same_claim: list[Text] = Field(
        description="在末次署名候选中明确列出同一层次、同一病因或表型的 d 条目号。可以为空。仅提供依据、上位概念或相容模式不算。"
    )
    positions: list[StatedPosition] = Field(description="能直接核实的首选或升降。仅列为候选时为空列表。")


class ScopeSelection(LinkedEvidence):
    proposition: Text = Field(description="要求核对署名的一项具体主张，保留适用条件。")
    scope_ids: list[Text] = Field(description="只选同一层次、同一对象、当下仍成立的表态编号。可以为空。")


class Attribution(BaseModel):
    scope_ids: list[Text] | None = None
    # None 表示旧版没有询问；空列表表示已核对但没有同层次署名。
    same_claim: list[Text] | None = None
    proposition: Text | None = None
    positions: list[StatedPosition] = Field(default_factory=list)
    sources: list[Text] = Field(min_length=1)
    links: list[Text] = Field(default_factory=list)
    reinterpretations: list[Reinterpretation] = Field(default_factory=list)
    reservations: list[Text]
    interpretation: Text


class IntegrationAudit(BaseModel):
    scopes: dict[str, LocatedClaim] = Field(default_factory=dict)
    evidence: EvidenceMap
    merge: list[Attribution]
    decision: list[Attribution]


class Event(BaseModel):
    kind: Literal["reply", "conflict", "gap", "pending"]
    content: Text
    role: Specialty | None = None
    status: str | None = None
    facts: list[str] = Field(default_factory=list)
    question: str | None = None
    query_id: str | None = None
    requested: list[ClinicalRole] = Field(default_factory=list)
    delivered: list[ClinicalRole] = Field(default_factory=list)
    feedback: dict[ClinicalRole, str] = Field(default_factory=dict)
    eligible: list[ClinicalRole] = Field(default_factory=list)


class Dependency(BaseModel):
    event: Text
    claim: Text = Field(description="受影响的原判断编号。")
    effect: Literal["strengthen", "weaken", "restrict", "challenge", "unresolved"]
    reason: Text = Field(description="原判断依赖什么，新材料怎样改变前提，尚存哪些疑点。")
    action: Literal["reassess", "integrate", "await"]
    consequence: Text = Field(description="不同答复可能改变的具体判断或行动，或为何现有条件下应停止追问。")


class RevisionPlan(BaseModel):
    dependencies: list[Dependency]
    unchanged: list[Text] = Field(description="没有实质影响或已经充分处理的事件编号。")
    stop_reason: Text = Field(description="选择这些复议或结束讨论的理由，区分可立即决定与需外部资料的事项。")


class Disposition(BaseModel):
    event: Text
    claim: Text
    change: Literal["maintain", "qualify", "revise", "withdraw", "defer"] = Field(
        description="仅针对所引 claim。仅行动需等候时不据此暂缓原判断。"
    )
    reason: Text
    action: Text = Field(description="可推进的决定与仍受限制的行动，分别说明条件。")


class Comparison(BaseModel, extra="forbid"):
    outcome: Literal["retain", "revise", "open"]
    reason: Text


class ActualShift(BaseModel, extra="forbid"):
    strength: Literal["stable", "stronger", "weaker", "unknown"]
    relation: Literal["stable", "gain", "lose", "unknown"]
    action: Literal["unchanged", "proceed", "restrict", "redirect", "wait"]


class TrackedDisposition(Disposition):
    shift: ActualShift


class RecordedDisposition(TrackedDisposition):
    deviations: list[str]


class PremiseConcern(BaseModel, extra="forbid"):
    statement: Text = Field(description="逐字摘录复议答复中需要核对的连续短句。")
    source: Text = Field(description="逐字摘录同一问题原答复或所引病历中的相关连续原文。")
    reason: Text = Field(description="指出前提与推断之间的具体缺口，不代替主持人作结论。")


class PremiseCheck(BaseModel, extra="forbid"):
    query_id: Text
    concern: PremiseConcern | None = Field(description="仅列最影响判断的一项疑点，无实质问题填 null。")


class PremiseChecks(BaseModel):
    checks: list[PremiseCheck]


Assessment = Literal["supported", "limited", "uncertain"]
ActionEffect = Literal["unchanged", "proceed", "restrict", "redirect", "wait"]


class PremiseResolution(BaseModel, extra="forbid"):
    review_id: Text = Field(description="有疑点的复议问题编号。")
    finding: Assessment = Field(description="所引局部材料本身能否支持复议原话中的那一步推断。")
    # 早期记录只有未区分范围的一次判定。
    overall: Assessment | None = None
    action_effect: ActionEffect | None = None
    impact: Text = Field(description="根据原文说明判定和对本次决定的实际影响。")


class ScopedResolution(PremiseResolution):
    overall: Assessment = Field(description="结合独立依据后，复议涉及的完整判断是否成立。")
    action_effect: ActionEffect = Field(description="本项核对对既有行动的实际影响。")


class WithdrawalTest(BaseModel, extra="forbid"):
    review_id: Text
    target: Text = Field(description="被核对的具体推断及限定词。")
    residual: Literal["sufficient", "insufficient", "unclear"]
    grounds: list[Text] = Field(description="撤去争议依据后，能单独支撑同一推断的观察编号。无则空。")
    implication: Text = Field(description="还可支持到什么范围，什么条件不能沿用。")


class Forecast(BaseModel, extra="forbid"):
    question: Text
    observations: list[Text] = Field(min_length=1)
    favor_one: Text
    favor_other: Text
    inconclusive: Text


class FreshReview(BaseModel, extra="forbid"):
    withdrawals: list[WithdrawalTest]
    forecast: Forecast | None
    limits: Text = Field(description="现在无法解决的具体问题，或为何不需要新的分流。")


class ResultBranch(BaseModel, extra="forbid"):
    condition: Text
    consequence: Text


class ConditionalImpact(BaseModel, extra="forbid"):
    first: ResultBranch
    alternative: ResultBranch
    boundary: Text = Field(description="不能据此作出的判断，或结果不确定时仍需满足的条件。")

    def describe(self) -> str:
        return "。".join(s.rstrip("。") for s in (
            f"若{self.first.condition}，{self.first.consequence}",
            f"若{self.alternative.condition}，{self.alternative.consequence}",
            self.boundary,
        )) + "。"


class ImpactAudit(BaseModel):
    # 与最终 recommended_workups 逐项对应，None 表示普通文本。
    branches: list[ConditionalImpact | None]
    no_fork_reason: Text | None = None


class RevisionAudit(BaseModel):
    fresh_review: FreshReview | None = None
    impact_audit: ImpactAudit | None = None
    events: dict[str, Event]
    claims: dict[str, str]
    plan: RevisionPlan
    dispatched: dict[str, list[str]] = Field(default_factory=dict)
    checks: list[PremiseCheck] = Field(default_factory=list)
    merge_resolutions: list[PremiseResolution] = Field(default_factory=list)
    decision_resolutions: list[PremiseResolution] = Field(default_factory=list)
    merge: list[RecordedDisposition | Disposition] = Field(default_factory=list)
    decision: list[RecordedDisposition | Disposition] = Field(default_factory=list)
