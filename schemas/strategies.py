"""团队选择的实际工作与回执。患者事实、条件性分析和专科署名分别保存。"""

from typing import Literal, get_args

from pydantic import BaseModel, Field, model_validator

from schemas.mdd_state import NonBlank, QueryIntent, QueryResponse, TargetedQuery
from schemas.radiology_reading import CTView
from schemas.specialist_opinion import SpecialistOpinion, Specialty

Method = Literal["verify", "clarify", "hypothesize", "differentiate", "premise"]
METHODS: tuple[Method, ...] = get_args(Method)
Owner = Literal["chair", "radiology", "pulmonology", "rheumatology", "pathology"]


class Task(BaseModel, extra="forbid"):
    id: NonBlank
    issue_ids: list[NonBlank] = Field(min_length=1)
    method: Method
    owner: Owner
    subject: Literal["clinical", "pattern"] = Field(
        default="clinical", description="影像模式取舍用 pattern。病因、事实核实等用 clinical。"
    )
    sources: list[NonBlank] = Field(description="相关的已共享事实或观察编号。另查专科资料可留空。")
    question: NonBlank = Field(description="一句中立提问，每个可独立回答的核查目标各列一项。")
    purpose: NonBlank = Field(description="对当前临床决定的用途，仅主持人可见。")
    independent: bool = Field(default=False, description="由 chair 在无署名、无既有排序的新会话中重读共享观察。")
    withdraw: list[NonBlank] = Field(default_factory=list, description="本次暂时移除的依据编号，其余任务留空。")
    hypotheses: list[NonBlank] = Field(default_factory=list, description="需对照的解释名称，不含倾向、推断或预期答案。")
    intent: QueryIntent = "consult"
    required_ct_view: CTView | None = None
    quantitative_only: bool = False
    reassess_by: list[Literal["pulmonology", "rheumatology"]] = Field(
        default_factory=list,
        description="仅 method=verify 且 owner 为 radiology 或 pathology 时，可列出需接收核实结果的参会临床专科。鉴别等分析任务留空。",
    )


class Analysis(BaseModel, extra="forbid"):
    """只解释已有记录，不能增加患者的独立证据数。"""
    sources: list[NonBlank]
    cited_chunk_ids: list[NonBlank] = Field(default_factory=list)
    limits: list[NonBlank] = Field(default_factory=list)


class Reading(Analysis):
    pending_ids: list[NonBlank] = Field(default_factory=list)
    status: Literal["confirmed", "excluded", "pending", "not_recorded", "not_provided", "not_reviewed", "limited"]
    answer: NonBlank


class Clarification(Analysis):
    scope: NonBlank
    interpretation: NonBlank
    disagreement: NonBlank = Field(description="仍存在的分歧及影响，或误解如何消除。")


class Hypothesis(BaseModel, extra="forbid"):
    name: NonBlank
    explains: NonBlank
    sources: list[NonBlank] = Field(min_length=1)
    weakened_by: NonBlank


class Hypotheses(Analysis):
    course: NonBlank
    proposals: list[Hypothesis]


class Contrast(BaseModel, extra="forbid"):
    name: NonBlank
    support: list[NonBlank]
    against: list[NonBlank]
    assessment: NonBlank


class Differential(Analysis):
    contrasts: list[Contrast] = Field(min_length=2)
    common: list[NonBlank] = Field(description="多种解释均相容的事实编号。")
    distinction: NonBlank


class Recalculation(Analysis):
    ordering: NonBlank
    dependencies: NonBlank = Field(description="撤去前提后仍成立和不再成立的判断及其实际依赖。")
    action_conditions: NonBlank


AnalysisResult = Reading | Clarification | Hypotheses | Differential | Recalculation
RESULT_TYPES: dict[Method, type[Analysis]] = {
    "verify": Reading, "clarify": Clarification, "hypothesize": Hypotheses,
    "differentiate": Differential, "premise": Recalculation,
}


class RecipientInput(BaseModel, extra="forbid"):
    """同一接收者在本次合并调用中实际看到的问题与材料。"""
    query_ids: list[NonBlank] = Field(min_length=1)
    material_ids: list[NonBlank]
    material_digest: NonBlank


class Activity(BaseModel, extra="forbid"):
    """每个选中任务一条。派发问题和回应逐项对应，转交保留原回应，不另造事实。"""
    id: NonBlank
    state_version: int = Field(ge=1)
    task: Task
    material_ids: list[str] = Field(default_factory=list)
    material_digest: NonBlank
    queries: list[TargetedQuery] = Field(default_factory=list)
    responses: list[QueryResponse] = Field(default_factory=list)
    catalog_only: bool = False
    recipient_inputs: dict[Specialty, RecipientInput] = Field(default_factory=dict)
    prior_opinions: dict[Specialty, SpecialistOpinion] = Field(default_factory=dict)
    opinion_updates: dict[Specialty, SpecialistOpinion] = Field(default_factory=dict)
    observations: list[str] = Field(default_factory=list)
    retrievals: dict[Owner, list[int]] = Field(default_factory=dict)
    analysis: AnalysisResult | None = None
    limits: list[str] = Field(default_factory=list)
    reused_from: str | None = None

    @model_validator(mode="after")
    def _match(self):
        dispatched = {q.query_id: q.target_specialty for q in self.queries}
        if len(dispatched) != len(self.queries) or len(dispatched) != len(self.responses) or (
            dispatched != {r.query_id: r.target_specialty for r in self.responses}
        ):
            raise ValueError("实际派发须逐项对应本专科回执")
        if self.analysis is not None and not isinstance(self.analysis, RESULT_TYPES[self.task.method]):
            raise ValueError("重新分析结果与所选方法不符")
        if self.recipient_inputs.keys() != self.prior_opinions.keys():
            raise ValueError("实际接收者与批前署名不一致")
        if self.task.method == "verify" and self.task.owner != "chair":
            if self.analysis or not self.reused_from and (
                not self.queries or self.queries[0].target_specialty != self.task.owner
            ):
                raise ValueError("专科核实须有实际核查回执或明确的复用来源")
            if self.observations and (self.task.owner != "radiology" or self.reused_from or self.catalog_only):
                raise ValueError("只有实际调阅影像的核查才有新增观察")
            if set(self.retrievals) - set(self.prior_opinions):
                raise ValueError("只有接收者的实际检索能附在回执中")
        elif (self.queries or self.reused_from or self.prior_opinions or self.opinion_updates
              or self.observations or self.catalog_only or set(self.retrievals) - {self.task.owner}
              or not (self.analysis or self.limits)):
            raise ValueError("重新分析须有实际解释或材料限制")
        return self
