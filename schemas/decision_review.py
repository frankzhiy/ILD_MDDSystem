"""同稿复审实验。仅在研究记录中保留初稿、可定位的核查和主持人回应。"""

from typing import Literal

from pydantic import BaseModel, Field

from schemas.deliberation import Text
from schemas.mdd_state import GatingDecision, GatingDraft


class Checkpoint(BaseModel, extra="forbid"):
    target: Text = Field(description="一处初稿编号 J、D序号或W序号")
    sources: list[Text] = Field(min_length=1, max_length=5, description="可回查的材料编号，不含目标本身")
    proposition: Text = Field(description="具体判断对象、范围和条件")
    appraisal: Text = Field(description="正反材料分别能说明什么，保留合理的判断或行动")
    test: Text = Field(description="足以区分两种解释或改变这一步的条件，待核实的仍写为假设")


class AttributionPoint(Checkpoint):
    status: Literal["overstated", "omitted", "supported", "unclear"]


class UpdatePoint(Checkpoint):
    status: Literal["overreach", "blocked", "stale", "supported", "unclear"]


class AttributionCheck(BaseModel, extra="forbid"):
    points: list[AttributionPoint] = Field(max_length=3)
    limits: Text


class UpdateCheck(BaseModel, extra="forbid"):
    points: list[UpdatePoint] = Field(max_length=4)
    limits: Text


class ReviewInput(BaseModel):
    draft: GatingDecision
    attribution: AttributionCheck | None = None
    update: UpdateCheck | None = None

    def points(self) -> dict[str, AttributionPoint | UpdatePoint]:
        return {
            f"{prefix}{i}": point
            for prefix, check in (("B", self.attribution), ("C", self.update)) if check
            for i, point in enumerate(check.points, 1)
        }


class Answer(BaseModel, extra="forbid"):
    point: Text
    outcome: Literal["retain", "revise", "open"]
    reason: Text = Field(description="对照真实依据，说明本次保留、修订或待定的判断与行动")


class FinalDraft(GatingDraft):
    answers: list[Answer] = Field(description="只回应本次核查编号，每项一次。没有核查项时填空列表。")


class DecisionReview(ReviewInput):
    answers: list[Answer]
    # 引用的材料按同一索引从实际会诊记录还原，供独立回读核对。
    sources: dict[str, str]
