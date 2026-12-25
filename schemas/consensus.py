"""第十一版 B。分开保存实际送审视图、来源索引和主持人暂定判断。"""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field, model_validator

from schemas.case_views import BaseAnchors
from schemas.deliberation import Text
from schemas.specialist_opinion import Specialty


class EvidenceProjection(BaseModel, extra="forbid"):
    anchors: BaseAnchors
    observations: dict[str, Text]
    options: list[Text]


class SourceUse(BaseModel, extra="forbid"):
    """只供审计。条目号回指 integration.evidence，不向首次综合公开。"""

    facts: list[Text] = Field(min_length=1)
    references: list[Text] = Field(min_length=1)
    supporting: list[Text]
    opposing: list[Text]
    unique_to: Specialty | None


class EvidenceFirst(BaseModel, extra="forbid"):
    position: Literal["preferred", "unranked", "insufficient"]
    leading: str | None = Field(description="仅在有暂定首选时写入该病因，其余留空。")
    alternative: str | None = Field(description="存在有依据的同层竞争解释时写入，不虚构对手。")
    basis: list[Text] = Field(min_length=1, description="支持本次取舍或说明为何无法区分的观察编号。")
    counterevidence: list[Text] = Field(description="真实的相反或限制性观察编号，无则留空。")
    reason: Text = Field(description="简述哪项观察具有鉴别力、反证与局限，或不能区分的理由。")

    @model_validator(mode="after")
    def _placement(self):
        if (self.position == "preferred") != bool(self.leading and self.leading.strip()):
            raise ValueError("只有 preferred 必须填写 leading，其余请留空。")
        if self.leading and self.alternative and self.leading.strip() == self.alternative.strip():
            raise ValueError("首选与竞争解释不能相同。")
        return self


class ConsensusAudit(BaseModel, extra="forbid"):
    projection: EvidenceProjection
    sources: dict[str, SourceUse]
    unprojected: dict[str, Text] = Field(default_factory=dict)
    preliminary: EvidenceFirst | None = None
    skipped: Text | None = None

    @model_validator(mode="after")
    def _references(self):
        if self.sources.keys() != self.projection.observations.keys():
            raise ValueError("送审观察与来源编号不对应")
        if bool(self.sources) != bool(self.preliminary) or bool(self.skipped) == bool(self.sources):
            raise ValueError("有观察时须记录暂定判断，无观察时只记录跳过原因")
        if self.preliminary:
            refs = self.preliminary.basis + self.preliminary.counterevidence
            if set(refs) - self.sources.keys():
                raise ValueError("引用只能来自本次送审 observations 的编号")
        return self

    def chair_input(self) -> dict:
        """恢复临床原始编号，绝不将匿名编号变成新的独立事实。"""
        if not self.preliminary:
            return {"skipped": self.skipped}
        data = self.preliminary.model_dump()
        for field in ("basis", "counterevidence"):
            data[field] = list(dict.fromkeys(fid for key in data[field] for fid in self.sources[key].facts))
        data["reason"] = re.sub(
            r"obs[0-9]+",
            lambda m: "、".join(self.sources[m[0]].facts) if m[0] in self.sources else m[0],
            data["reason"],
        )
        return data
