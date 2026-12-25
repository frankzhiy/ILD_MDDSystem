"""会诊使用的脱敏视觉观察。外部阅片器保留自己的单序列编号。"""

from typing import Literal, Self

from pydantic import ConfigDict, Field, model_validator

from tools.ct_reader.cache import CTObservationRecord

GRID_MISMATCH = "序列转换后的空间坐标不一致，阅片器未能载入此序列。"


class VisualObservation(CTObservationRecord):
    """同一次会诊的编号、序列来源及请求归属。"""

    model_config = ConfigDict(from_attributes=True)
    series_ref: str | None = None
    query_id: str | None = None
    usable: bool = True
    failure_code: Literal["grid_mismatch"] | None = None
    reused_fixed_tasks: list[str] = Field(
        default_factory=list,
        exclude_if=lambda v: not v,
        description="因同一辅助序列载入失败而共用该失败编号的后续固定任务。",
    )

    @model_validator(mode="after")
    def check_failed_probe(self) -> Self:
        if self.reused_fixed_tasks and (self.failure_code != "grid_mismatch" or self.query_id):
            raise ValueError("只有初评辅助序列载入失败的记录能登记复用的固定任务")
        if self.failure_code and (
            self.usable or self.kind != "probe" or not self.series_ref or self.text != GRID_MISMATCH
        ):
            raise ValueError("坐标冲突须作为已定位序列的无效追问保留")
        return self
