"""会诊使用的脱敏视觉观察。外部阅片器保留自己的单序列编号。"""

from typing import Literal, Self

from pydantic import ConfigDict, model_validator

from tools.ct_reader.cache import CTObservationRecord

GRID_MISMATCH = "序列转换后的空间坐标不一致，阅片器未能载入此序列。"


class VisualObservation(CTObservationRecord):
    """同一次会诊的编号、序列来源及请求归属。旧记录可能没有来源。"""

    model_config = ConfigDict(from_attributes=True)
    series_ref: str | None = None
    query_id: str | None = None
    usable: bool = True
    failure_code: Literal["grid_mismatch"] | None = None

    @model_validator(mode="after")
    def check_failed_probe(self) -> Self:
        if self.failure_code and (
            self.usable or self.kind != "probe" or not self.series_ref or self.text != GRID_MISMATCH
        ):
            raise ValueError("坐标冲突须作为已定位序列的无效追问保留")
        return self
