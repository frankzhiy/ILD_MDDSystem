"""会诊使用的脱敏视觉观察。外部阅片器保留自己的单序列编号。"""

from pydantic import ConfigDict

from tools.ct_reader.cache import CTObservationRecord


class VisualObservation(CTObservationRecord):
    """同一次会诊的编号、序列来源及请求归属。旧记录可能没有来源。"""

    model_config = ConfigDict(from_attributes=True)
    series_ref: str | None = None
    query_id: str | None = None
    usable: bool = True
