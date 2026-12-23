"""将单序列视觉调用关联到本次会诊的图像、问题及观察编号。"""

from collections.abc import Sequence
import re

from pydantic_ai import ModelRetry

from schemas.ct_observation import VisualObservation
from tools.ct_input import CTStudySession, DicomSeriesInfo
from tools.ct_metadata import record_visual_geometry
from tools.ct_reader.cache import CTObservationRecord

_REFUSAL = re.compile(
    r"\b(?:i (?:can(?:not|'t) answer|am unable to answer)|"
    r"non-imaging request|please provide a ct|does not include sufficient chest anatomy)\b",
    re.IGNORECASE,
)


def source_ref(session, requested: str | None = None) -> str:
    info = session.series_info
    current = info.parameters.reference if isinstance(info, DicomSeriesInfo) else "single"
    if not requested or requested == current:
        return current
    if isinstance(session, CTStudySession) and requested in {
        item.reference for item in info.alternatives
    }:
        return requested
    raise ModelRetry("请选择本次可调阅目录中的序列代号。")


def observe(
    session,
    history: Sequence[CTObservationRecord],
    question: str,
    *,
    series_ref: str | None = None,
    query_id: str | None = None,
    overview: bool = False,
) -> VisualObservation:
    """相同序列、相同问题沿用原编号。不同序列的底层编号可能相同。"""
    ref = source_ref(session, series_ref)
    kind = "overview" if overview else "probe"
    for previous in history:
        if (
            previous.kind == kind
            and (getattr(previous, "series_ref", None) or source_ref(session)) == ref
            and previous.prompt.strip() == question.strip()
        ):
            return VisualObservation.model_validate(previous)
    reader = session.reader(ref) if isinstance(session, CTStudySession) else session
    raw = reader.read_overview(prompt=question) if overview else reader.ask(question)
    record = record_visual_geometry(raw)
    return VisualObservation(
        **record.model_dump(exclude={"obs_id", "query_id", "series_ref", "usable"}),
        obs_id=f"CT{max((int(r.obs_id[2:]) for r in history), default=0) + 1}",
        series_ref=ref,
        query_id=query_id,
        usable=bool(raw.text.strip()) and not _REFUSAL.search(raw.text),
    )
