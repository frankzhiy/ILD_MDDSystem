"""将单序列视觉调用关联到本次会诊的图像、问题及观察编号。"""

from collections.abc import Sequence

from pydantic_ai import ModelRetry

from schemas.ct_observation import GRID_MISMATCH, VisualObservation
from tools.ct_input import CTStudySession, DicomSeriesInfo
from tools.ct_metadata import is_usable_observation, record_visual_geometry
from tools.ct_reader.cache import CTObservationRecord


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
            getattr(previous, "failure_code", None) == "grid_mismatch"
            and previous.series_ref == ref and not overview
        ):
            # 同一套图像无法载入。返回原失败编号，不虚构一次新观察。
            return VisualObservation.model_validate(previous)
        if (
            previous.kind == kind
            and (getattr(previous, "series_ref", None) or source_ref(session)) == ref
            and previous.prompt.strip() == question.strip()
        ):
            return VisualObservation.model_validate(previous).model_copy(
                update={"usable": is_usable_observation(previous)}
            )
    obs_id = f"CT{max((int(r.obs_id[2:]) for r in history), default=0) + 1}"
    reader = session.reader(ref) if isinstance(session, CTStudySession) else session
    try:
        raw = reader.read_overview(prompt=question) if overview else reader.ask(question)
    except ValueError as exc:
        # 只隔离已完成有效主阅片之后的补充序列输入冲突。主阅片及其他故障仍中止。
        if (
            overview or not isinstance(session, CTStudySession) or ref == source_ref(session)
            or str(exc) != "NIfTI qform and sform encode different spatial grids"
            or not any(
                r.kind == "overview" and getattr(r, "series_ref", None) == source_ref(session)
                and is_usable_observation(r) for r in history
            )
        ):
            raise
        from mlx_reason_ct.errors import InvalidInputError

        if not isinstance(exc, InvalidInputError):
            raise
        session.release_reader()
        return VisualObservation(
            obs_id=obs_id, kind=kind, prompt=question, text=GRID_MISMATCH,
            query_id=query_id, series_ref=ref, usable=False, failure_code="grid_mismatch",
        )
    record = record_visual_geometry(raw)
    return VisualObservation(
        **record.model_dump(exclude={"obs_id", "query_id", "series_ref", "usable"}),
        obs_id=obs_id,
        series_ref=ref,
        query_id=query_id,
        usable=is_usable_observation(raw),
    )
