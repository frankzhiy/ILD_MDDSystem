"""把已校验的开发集 A 组 Trace 投影到常规讨论结束处。终判仅核对分组标记。"""

from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path

from pydantic import TypeAdapter

from mdd_orchestrator.belief import forecast_queries
from mdd_orchestrator.inspect_discussion import project
from mdd_orchestrator.workflow import PairedRun
from schemas.case_views import CaseViews
from schemas.ct_observation import VisualObservation
from schemas.radiology_reading import HRCTReadingRecord
from tools.ct_input import DicomSeriesInfo, research_series
from tools.ct_metadata import describe_ct_views
from tools.ragflow.retrieve import RetrievalResult


def prior_retrievals(raw: dict) -> dict[str, list[RetrievalResult]]:
    """主持人检索按时间追加。无法无歧义确定截断位置时拒绝重放。"""
    calls = [m for m in raw["metrics"]["llm_calls"] if m["label"].startswith("chair:")]
    rounds = raw["arbitration_rounds"]
    expected = [f"chair:arbitration:R{r['round_index']}" for r in rounds]
    if [m["label"] for m in calls] != [*expected, "chair:evidence_merge", "chair:evidence_gating"]:
        raise ValueError("主持人调用时序不明")
    traces = dict(raw["retrieval_traces_by_role"])
    chair = traces.get("chair", [])
    counts = [m["tool_calls"] for m in calls]
    if any(n < 0 for n in counts) or sum(counts) != len(chair) or counts[-2]:
        raise ValueError("无法确定合并前的检索边界")
    if set(traces) - {"chair", *raw["metrics"]["active_specialties"]}:
        raise ValueError("检索来源不明确")
    traces["chair"] = chair[: sum(counts[: len(rounds)])]
    return TypeAdapter(dict[str, list[RetrievalResult]]).validate_python(traces)


def prepare(pair: PairedRun, row: dict) -> CaseViews:
    """仅加载一份独立 A 讨论。模型一律使用相同占位符，配对编号另存。"""
    if pair.branches:
        raise ValueError("配对已载入讨论")
    data = Path(row["path"]).read_bytes()
    if sha256(data).hexdigest() != row["sha256"]:
        raise ValueError("讨论记录已变化")
    raw = json.loads(data)
    shared = project(raw)
    views = CaseViews.model_validate(raw["case_views"])
    if views.radiology_view.hrct_dicom_path or not shared.has_hrct:
        raise ValueError("此重放只接受已去路径的有图讨论")
    series = research_series(DicomSeriesInfo.model_validate(raw["ct_series"]))
    observations = TypeAdapter(list[VisualObservation]).validate_python(raw["raw_ct_observations"])
    readings = [
        HRCTReadingRecord.model_validate(raw[f"radiology_reading_{v}"]) for v in ("initial", "latest")
    ]
    if any(r.scan_info.case_id != shared.case_id for r in readings):
        raise ValueError("阅片表不匹配")
    shared.base_anchors = views.radiology_view.base_anchors
    shared.ct_availability = describe_ct_views(series, observations)
    if shared.ct_quant and shared.ct_quant.series:
        shared.ct_quant.series = research_series(shared.ct_quant.series)
    original = shared.case_id
    views.case_id = shared.case_id = "replay"
    for reading in readings:
        reading.scan_info.case_id = views.case_id
    for opinions in (
        shared.initial_opinions,
        shared.latest_opinions,
        *(r.opinion_updates for r in shared.arbitration_rounds),
    ):
        for opinion in opinions.values():
            if opinion.case_id != original:
                raise ValueError("署名不匹配")
            opinion.case_id = views.case_id
    if original in shared.model_dump_json() or original in views.model_dump_json():
        raise ValueError("自由文本内存在疑似编号，需核对")
    # 如需回放第十一版 C，只恢复各轮派发前可见的判断。历史答复、后续署名和裁决均不可见。
    opinions = dict(shared.initial_opinions)
    for rnd in shared.arbitration_rounds:
        batch = forecast_queries(rnd)
        if batch:
            snapshot = type(shared)(
                case_id=shared.case_id, current_round=rnd.round_index - 1,
                latest_opinions=deepcopy(opinions), pending_facts=dict(shared.pending_facts),
            )
            pair.before_queries.append((snapshot, deepcopy(batch)))
        opinions.update(rnd.opinion_updates)
    metrics = raw["metrics"]
    pair.remember(
        "discussion",
        {
            "case_views": views,
            "shared_state": shared,
            "replayed_from": row["sha256"],
            "discussion_opinions": deepcopy(shared.latest_opinions),
            "radiology_reading_initial": readings[0],
            "radiology_reading_latest": readings[1],
            "ct_series": series,
            "ct_quant": shared.ct_quant,
            "raw_ct_observations": observations,
            "retrieval_traces_by_role": prior_retrievals(raw),
            "recheck_calls_by_specialty": metrics["recheck_calls_by_specialty"],
            "ct_probes_pass1": metrics["ct_probes_pass1"],
            "ct_probes_pass2": metrics["ct_probes_pass2"],
        },
        [],
    )
    return views
