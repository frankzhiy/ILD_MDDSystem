"""人工损坏合成会诊的调用、回执和来源后，协议读回应拒绝跳过。"""

import pytest

from llm.checkpoint import checkpoint_calls
from mdd_orchestrator.meta_report import render_progress
from schemas.mdd_decision import MDDTrace
from schemas.metacognition import MetaBudget
from schemas.protocol import PROTOCOL
from tests.test_metacognition import run, task
from tests.test_mdd_orchestrator_workflow import _StubCTSession
from tools.ct_input import DicomSeriesInfo, SeriesParameters


def _read(trace, edit):
    row = trace.model_dump(mode="json")
    edit(row)
    # 同步两处指标，确保测到依据实际活动重建的校验。
    row["decision"]["metrics"] = row["metrics"]
    return MDDTrace.model_validate(row)


def _remove_call(row, label):
    metrics = row["metrics"]
    calls = metrics["llm_calls"]
    dropped = next(c for c in calls if c["label"] == label)
    calls.remove(dropped)
    metrics["total_llm_requests"] -= dropped["requests"]
    metrics["new_llm_requests"] -= dropped["requests"]
    metrics["total_llm_retries"] -= dropped["retries"]
    for field in ("input_tokens", "output_tokens", "reasoning_tokens"):
        metrics["total_" + field] -= dropped[field]


def _usual(queries, *, session=None, rounds=2):
    def ask(result, data, messages, info):
        if "dispatched_queries" in result and data["next_round"] == 1:
            result["dispatched_queries"] = queries
        return result

    result = run("usual", ask, ct=session, max_rounds=rounds)
    return MDDTrace.model_validate_json(result.model_dump_json())


@pytest.mark.parametrize("mode", ["usual", "base", "feedback", "compare", "full"])
def test_missing_actual_review_even_if_totals_match(mode):
    trace = run(mode)
    with pytest.raises(ValueError, match="调用次数"):
        _read(trace, lambda raw: _remove_call(raw, "rheumatology"))


@pytest.mark.parametrize("field", [
    "total_input_tokens", "total_output_tokens", "total_reasoning_tokens", "total_llm_retries",
    "total_llm_requests", "new_llm_requests", "arbitration_rounds_used", "ct_probes_pass1",
    "ct_probes_pass2", "unique_guidelines_cited", "conflicts_identified",
])
def test_mismatched_counters(field):
    def change(raw):
        raw["metrics"][field] += 1

    with pytest.raises(ValueError):
        _read(run(), change)


def test_usual_dispatch_requires_matching_calls_signatures_and_receipts():
    trace = _usual([dict(query_id="Q1", target_specialty="pulmonology", question="病历中有无相关暴露？")])
    assert len(trace.arbitration_rounds) == 2
    assert trace.metrics.recheck_calls_by_specialty == {"pulmonology": 1}
    assert trace.latest_opinions != trace.initial_opinions
    for label in ("pulmonology:recheck", "chair:evidence_merge", "chair:arbitration:R2"):
        with pytest.raises(ValueError, match="调用次数"):
            _read(trace, lambda raw: _remove_call(raw, label))
    for edit in (
        lambda r: r.update(responses=[]),
        lambda r: r.update(opinion_updates={}),
        lambda r: r.update(round_index=7),
        lambda r: r["responses"][0].update(target_specialty="rheumatology"),
        lambda r: r["responses"][0].update(supporting_fact_ids=["CT99"]),
        lambda r: r["opinion_updates"]["pulmonology"].update(specialty="pathology"),
    ):
        with pytest.raises(ValueError):
            _read(trace, lambda raw: edit(raw["arbitration_rounds"][0]))
    with pytest.raises(ValueError, match="专科复核"):
        _read(trace, lambda raw: raw["metrics"].update(recheck_calls_by_specialty={}))


def test_zero_usual_rounds_requires_resource_limit_and_still_runs_final():
    trace = _usual([], rounds=0)
    assert not trace.arbitration_rounds
    assert {c.label for c in trace.metrics.llm_calls} == {
        "pulmonology", "rheumatology", "chair:evidence_merge", "chair:meta_final",
    }
    with pytest.raises(ValueError, match="停止原因"):
        _read(trace, lambda raw: raw["metacognition"].update(stop_kind="normal"))
    assert "资源受限结束" in render_progress(trace) and "上限 0 轮" in render_progress(trace)
    with pytest.raises(ValueError, match="仲裁轮次"):
        _read(trace, lambda raw: raw["metacognition"].update(usual_rounds=None))


@pytest.mark.parametrize("actual", [False, True])
def test_catalog_limit_alone_does_not_count_as_rereading(actual):
    ct = _StubCTSession()
    ct._series = DicomSeriesInfo(
        **ct.series_info.model_dump(),
        parameters=SeriesParameters(
            uid="1.2.3.9", number="9", manufacturer="GE", model="CT", plane="轴位",
            frames=400, thickness_mm=1.0, pixel_spacing_mm=(0.7, 0.7), spacing_tag_mm=1.0,
            spacing_mm=1.0, spacing_source="位置", kernel="LUNG", kernel_type="肺核",
            window_center=-600, window_width=1500, acquisition="吸气、仰卧",
        ),
    )
    questions = [dict(query_id="EXP", target_specialty="radiology", question="呼气相有无空气潴留？",
                      required_ct_view="呼气相")]
    if actual:
        questions.append(dict(query_id="Q1", target_specialty="radiology", question="有无小叶中心结节？"))
    trace = _usual(questions, session=ct)
    assert len(trace.arbitration_rounds) == 2  # 目录答复也须交回主持人
    labels = [c.label for c in trace.metrics.llm_calls]
    assert labels.count("radiology:reading_sheet") == 1 and labels[-1] == "radiology:reading_sheet"
    assert labels.count("radiology:recheck") == int(actual)
    with pytest.raises(ValueError, match="目录缺图"):
        _read(trace, lambda raw: raw["arbitration_rounds"][0]["responses"][0].update(
            status="confirmed", supporting_fact_ids=["CT1"]
        ))
    if actual:
        with pytest.raises(ValueError, match="追问上限"):
            _read(trace, lambda raw: raw["metacognition"].update(max_ct_probes=0))
        with pytest.raises(ValueError, match="未绑定"):
            _read(trace, lambda raw: raw["raw_ct_observations"][-1].update(query_id="EXP"))


def test_followup_cannot_be_retroactively_used_as_initial_evidence():
    trace = _usual([dict(query_id="Q1", target_specialty="radiology",
                         question="有无小叶中心结节？", context_fact_ids=["S1"])], session=_StubCTSession())
    followup = trace.raw_ct_observations[-1]
    assert followup.query_id == "Q1"
    with pytest.raises(ValueError, match="当时可见"):
        _read(trace, lambda raw: raw["initial_opinions"]["radiology"]["objective_findings"][0].update(
            supporting_fact_ids=[followup.obs_id]
        ))
    with pytest.raises(ValueError, match="radiology_reading_initial"):
        _read(trace, lambda raw: raw.update(radiology_reading_initial=raw["radiology_reading_latest"]))
    with pytest.raises(ValueError, match="影像核查背景"):
        _read(trace, lambda raw: raw["arbitration_rounds"][0]["dispatched_queries"][0].update(
            objective_context="加入未共享的推断"
        ))
    with pytest.raises(ValueError, match="实际检索"):
        _read(trace, lambda raw: raw["arbitration_rounds"][0]["responses"][0].update(
            cited_chunk_ids=["未检索的指南"]
        ))


@pytest.mark.parametrize("label,origin,restored", [
    ("independent:review:1", "base", False), ("chair:synthesis:1", "usual", False),
    ("pulmonology", "feedback", True), ("chair:choice:1:0", "compare", False),
    ("radiology:reading_sheet", "feedback", False),
])
def test_shared_call_requires_valid_source_and_scope(label, origin, restored):
    trace = (
        _usual([dict(query_id="Q1", target_specialty="radiology", question="有无小叶中心结节？")],
               session=_StubCTSession())
        if label == "radiology:reading_sheet" else run()
    )

    def change(raw):
        raw["pair_id"] = raw["decision"]["pair_id"] = "a" * 32
        call = next(c for c in reversed(raw["metrics"]["llm_calls"]) if c["label"] == label)
        call.update(shared_from=origin, restored=restored)
        raw["metrics"]["new_llm_requests"] -= call["requests"]

    with pytest.raises(ValueError, match="跨组复用"):
        _read(trace, change)


def test_missing_dependent_reassessment_and_unconfirmed_phase():
    trace = _usual([dict(query_id="Q1", target_specialty="radiology", question="有无小叶中心结节？")],
                   session=_StubCTSession())
    with pytest.raises(ValueError, match="未收到核实答复"):
        _read(trace, lambda raw: raw["arbitration_rounds"][0]["dispatched_queries"][0].update(
            reassess_by=["pulmonology"]
        ))
    with pytest.raises(ValueError, match="无法确认所需时相"):
        _read(trace, lambda raw: raw["arbitration_rounds"][0]["dispatched_queries"][0].update(
            required_ct_view="呼气相"
        ))


def test_unlimited_usual_still_requires_an_explicit_last_round():
    trace = _usual([dict(query_id="Q1", target_specialty="pulmonology", question="有无暴露？")], rounds=None)
    assert trace.metacognition.usual_rounds is None
    assert "常规仲裁 2 轮，不设上限" in render_progress(trace)
    assert "主持人主动结束" in render_progress(trace)

    def truncate(row):
        row["arbitration_rounds"].pop()
        row["metacognition"]["usual_retrieval_counts"].pop()
        row["metrics"]["arbitration_rounds_used"] -= 1
        _remove_call(row, "chair:arbitration:R2")

    with pytest.raises(ValueError, match="缺少逐轮检索"):
        _read(trace, lambda row: row["metacognition"]["usual_retrieval_counts"].pop())
    with pytest.raises(ValueError, match="仲裁停止时点"):
        _read(trace, truncate)


def test_unlimited_batches_and_reselections_require_complete_record():
    # 退回四种不同的越权核查，再先后补入多项未解的资料限制。
    invalid = iter(["取材部位", "取材方式", "标本条件", "报告日期"])

    def choose(result, data, messages, info):
        if "reviewed_stage" in result:
            result["limits"] += [f"第 {n} 项记录的时间待核对" for n in range(1, data["version"])]
        if "selected" in result:
            assert data["remaining_batches"] is None
            version = data["state"]["version"]
            if detail := next(invalid, None):
                result.update(selected=[task(owner="pathology", question=f"{detail}是否已记录？")], stop_reason="")
            elif version <= 13:
                result.update(revision=f"补记第 {version} 项记录的时间限制", stop_reason="")
        return result

    trace = run("base", choose)
    audit = trace.metacognition
    assert trace.protocol == trace.decision.protocol == trace.metrics.protocol == PROTOCOL
    assert audit.budget.max_batches is audit.budget.max_reselect is audit.budget.max_model_requests is None
    assert audit.max_ct_probes is None
    assert len(audit.states) == 14 and len(audit.choices[0].rejected_proposals) == 4
    assert audit.stop_kind == "normal"
    html = render_progress(trace)
    assert "行动 13 批，不设上限" in html and "无效提议重选共 4 次" in html
    assert "主持人主动结束" in html and "上限 None" not in html
    for field, cap in (("max_batches", 12), ("max_reselect", 3), ("max_reselect", 0)):
        with pytest.raises(ValueError, match="团队版本|重选次数"):
            _read(trace, lambda raw: raw["metacognition"]["budget"].update({field: cap}))
    with pytest.raises(ValueError, match="调用次数"):
        _read(trace, lambda raw: _remove_call(raw, "chair:choice:1:3"))


def test_resource_limit_requires_exhausted_budget_and_real_ct_counts():
    def stop(result, data, messages, info):
        if "selected" in result:
            result.update(resource_limited=True)
        return result

    trace = run("full", stop, ct=_StubCTSession(), max_ct_probes=0,
                budget=MetaBudget(max_batches=0, max_reselect=0))
    html = render_progress(trace)
    assert "资源受限结束" in html and "行动 0 批，上限 0 批" in html
    assert "每个决策点上限 0 次" in html and "初评固定观察 9 次" in html
    assert "单次复核上限 0 次" in html
    with pytest.raises(ValueError, match="行动额度"):
        _read(trace, lambda raw: raw["metacognition"]["budget"].update(max_batches=None))

    def drop_probe(row):
        row["raw_ct_observations"].pop()
        row["metrics"]["ct_probes_pass1"] -= 1
        row["metacognition"]["max_ct_probes"] = None

    with pytest.raises(ValueError, match="固定"):
        _read(trace, drop_probe)


def test_request_limit_is_per_call_including_restored_steps(tmp_path):
    def execute():
        with checkpoint_calls(tmp_path, mode="full"):
            return run(budget=MetaBudget(max_model_requests=1))

    first, restored = execute(), execute()
    assert all(c.requests == 1 for c in first.metrics.llm_calls)
    assert restored.metrics.new_llm_requests == 0 and restored.metrics.total_llm_requests > 1
    assert "单次模型调用最多使用 1 步，上限 1 步" in render_progress(restored)

    def inflate(row):
        row["metrics"]["llm_calls"][0]["requests"] += 1
        row["metrics"]["total_llm_requests"] += 1

    with pytest.raises(ValueError, match="请求步数超限"):
        _read(restored, inflate)
    with pytest.raises(ValueError, match="生效的模型配置"):
        _read(restored, lambda raw: raw["metacognition"]["budget"].update(max_model_requests=None))
