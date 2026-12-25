"""会诊入口、合成队列、模型客户端边界、断点、发布与登记。"""

import csv
import json

from pydantic import BaseModel
from pydantic_ai import Agent, UsageLimitExceeded
from pydantic_ai.messages import ModelResponse, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import FunctionModel
import pytest

from llm.checkpoint import checkpoint_calls, shared_calls
from llm.client import capture_llm_usage, run_agent_sync
from mdd_orchestrator import batch, cli, meta_run, workflow
from mdd_orchestrator.reporter import read_published_trace
from schemas.metacognition import MetaBudget
from schemas.protocol import GROUPS, PROTOCOL, SHARED_CALLS
from tests.meta_fixtures import models
from tests.test_mdd_orchestrator_workflow import _make_views, _role_configs, _StubCTSession, _StubRetriever


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    cases = tmp_path / "cases"
    cases.mkdir()
    for case_id in ("03", "04"):
        view = _make_views(has_hrct=False).model_copy(update={"case_id": case_id})
        (cases / f"{case_id}.json").write_text(view.model_dump_json())
    (tmp_path / "cohort.csv").write_text("case_id,source_file\n03,03.json\n04,04.json\n")
    monkeypatch.setattr(cli, "_REPO_ROOT", tmp_path)
    monkeypatch.setattr(cli, "_DEFAULT_CASES_DIR", cases)
    monkeypatch.setattr(cli, "_DEFAULT_IMAGES_DIR", tmp_path / "images")
    monkeypatch.setattr(cli, "load_dotenv", lambda *a, **k: True)
    monkeypatch.setattr(batch, "_require_reader", lambda: pytest.fail("离线测试不可访问 GPU"))
    monkeypatch.setattr(cli, "run_mdd_workflow", lambda **k: pytest.fail("未注入合成模型"))
    return ["--output-dir", str(tmp_path / "out")]


def _agent(calls):
    class Result(BaseModel):
        number: int

    def respond(messages, info):
        calls.append(messages)
        return ModelResponse(parts=[ToolCallPart("final_result", {"number": len(calls)})])

    return Agent(FunctionModel(respond), output_type=Result)


def test_shared_journal_requires_same_inputs_label_and_explicit_scope(tmp_path):
    calls = []
    agent = _agent(calls)

    def invoke(label="radiology", prompt="合成提示"):
        return run_agent_sync(agent, prompt, label=label).output.number

    with checkpoint_calls(tmp_path, mode="feedback", shared_labels=SHARED_CALLS):
        with shared_calls():
            assert invoke() == 1
            assert invoke("chair:choose") == 2
        assert invoke() == 3
    with capture_llm_usage() as usage, checkpoint_calls(
        tmp_path, mode="full", shared_labels=SHARED_CALLS
    ):
        with shared_calls():
            assert invoke() == 1
            assert invoke("chair:choose") == 4
            assert invoke(prompt="不同材料") == 5
        assert invoke() == 6
    assert [c.shared_from for c in usage] == ["feedback", None, None, None]
    with capture_llm_usage() as usage, checkpoint_calls(tmp_path, mode="full"):
        assert invoke() == 6
    assert usage[0].restored
    assert len(calls) == 6


def test_tampered_completed_call_stops_before_resampling(tmp_path):
    calls = []
    agent = _agent(calls)
    with checkpoint_calls(tmp_path, mode="full"):
        run_agent_sync(agent, "仅输入原文", label="chair:test")
    saved, = tmp_path.glob("*.json")
    content = json.loads(saved.read_bytes())
    content["output"]["number"] = 88
    saved.write_text(json.dumps(content))
    with pytest.raises(ValueError, match="断点内容"), checkpoint_calls(tmp_path, mode="full"):
        run_agent_sync(agent, "仅输入原文", label="chair:test")
    assert len(calls) == 1


def test_lost_checkpoint_and_changed_payload_do_not_resample(tmp_path):
    calls = []
    agent = _agent(calls)
    with checkpoint_calls(tmp_path, mode="base"):
        run_agent_sync(agent, "原输入", label="chair:synthesis:2")
    with pytest.raises(ValueError, match="输入或权限"), checkpoint_calls(tmp_path, mode="base"):
        run_agent_sync(agent, "变更的输入", label="chair:synthesis:2")
    next(tmp_path.glob("*.json")).unlink()
    with pytest.raises(ValueError, match="成功调用缺失"), checkpoint_calls(tmp_path, mode="base"):
        run_agent_sync(agent, "原输入", label="chair:synthesis:2")
    assert len(calls) == 1


def test_invalid_checkpoint_group_or_shared_scope_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="组别"), checkpoint_calls(tmp_path, mode="unknown"):
        pytest.fail("无效组别不应建立断点")
    with pytest.raises(ValueError, match="共享范围"), checkpoint_calls(
        tmp_path, shared_labels=frozenset({"chair:meta_final"}),
    ):
        pytest.fail("终判不允许跨组共享")


@pytest.mark.parametrize("args", [
    ["--protocol", "unknown"], ["--mode", "other"], ["--max-batches", "-1"],
    ["--max-reselect", "-1"], ["--paired", "--mode", "full"], ["--max-rounds", "-1"],
    ["--max-ct-probes", "-1"], ["--max-model-requests", "0"], ["--disable-strategy", "unknown"],
])
def test_invalid_options_fail_before_work(isolated, args):
    with pytest.raises(SystemExit) as exc:
        cli.main(["03", *args])
    assert exc.value.code == 2
    with pytest.raises(SystemExit) as exc:
        batch.main([*isolated, "--no-dicom", *args])
    assert exc.value.code == 2


def test_digest_covers_input_image_code_model_parameters_and_strategy(isolated, tmp_path, monkeypatch):
    case = tmp_path / "cases/03.json"
    image = tmp_path / "demo.nii"
    image.write_bytes(b"series1")
    params = (tmp_path, case, image, "03", "full", 2, None)

    def digest(**kwargs):
        return cli._checkpoint_root(*params, budget=MetaBudget(**kwargs))

    original = digest()
    assert original.parent.parent == tmp_path / PROTOCOL
    assert original != digest(max_batches=0)
    assert original != digest(max_reselect=0)
    assert original != digest(max_model_requests=1)
    assert original != digest(strategies=("verify",))
    image.write_bytes(b"series2")
    assert digest() != original
    image.write_bytes(b"series1")
    assert digest() == original
    for name in ["mdd_orchestrator/prompts/new.md", "configs/models/new.yaml", "agents/a.py"]:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("updated")
        assert digest() != original
        path.unlink()
        assert digest() == original
    monkeypatch.setenv("APIYI_BASE_URL", "https://localhost.invalid/v1")
    assert digest() != original


def test_interrupted_task_failure_journal_retains_only_permitted_data(isolated, tmp_path, monkeypatch):
    calls = []
    agent = _agent(calls)
    starts = []
    image = tmp_path / "images/03.nii"
    image.parent.mkdir()
    image.write_bytes(b"placeholder")

    def fail(**kwargs):
        starts.append(kwargs["ct_config"].cache_dir)
        assert starts[-1].name == "initial"
        assert kwargs["ct_quant_config"].cache_dir == starts[-1].parent / "quant"
        assert kwargs["budget"].max_batches == 0
        assert "premise" not in kwargs["budget"].strategies
        run_agent_sync(agent, "prompt-not-persisted", label="chair:synthesis:1")
        raise RuntimeError("private-service-error")

    monkeypatch.setattr(cli, "run_mdd_workflow", fail)
    args = ["03", *isolated, "--disable-strategy", "premise", "--max-batches", "0"]
    for extra in ([], ["--resume"], ["--fresh"]):
        with pytest.raises(RuntimeError, match="private-service-error"):
            cli.main([*args, *extra])
    assert len(calls) == 2 and starts[0] == starts[1] != starts[2]
    for extra in (
        ["--mode", "base"], ["--max-reselect", "0"], ["--no-dicom"], ["--max-batches", "1"],
        ["--max-rounds", "0"], ["--max-ct-probes", "0"], ["--max-model-requests", "3"],
    ):
        with pytest.raises(SystemExit):
            cli.main([*args, *extra, "--resume"])
    root = tmp_path / "out" / PROTOCOL
    failures = list((root / ".failures").glob("*.json"))
    assert len(failures) == 3
    for failed in failures:
        record = json.loads(failed.read_bytes())
        assert record["error_type"] == "RuntimeError" and record["arm"] == "full"
        assert record["cumulative_completed_usage"]["requests"] == 1
    for path in root.rglob("*"):
        if path.is_file():
            raw = path.read_text()
            assert all(secret not in raw for secret in (
                "private-service-error", "prompt-not-persisted", "03.nii", "03.json", str(image)
            ))


@pytest.mark.parametrize("bounds", [
    (None, None, None, None, None), (0, 0, 0, 0, 1), (30, 0, 24, 8, 64), (None, 3, None, 2, None),
])
def test_batch_forwards_optional_limits_to_actual_cli(isolated, bounds, monkeypatch, capsys):
    flags = ["--max-rounds", "--max-ct-probes", "--max-batches", "--max-reselect", "--max-model-requests"]
    extra = [arg for flag, value in zip(flags, bounds) if value is not None for arg in (flag, str(value))]
    received = []

    def capture(**kwargs):
        budget = kwargs["budget"]
        received.append((kwargs["max_rounds"], kwargs["max_ct_probes"], budget.max_batches,
                         budget.max_reselect, budget.max_model_requests))
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "run_mdd_workflow", capture)
    args = [*isolated, "--no-dicom", "--limit", "1", "--paired", *extra]
    for restart in ([], ["--resume"]):
        with pytest.raises(KeyboardInterrupt):
            batch.main([*args, *restart])
        report = capsys.readouterr().out
        assert report.count("不限") == bounds.count(None) and "None" not in report
    assert received == [bounds, bounds]
    different = "2" if bounds[-1] is None else str(bounds[-1] + 1)
    with pytest.raises(ValueError, match="批量断点"):
        batch.main([*args, "--resume", "--max-model-requests", different])


def _offline(monkeypatch):
    called = []
    sessions = {}

    def run(**kwargs):
        called.append(kwargs["ablation_mode"])
        ct = None
        source = kwargs["case_input"] or kwargs["case_views"].radiology_view
        if source.hrct_dicom_path:
            assert kwargs["ct_config"].cache_dir.name == "initial"
            ct = sessions.setdefault(kwargs["paired"] or kwargs["run_uuid"], _StubCTSession())
        return workflow.run_mdd_workflow(
            **kwargs, retriever=_StubRetriever(), ct_session=ct,
            role_models=models(has_hrct=ct is not None), role_configs=_role_configs(),
        )

    monkeypatch.setattr(cli, "run_mdd_workflow", run)
    return called


def _index(tmp_path):
    with (tmp_path / f"case_run_index_{PROTOCOL}.csv").open(encoding="utf-8-sig") as fp:
        return list(csv.DictReader(fp))


def test_single_run_applies_step_limit_to_worker_and_never_marks_failure_complete(isolated, tmp_path, monkeypatch):
    """本科先检索后签字。单步预算阻止第二次请求，默认与显式两步均能完成。"""
    received = []

    def offline(**kwargs):
        role_models = models()
        normal = role_models["pulmonology"]

        def respond(messages, info):
            got_tool = any(isinstance(p, ToolReturnPart) for m in messages for p in m.parts)
            received.append(got_tool)
            if not got_tool:
                return ModelResponse(parts=[ToolCallPart("search_guidelines", {
                    "query": "IPF diagnosis", "disease_domains": ["纤维化性ILD与IPF/PPF"],
                })])
            return normal.function(messages, info)

        role_models["pulmonology"] = FunctionModel(respond)
        configs = _role_configs()
        configs["pulmonology"] = configs["pulmonology"].model_copy(update={"max_steps": 1})
        return workflow.run_mdd_workflow(
            **kwargs, retriever=_StubRetriever(), role_models=role_models, role_configs=configs,
        )

    monkeypatch.setattr(cli, "run_mdd_workflow", offline)
    args = ["03", *isolated, "--no-dicom"]
    with pytest.raises(UsageLimitExceeded):
        cli.main([*args, "--max-model-requests", "1"])
    assert received == [False] and not list((tmp_path / "out").rglob("*_trace.json"))
    failed, = (tmp_path / "out" / PROTOCOL / ".failures").glob("*.json")
    assert json.loads(failed.read_bytes())["failed_call"]["label"] == "pulmonology"
    with pytest.raises(SystemExit):
        cli.main([*args, "--resume"])
    for limit in (None, 2):
        cli.main(args if limit is None else [*args, "--max-model-requests", str(limit)])
        row = _index(tmp_path)[-1]
        trace = read_published_trace(tmp_path / row["output_dir"], "03", "full")
        assert trace.metacognition.budget.max_model_requests == limit
        assert trace.metrics.rag_calls_by_role["pulmonology"] == 1
        assert next(c.requests for c in trace.metrics.llm_calls if c.label == "pulmonology") == 2
    assert received == [False, False, True, False, True]
    assert len({r["task_digest"] for r in _index(tmp_path)}) == 2


def test_paired_zero_exploration_preserves_initial_review_and_final_decision(isolated, tmp_path, monkeypatch):
    calls = _offline(monkeypatch)
    args = [*isolated, "--no-dicom", "--paired", "--limit", "1", "--max-rounds", "0",
            "--max-ct-probes", "0", "--max-batches", "0", "--max-reselect", "0", "--max-model-requests", "1"]
    batch.main(args)
    batch.main([*args, "--resume"])
    assert calls == list(GROUPS)
    rows = _index(tmp_path)
    assert len(rows) == len(GROUPS)
    for row in rows:
        trace = read_published_trace(tmp_path / row["output_dir"], "03", row["ablation_mode"])
        audit = trace.metacognition
        assert audit.usual_rounds == audit.max_ct_probes == audit.budget.max_batches == audit.budget.max_reselect == 0
        assert audit.budget.max_model_requests == 1
        assert not trace.arbitration_rounds and not audit.activities
        assert {"pulmonology", "rheumatology", "chair:meta_final"} <= {c.label for c in trace.metrics.llm_calls}
        assert all(c.requests == 1 for c in trace.metrics.llm_calls)


def test_batch_prefix_then_full_and_repeated_resume(isolated, tmp_path, monkeypatch):
    calls = _offline(monkeypatch)
    args = [*isolated, "--no-dicom", "--max-batches", "0", "--disable-strategy", "premise"]
    batch.main([*args, "--limit", "1"])
    assert calls == ["full"]
    batch.main([*args, "--resume"])
    batch.main(args)
    assert calls == ["full", "full"]
    rows = _index(tmp_path)
    assert len(rows) == 2 and {r["protocol"] for r in rows} == {PROTOCOL}
    assert len({r["task_digest"] for r in rows}) == 2
    with pytest.raises(ValueError, match="批量断点"):
        batch.main([*args, "--resume", "--max-ct-probes", "0"])
    clinical = next((tmp_path / "out").rglob("clinical.html"))
    clinical.write_text("损坏")
    with pytest.raises(ValueError, match="不一致"):
        batch.main(args)
    assert len(calls) == 2


@pytest.mark.parametrize("paired", [False, True])
def test_resume_after_index_preserves_all_published_groups(isolated, tmp_path, monkeypatch, paired):
    calls = _offline(monkeypatch)
    original = cli._append_local_case_index

    def interrupt(**kwargs):
        original(**kwargs)
        if kwargs["trace"].ablation_mode == ("compare" if paired else "full"):
            raise KeyboardInterrupt

    monkeypatch.setattr(cli, "_append_local_case_index", interrupt)
    args = ["03", *isolated, "--no-dicom"] + (["--paired"] if paired else [])
    with pytest.raises(KeyboardInterrupt):
        cli.main(args)
    root = tmp_path / "out" / PROTOCOL
    snapshots = {p: p.stat().st_mtime_ns for p in root.glob("*/*/*_trace.json")}
    assert len(snapshots) == (4 if paired else 1)
    monkeypatch.setattr(cli, "_append_local_case_index", original)
    cli.main([*args, "--resume"])
    assert calls == (list(GROUPS) if paired else ["full"])
    assert all(path.stat().st_mtime_ns == when for path, when in snapshots.items())
    assert not list((root / ".pending").rglob("*.json"))
    rows = _index(tmp_path)
    assert [r["ablation_mode"] for r in rows] == calls
    assert len({r["pair_id"] for r in rows}) == 1 and bool(rows[0]["pair_id"]) == paired
    assert len({r["run_id"] for r in rows}) == len(calls)
    traces = {r["ablation_mode"]: read_published_trace(
        tmp_path / r["output_dir"], "03", r["ablation_mode"]
    ) for r in rows}
    for trace in traces.values():
        assert trace.metacognition.usual_rounds is None and trace.metacognition.max_ct_probes is None
        budget = trace.metacognition.budget
        assert budget.max_batches is budget.max_reselect is budget.max_model_requests is None
    if paired:
        full = traces["full"]
        shared = {c.label for c in full.metrics.llm_calls if c.shared_from}
        assert {"pulmonology", "rheumatology", "chair:synthesis:1"} <= shared
        assert shared <= SHARED_CALLS
    with pytest.raises(SystemExit):
        cli.main([*args, "--resume"])


@pytest.mark.parametrize("arm", tuple(GROUPS))
def test_batch_restores_all_successful_calls_after_interrupted_publication(
    arm, isolated, tmp_path, monkeypatch
):
    calls = _offline(monkeypatch)
    save = workflow.save_mdd_outputs

    def interrupt(trace, **kwargs):
        if trace.ablation_mode == arm:
            raise RuntimeError("模拟发布中断")
        return save(trace, **kwargs)

    monkeypatch.setattr(workflow, "save_mdd_outputs", interrupt)
    args = [*isolated, "--paired", "--no-dicom", "--limit", "1"]
    with pytest.raises(RuntimeError, match="模拟发布中断"):
        batch.main(args)
    monkeypatch.setattr(workflow, "save_mdd_outputs", save)
    batch.main([*args, "--resume"])
    batch.main(args)
    assert len(calls) == len(GROUPS) + 1 and calls.count(arm) == 2
    rows = _index(tmp_path)
    assert [r["ablation_mode"] for r in rows] == list(GROUPS)
    resumed = next(r for r in rows if r["ablation_mode"] == arm)
    trace = read_published_trace(tmp_path / resumed["output_dir"], "03", arm)
    assert trace.metrics.new_llm_requests == 0
    assert all(c.restored or c.shared_from for c in trace.metrics.llm_calls)
    assert any(c.label == "chair:meta_final" and c.restored for c in trace.metrics.llm_calls)
    assert not list((tmp_path / "out").glob(f"*/{PROTOCOL}/.pending/*/*"))


def test_paired_resume_refuses_damaged_artifact_before_more_work(isolated, tmp_path, monkeypatch):
    calls = _offline(monkeypatch)
    original = cli._append_local_case_index

    def interrupt(**kwargs):
        if kwargs["trace"].ablation_mode == "base":
            raise RuntimeError("发布后尚未登记")
        return original(**kwargs)

    monkeypatch.setattr(cli, "_append_local_case_index", interrupt)
    args = [*isolated, "--paired", "--no-dicom", "--limit", "1"]
    with pytest.raises(RuntimeError, match="尚未登记"):
        batch.main(args)
    item, = (tmp_path / "out").glob(f"*/{PROTOCOL}/base/*/*_decision.json")
    item.unlink()
    with pytest.raises(ValueError, match="不完整"):
        batch.main([*args, "--resume"])
    assert calls == ["usual", "base"] and len(_index(tmp_path)) == 1


def test_changed_source_cannot_resume_same_task(isolated, tmp_path, monkeypatch):
    source = tmp_path / "mdd_orchestrator/cli.py"
    source.parent.mkdir()
    source.write_text("revision = 1")

    def stop(**kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "run_mdd_workflow", stop)
    args = ["03", "--paired", *isolated]
    with pytest.raises(KeyboardInterrupt):
        cli.main(args)
    pending, = (tmp_path / "out" / PROTOCOL / ".pending").glob("*/*")
    source.write_text("revision = 2")
    with pytest.raises(SystemExit):
        cli.main([*args, "--resume"])
    assert pending.is_dir()
    source.write_text("revision = 1")
    calls = _offline(monkeypatch)
    cli.main([*args, "--protocol", PROTOCOL, "--resume"])
    assert calls == list(GROUPS) and not pending.exists()


def test_imaging_relaunch_isolated_branches_and_cached_quant_no_resampling(
    isolated, tmp_path, monkeypatch
):
    from tests.test_agents_radiology_agent import _make_quant_record

    source = tmp_path / "images/03.nii"
    source.parent.mkdir()
    source.write_bytes(b"synthetic volume")
    sessions = []
    measurements = []

    def quant(path, config):
        cached = bool(measurements)
        measurements.append(config.cache_dir)
        return _make_quant_record().model_copy(update={"cached": cached, "elapsed_s": float(cached)})

    def reader(path, config):
        sessions.append(config.cache_dir)
        session = _StubCTSession()
        session.close = lambda: None
        return session

    def offline(**kwargs):
        return workflow.run_mdd_workflow(
            **kwargs, retriever=_StubRetriever(), role_models=models(has_hrct=True),
            role_configs=_role_configs(),
        )

    save = workflow.save_mdd_outputs

    def interrupt(trace, **kwargs):
        if trace.ablation_mode == "feedback":
            raise RuntimeError("模拟带图发布前中断")
        return save(trace, **kwargs)

    monkeypatch.setattr(workflow, "open_ct_session", reader)
    monkeypatch.setattr(workflow, "run_ct_quant", quant)
    monkeypatch.setattr(cli, "run_mdd_workflow", offline)
    monkeypatch.setattr(workflow, "save_mdd_outputs", interrupt)
    args = ["03", "--paired", *isolated]
    with pytest.raises(RuntimeError, match="带图发布前中断"):
        cli.main(args)
    monkeypatch.setattr(workflow, "save_mdd_outputs", save)
    cli.main([*args, "--resume"])
    assert len(measurements) == 2 and measurements[0] == measurements[1]
    assert len(set(sessions)) == len(GROUPS) + 1
    assert {p.name for p in sessions} == set(GROUPS) | {"initial"}
    rows = _index(tmp_path)
    row = next(r for r in rows if r["ablation_mode"] == "feedback")
    trace = read_published_trace(tmp_path / row["output_dir"], "03", "feedback")
    assert trace.ct_quant.cached and trace.metrics.new_llm_requests == 0
    assert any(c.label == "radiology" and c.shared_from for c in trace.metrics.llm_calls)
    assert [c.shared_from for c in trace.metrics.llm_calls if c.label == "radiology:reading_sheet"] == [None]
    assert len(trace.raw_ct_observations) >= 10


def test_failed_model_step_retains_stage_without_service_text(tmp_path):
    from uuid import uuid4

    def stop(messages, info):
        raise RuntimeError("private raw upstream error")

    path = tmp_path / ".pending" / "digest" / uuid4().hex
    with pytest.raises(RuntimeError, match="private raw upstream error"):
        with meta_run.task(path, resume=False, mode="full"), checkpoint_calls(path, mode="full"):
            run_agent_sync(Agent(FunctionModel(stop), output_type=MetaBudget), "data", label="chair:synthesis:1")
    record = json.loads(next((tmp_path / ".failures").glob("*.json")).read_text())
    assert record["failed_call"] == dict(label="chair:synthesis:1", transport_retries=0)
    assert "private raw" not in str(record)


def test_direct_api_studies_get_independent_image_storage(tmp_path, monkeypatch):
    from configs.ct_reader_config import load_ct_reader_config
    from configs.ct_quant_config import load_ct_quant_config
    from tests.test_agents_radiology_agent import _make_quant_record

    sessions, measurements = [], []

    def quant(path, config):
        measurements.append(config.cache_dir)
        return _make_quant_record()

    def reader(path, config):
        sessions.append(config.cache_dir)
        result = _StubCTSession()
        result.close = lambda: None
        return result

    monkeypatch.setattr(workflow, "open_ct_session", reader)
    monkeypatch.setattr(workflow, "run_ct_quant", quant)
    for _ in range(2):
        workflow.run_mdd_workflow(case_views=_make_views(), protocol=PROTOCOL, ablation_mode="base",
                                  role_models=models(has_hrct=True), retriever=_StubRetriever(), save_outputs=False,
                                  ct_config=load_ct_reader_config(cache_dir=tmp_path),
                                  ct_quant_config=load_ct_quant_config(cache_dir=tmp_path))
    assert len(set(measurements)) == 2 and len(set(sessions)) == 4
    assert set(sessions).isdisjoint(measurements)
