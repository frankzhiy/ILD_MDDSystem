"""合成工作流验证双组统计。无效重选、共享和断点恢复不重复计入新增工作。"""
import json
from uuid import uuid4

import pytest

from agents.radiology_agent.fixed_reading import validate_fixed_reading
from evaluation.paired_usage import _ct_summary, collect, evaluate, main
from llm.checkpoint import checkpoint_calls
from mdd_orchestrator.workflow import PairedRun
from schemas.ct_observation import GRID_MISMATCH
from schemas.protocol import PROTOCOL, SHARED_CALLS
from tests.test_mdd_orchestrator_workflow import _StubCTSession
from tests.test_metacognition import _continue, run, task


def test_summarize_pair_with_reselection_action_and_reopen(tmp_path, capsys):
    def review(result, data, messages, info):
        if result is None:
            return dict(scope="依据", interpretation="需补充", disagreement="无", sources=["S1"])
        if "reviewed_stage" in result:
            result["limits"] = [f"限制 {data['version']}"]
            result["uptake"] = [dict(**target, effect="说明限制") for target in data["required_uptake"]]
        if "findings" in result:
            result["findings"][0]["needs_response"] = True
        if "selected" in result:
            result["responses"] = [
                dict(finding_id="F1", disposition="accept", rationale="采纳", sources=["S1"],
                     requires_revision=False)
            ]
            if data["state"]["version"] == 1:
                if "execution_limit" not in data:
                    return _continue(result, task(owner="pathology"))
                return _continue(result, task(owner="chair", method="clarify"))
        if "reopen" in result and data["reviewed"]["version"] == 2:
            return dict(reopen="复核新增限制")
        return result

    with PairedRun(uuid4().hex) as pair:
        kwargs = dict(paired=pair, task_digest="a" * 64, output_dir=tmp_path / ("a" * 16))
        usual = run("usual", **kwargs)
        full = run("full", review, **kwargs)
    main([str(tmp_path)])
    data = json.loads(capsys.readouterr().out)
    assert data["pairs"] == 1 and not data["incomplete"]
    assert data["groups"]["usual"]["usual_rounds"] == len(usual.arbitration_rounds)
    group = data["groups"]["full"]
    assert group["usual_rounds"] == 0 and group["batches"] == 2
    assert group["reopened"] == group["task_batches"] == group["reselect"] == 1
    assert group["activities"] == {"clarify": 1} and group["options"] == 2
    assert group["feedback_required"] == group["dispositions"]["accept"] == 3
    assert group["progress"] == {"not_applicable": 1, "unchanged": 2}
    assert group["stops"] == {"normal": 1}
    assert group["by_role"]["independent"]["calls"] == 3
    assert group["by_node"]["chair:strategy:clarify"]["calls"] == 1
    assert group["by_node"]["chair:choice"]["calls"] == 4
    assert group["new"]["requests"] == full.metrics.new_llm_requests
    assert group["logical"]["requests"] == full.metrics.total_llm_requests
    assert group["shared"]["requests"] == group["logical"]["requests"] - group["new"]["requests"] > 0
    assert group["after_initial"] == group["new"]
    assert [r["run_id"] for r in data["rows"]] == [usual.run_id, full.run_id]
    assert all(v is None for r in data["rows"] for v in r["limits"].values())
    assert data["rows"][1]["models"]["chair"] == full.llm_metadata["chair"]["model"]
    versions = data["rows"][1]["versions"]
    assert [v["activities"] for v in versions] == [1, 0, 0]
    assert [v["stop_requested"] for v in versions] == [False, True, True]
    assert [v["reopened"] for v in versions] == [False, True, False]
    assert versions[-1]["reviewed_stage"] == data["rows"][1]["final_stage"]
    assert all(v["dispositions"] == {"accept": 1} for v in versions)


def test_incomplete_tasks_are_separate_and_staging_is_ignored(tmp_path):
    with PairedRun(uuid4().hex) as pair:
        t = run("full", paired=pair, task_digest="a" * 64, output_dir=tmp_path)
    (tmp_path / PROTOCOL / ".batches" / ("a" * 64)).mkdir(parents=True)
    (tmp_path / PROTOCOL / ".batches" / ("b" * 64)).mkdir()
    (tmp_path / PROTOCOL / "usual" / ".staging-1").mkdir(parents=True)
    data = collect([tmp_path])
    assert data["pairs"] == 0 and data["rows"] == []
    assert data["unpublished_tasks"] == ["b" * 64]
    assert data["incomplete"] == [
        dict(case_id=t.case_id, pair_id=t.pair_id, task_digest=t.task_digest, missing=["usual"])
    ]
    with PairedRun(uuid4().hex) as pair:
        usual = run("usual", paired=pair, task_digest=t.task_digest)
    assert len(evaluate([usual, t])["incomplete"]) == 2
    for digest in (None, "b" * 64):
        changed = usual.model_copy(update={"pair_id": t.pair_id, "task_digest": digest})
        assert len(evaluate([changed, t])["incomplete"]) == 2
    with pytest.raises(ValueError, match="多份结果"):
        evaluate([t, t])
    next(tmp_path.rglob("clinical.html")).write_text("内容被改动")
    with pytest.raises(ValueError, match="完整性"):
        collect([tmp_path])


def test_restored_and_shared_usage_keep_logical_counters_without_exposing_retry_text():
    ct = _StubCTSession()
    with PairedRun(uuid4().hex) as pair:
        full, usual = [run(mode, ct=ct, paired=pair) for mode in ("full", "usual")]
    call = usual.metrics.llm_calls[-1]
    call.requests = 7
    call.restored = True
    call.retry_reasons = ["仅限本地的重试详情"]
    call.retries = 1
    call.cache_read_tokens = 31
    data = evaluate([usual, full])
    group = data["groups"]["usual"]
    assert group["logical"]["max_requests_per_call"] == 7
    assert group["restored"]["requests"] == 7 and group["restored"]["cache_read_tokens"] == 31
    assert group["restored"]["retries"] == 1 and group["shared"]["calls"] == 3
    assert group["ct_probes_pass1"] == 9 and group["max_ct_probes_per_recheck"] == 0
    assert "仅限本地" not in json.dumps(data, ensure_ascii=False)
    for key in ("requests", "input_tokens", "output_tokens", "retries", "cache_read_tokens"):
        assert group["logical"][key] == sum(group[k][key] for k in ("shared", "new", "restored"))


def test_resume_keeps_original_calls_once_and_another_root_cannot_cover_unpublished_task(tmp_path):
    def interrupt(result, data, messages, info):
        if "selected" in result:
            raise RuntimeError("中断")
        return result

    pair_id = uuid4().hex
    journal = tmp_path / "journal"
    digest = "d" * 64
    root, other = tmp_path / "batch", tmp_path / "other"
    for batch in (root, other):
        (batch / PROTOCOL / ".batches" / digest).mkdir(parents=True)
    kwargs = dict(task_digest=digest, output_dir=root / digest[:16])
    with PairedRun(pair_id) as pair:
        with checkpoint_calls(journal, mode="usual", shared_labels=SHARED_CALLS):
            usual = run("usual", paired=pair, **kwargs)
        with checkpoint_calls(journal, mode="full", shared_labels=SHARED_CALLS):
            with pytest.raises(RuntimeError, match="中断"):
                run("full", interrupt, paired=pair, **kwargs)
    with PairedRun(pair_id) as pair, checkpoint_calls(journal, mode="full", shared_labels=SHARED_CALLS):
        full = run("full", paired=pair, **kwargs)

    data = collect([root, other, root])
    assert data["pairs"] == 1 and data["unpublished_tasks"] == [digest]
    group = data["groups"]["full"]
    assert group["restored"]["calls"] == 2  # 首次综合及监控
    assert group["shared"]["calls"] == 2  # 无图时的两科初评
    assert group["new"]["requests"] == full.metrics.new_llm_requests
    recorded = data["recorded"]
    assert recorded["calls"] == len(list(journal.glob("*.json")))
    assert recorded["requests"] == usual.metrics.total_llm_requests + group["after_initial"]["requests"]
    for key in ("requests", "input_tokens", "output_tokens", "retries", "cache_read_tokens"):
        assert recorded[key] == sum(json.loads(p.read_bytes())["metrics"][key] for p in journal.glob("*.json"))


def test_ct_recheck_uses_the_followup_observation_only():
    def recheck(result, data, messages, info):
        if "dispatched_queries" in result and data["next_round"] == 1:
            result["dispatched_queries"] = [
                dict(query_id="Q1", target_specialty="radiology", question="有无小叶中心结节？")
            ]
        return result

    ct = _StubCTSession()
    with PairedRun(uuid4().hex) as pair:
        usual = run("usual", recheck, ct=ct, paired=pair)
        full = run("full", ct=ct, paired=pair)
    summary = evaluate([usual, full])["groups"]
    assert summary["usual"]["max_ct_probes_per_recheck"] == 1
    assert summary["usual"]["ct_followup"] == dict(records=1, usable=1, cached=0)
    assert summary["full"]["ct_followup"]["records"] == 0
    for group in summary.values():
        assert group["ct_overview"]["records"] == 1
        assert group["ct_fixed_tasks"] == group["ct_fixed"]["records"] == 9
        assert not group["ct_reused_fixed_tasks"]


def test_repeated_failure_counts_as_fixed_tasks_but_gives_no_usable_observation():
    trace = run("usual", ct=_StubCTSession())
    records = trace.raw_ct_observations[:-2]
    records[1] = records[1].model_copy(update=dict(cached=True))
    records[-1] = records[-1].model_copy(update=dict(
        series_ref="extra", usable=False, failure_code="grid_mismatch", text=GRID_MISMATCH,
        reused_fixed_tasks=["cysts", "associated"],
    ))
    assert validate_fixed_reading(records) == 7
    group = _ct_summary([trace.model_copy(update={"raw_ct_observations": records})])
    assert group["ct_fixed_tasks"] == 9
    assert group["ct_reused_fixed_tasks"] == 2
    assert group["ct_probes_pass1"] == 7
    assert group["ct_fixed"] == dict(records=7, usable=6, cached=1)
