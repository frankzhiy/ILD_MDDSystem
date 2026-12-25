"""单例运行、交互菜单、自动匹配、私有索引和中断恢复。"""

import json
from pathlib import Path
import subprocess
import sys

import pytest

from mdd_orchestrator import cli, workflow
from mdd_orchestrator.reporter import read_published_trace
from schemas.protocol import GROUPS, PROTOCOL
from tests import test_meta_entry as entry
from tests.factories import make_ild_record_json

isolated = entry.isolated


@pytest.mark.parametrize("script", ["cli.py", "batch.py"])
def test_direct_script_execution_from_any_cwd(tmp_path, script):
    path = Path(__file__).resolve().parents[1] / "mdd_orchestrator" / script
    result = subprocess.run(
        [sys.executable, str(path), "--help"], cwd=tmp_path, capture_output=True, text=True, check=True,
    )
    assert "ILD-MDD" in result.stdout and PROTOCOL in result.stdout
    assert "--paired" in result.stdout and ",".join(GROUPS) in result.stdout


def _interactive(monkeypatch, answers):
    monkeypatch.setattr(cli.sys.stdin, "isatty", lambda: True)
    choices = iter(answers)
    monkeypatch.setattr("builtins.input", lambda prompt: next(choices))


def test_six_menu_entries_and_default(monkeypatch, capsys):
    for number, mode in enumerate([*GROUPS, "paired"], 1):
        _interactive(monkeypatch, [str(number)])
        assert cli._prompt_ablation_mode() == mode
        menu = capsys.readouterr().out
        assert f"{number}. {mode}" in menu and "7." not in menu
    _interactive(monkeypatch, ["7", ""])
    assert cli._prompt_ablation_mode() == "full"
    _interactive(monkeypatch, ["Compare"])
    assert cli._prompt_ablation_mode() == "compare"


@pytest.mark.parametrize("args", [[], ["--interactive", "--protocol", PROTOCOL]])
def test_interactive_default_with_image_and_browser_open(isolated, tmp_path, monkeypatch, args):
    (tmp_path / "images/03").mkdir(parents=True)
    calls = entry._offline(monkeypatch)
    opened = []
    monkeypatch.setattr(cli.webbrowser, "open", opened.append)
    _interactive(monkeypatch, ["", "", ""])
    cli.main(args)
    assert calls == ["full"]
    row, = entry._index(tmp_path)
    output = tmp_path / row["output_dir"]
    trace = read_published_trace(output, "03", "full")
    assert trace.metrics.has_hrct and trace.raw_ct_observations
    assert trace.metacognition.max_ct_probes is trace.metacognition.usual_rounds is None
    assert opened == [(output / f"{output.name}.html").resolve().as_uri()]


def test_case_name_registration_image_choice_and_private_index(isolated, tmp_path, monkeypatch):
    name = "合成病例 01234567"
    payload = make_ild_record_json(record_id="PRIVATE-SOURCE", patient_name="合成受试者")
    (tmp_path / "cases" / f"{name}.json").write_text(json.dumps(payload))
    (tmp_path / "images" / name).mkdir(parents=True)
    calls = entry._offline(monkeypatch)
    monkeypatch.setattr(cli.webbrowser, "open", lambda *_: pytest.fail("已选择不打开浏览器"))
    _interactive(monkeypatch, [name, "1", "n"])
    cli.main(isolated)
    cli.main(["01234567", "--mode", "full", "--no-dicom", *isolated])
    assert calls == ["usual", "full"]
    raw = (tmp_path / f"case_run_index_{PROTOCOL}.csv").read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf") and raw.count(b"\xef\xbb\xbf") == 1
    rows = entry._index(tmp_path)
    assert [row["ablation_mode"] for row in rows] == calls
    for row in rows:
        assert row["source_file"] == f"{name}.json" and row["source_record_id"] == "PRIVATE-SOURCE"
        assert row["case_id"] == payload["data"]["registration"]["registration_number"]
        assert row["protocol"] == PROTOCOL and not row["pair_id"]
        folder = tmp_path / row["output_dir"]
        trace = read_published_trace(folder, row["case_id"], row["ablation_mode"])
        assert trace.metrics.has_hrct == (row["ablation_mode"] == "usual")
        assert row["task_digest"] == trace.task_digest and row["run_id"] == trace.run_id
        assert row["final_stage"] == str(trace.decision.final_stage)
        for artifact in folder.iterdir():
            assert all(private not in artifact.read_text() for private in (name, "PRIVATE-SOURCE", "合成受试者"))


def test_no_dicom_masks_embedded_path_and_accepts_manual_id(isolated, tmp_path, monkeypatch):
    path = tmp_path / "cases/03.json"
    payload = json.loads(path.read_bytes())
    payload["radiology_view"]["hrct_dicom_path"] = "/private/sensitive"
    path.write_text(json.dumps(payload))
    entry._offline(monkeypatch)
    cli.main([str(path), "--case-id", "Study-03", "--dicom", "ignored", "--no-dicom", *isolated])
    row, = entry._index(tmp_path)
    assert row["case_id"] == "Study-03"
    trace = read_published_trace(tmp_path / row["output_dir"], "Study-03", "full")
    assert not trace.metrics.has_hrct and not trace.raw_ct_observations


def test_click_run_and_explicit_resume_preserve_separate_fresh_executions(isolated, tmp_path, monkeypatch):
    calls = entry._offline(monkeypatch)
    save = workflow.save_mdd_outputs

    def interrupt(*args, **kwargs):
        raise RuntimeError("发布中断")

    monkeypatch.setattr(workflow, "save_mdd_outputs", interrupt)
    args = ["03", *isolated]
    with pytest.raises(RuntimeError, match="发布中断"):
        cli.main(args)
    with pytest.raises(SystemExit):
        cli.main([*args, "--resume", "--mode", "compare"])
    case = tmp_path / "cases/03.json"
    original = case.read_bytes()
    case.write_bytes(original + b"\n")
    with pytest.raises(SystemExit):
        cli.main([*args, "--resume"])
    case.write_bytes(original)
    with pytest.raises(RuntimeError, match="发布中断"):
        cli.main([*args, "--fresh"])
    root = tmp_path / "out" / PROTOCOL / ".pending"
    executions = {p.name[:12] for p in root.glob("*/*")}
    assert len(executions) == 2

    monkeypatch.setattr(workflow, "save_mdd_outputs", save)
    _interactive(monkeypatch, ["03", "5", "", "n"])
    cli.main(isolated)
    assert len(list(root.glob("*/*"))) == 1
    cli.main([*args, "--protocol", PROTOCOL, "--resume"])
    rows = entry._index(tmp_path)
    assert {r["run_id"] for r in rows} == executions
    for row in rows:
        trace = read_published_trace(tmp_path / row["output_dir"], "03", "full")
        assert trace.metrics.new_llm_requests == 0 and all(c.restored for c in trace.metrics.llm_calls)
    assert calls == ["full"] * 4 and not list(root.glob("*/*"))


def test_paired_menu_resume_and_fresh_run_use_distinct_pairs(isolated, tmp_path, monkeypatch):
    calls = entry._offline(monkeypatch)
    save = workflow.save_mdd_outputs

    def stop(trace, **kwargs):
        if trace.ablation_mode == "feedback":
            raise KeyboardInterrupt
        return save(trace, **kwargs)

    monkeypatch.setattr(workflow, "save_mdd_outputs", stop)
    with pytest.raises(KeyboardInterrupt):
        cli.main(["03", "--paired", *isolated])
    with pytest.raises(SystemExit):
        cli.main(["03", "--mode", "feedback", "--resume", *isolated])
    monkeypatch.setattr(workflow, "save_mdd_outputs", save)
    _interactive(monkeypatch, ["03", "6", ""])
    cli.main(isolated)
    assert calls == ["usual", "base", "feedback", "feedback", "compare", "full"]
    cli.main(["03", "--paired", "--fresh", *isolated])
    rows = entry._index(tmp_path)
    assert len({row["run_id"] for row in rows}) == 2 * len(GROUPS)
    pairs = {row["pair_id"] for row in rows}
    assert len(pairs) == 2 and "" not in pairs
    for pair in pairs:
        traces = [read_published_trace(tmp_path / row["output_dir"], "03", row["ablation_mode"])
                  for row in rows if row["pair_id"] == pair]
        assert [t.ablation_mode for t in traces] == list(GROUPS)
        assert all(t.initial_opinions == traces[0].initial_opinions for t in traces)
        assert all(t.decision.pair_id == pair and not t.metrics.llm_calls[-1].shared_from for t in traces)
