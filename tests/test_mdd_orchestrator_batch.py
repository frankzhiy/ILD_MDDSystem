"""有图批量会诊使用与单例相同的工作流，按病例和实验条件续跑。"""

import json
from pathlib import Path

import pytest

from mdd_orchestrator import batch, cli
from mdd_orchestrator.reporter import save_mdd_outputs
from tests.factories import make_ild_record_json
from tests.test_mdd_orchestrator_cli import _fake_trace


@pytest.fixture
def cohort(tmp_path: Path, monkeypatch):
    cases = tmp_path / "cases"
    cases.mkdir()
    images = tmp_path / "images"
    for name in ("one", "two"):
        (cases / f"{name}.json").write_text(json.dumps(make_ild_record_json(record_id=name)))
        (images / name).mkdir(parents=True)
    (tmp_path / "cohort.csv").write_text("case_id,source_file\nP01,one.json\nP02,two.json\n")
    monkeypatch.setattr(cli, "_DEFAULT_CASES_DIR", cases)
    monkeypatch.setattr(cli, "_DEFAULT_IMAGES_DIR", images)
    monkeypatch.setattr(cli, "load_dotenv", lambda *a, **kw: True)
    monkeypatch.setattr(batch, "_require_reader", lambda: None)
    return ["--output-dir", str(tmp_path / "out")]


def test_batch_resumes_case_and_isolates_images_across_experiments(cohort, monkeypatch):
    calls = []

    def run(**kw):
        case_id = kw["case_input"].case_id
        assert kw["case_input"].hrct_dicom_path
        mode = kw["ablation_mode"]
        calls.append((case_id, mode, kw["ct_config"].cache_dir, kw["ct_quant_config"].cache_dir))
        if len(calls) == 2:
            raise RuntimeError("中断")
        trace = _fake_trace(case_id)
        trace.decision.ablation_mode = trace.ablation_mode = mode
        trace.metrics.ablation_mode = mode
        directory = save_mdd_outputs(trace, kw["output_dir"])
        return trace, directory

    monkeypatch.setattr(cli, "run_mdd_workflow", run)
    with pytest.raises(RuntimeError, match="中断"):
        batch.main(cohort)
    batch.main(cohort)
    assert [x[:2] for x in calls] == [("P01", "A+B+C"), ("P02", "A+B+C"), ("P02", "A+B+C")]
    assert calls[1] == calls[2]
    assert calls[0][2] != calls[1][2]
    assert calls[0][3] != calls[1][3]
    batch.main([*cohort, "--mode", "A"])
    assert calls[3][2] != calls[0][2]
    assert calls[3][3] != calls[0][3]
    monkeypatch.setattr(batch, "_require_reader", lambda: pytest.fail("已完成的批次无需加载 GPU"))
    batch.main(cohort)
    assert len(calls) == 5


def test_batch_requires_images(cohort, monkeypatch):
    monkeypatch.setattr(cli, "_find_matching_dicom", lambda path: None)
    monkeypatch.setattr(cli, "run_mdd_workflow", lambda **kw: pytest.fail("缺图时不应启动会诊"))
    with pytest.raises(SystemExit):
        batch.main(cohort)


def test_paired_batch_retains_finished_arms_and_resumes_same_images(cohort, monkeypatch):
    calls = []

    def run(**kw):
        case, arm, pair = kw["case_input"].case_id, kw["ablation_mode"], kw["paired"]
        calls.append((case, arm, pair.pair_id, kw["ct_config"].cache_dir))
        if len(calls) == 3:
            raise RuntimeError("配对中断")
        from mdd_orchestrator.workflow import run_mdd_workflow
        from tests.test_mdd_orchestrator_workflow import _make_views, _role_configs, _ablation_models, _StubRetriever

        return run_mdd_workflow(
            case_views=_make_views(has_hrct=False).model_copy(update={"case_id": case}),
            paired=pair, ablation_mode=arm, role_models=_ablation_models(), role_configs=_role_configs(),
            retriever=_StubRetriever(), output_dir=kw["output_dir"], save_outputs=True,
        )

    monkeypatch.setattr(cli, "run_mdd_workflow", run)
    with pytest.raises(RuntimeError, match="配对中断"):
        batch.main([*cohort, "--paired"])
    batch.main([*cohort, "--paired"])
    batch.main([*cohort, "--paired"])
    assert [arm for case, arm, *_ in calls if case == "P01"] == ["A+C", "A+B+C", "A", "A", "A+B"]
    assert [arm for case, arm, *_ in calls if case == "P02"] == list(cli._PAIRED_ORDER)
    assert len({c[2:] for c in calls[:5]}) == 1
    assert len({c[2:] for c in calls}) == 2


def test_batch_invalidates_completed_run_when_workflow_changes(cohort, tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "_REPO_ROOT", tmp_path)
    source = tmp_path / "mdd_orchestrator/workflow.py"
    source.parent.mkdir()
    source.write_text("rule = True")
    def key():
        return cli._checkpoint_root(tmp_path, tmp_path / "cases/one.json", None, "P01", "A", 2, None)
    before = key()
    source.write_text("rule = None")
    assert key() != before
    source.write_text("rule = True")
    assert key() == before


@pytest.mark.parametrize("row", ["P01,two.json", "P02,one.json", "P02,missing.json", ",two.json"])
def test_batch_rejects_an_invalid_later_row_before_running(cohort, tmp_path, monkeypatch, row):
    (tmp_path / "cohort.csv").write_text(f"case_id,source_file\nP01,one.json\n{row}\n")
    monkeypatch.setattr(batch, "_require_reader", lambda: pytest.fail("清单未通过前不应启动工具"))
    with pytest.raises((SystemExit, FileNotFoundError)):
        batch.main(cohort)


@pytest.mark.parametrize("damage", ["missing", "clinical", "research"])
def test_batch_rejects_incomplete_publication_without_restarting(cohort, monkeypatch, damage, tmp_path):
    published = []
    def run(**kw):
        case = kw["case_input"].case_id
        trace = _fake_trace(case)
        trace.decision.ablation_mode = trace.ablation_mode = trace.metrics.ablation_mode = kw["ablation_mode"]
        folder = save_mdd_outputs(trace, kw["output_dir"])
        published.append(folder)
        return trace, folder
    monkeypatch.setattr(cli, "run_mdd_workflow", run)
    batch.main(cohort)
    folder = published[-1]
    if damage == "missing":
        (folder / "clinical.html").unlink()
    else:
        name = "clinical.html" if damage == "clinical" else f"{folder.name}.html"
        (folder / name).write_text("未完整发布的报告")
    # 即使前一例需要重跑，仍先核对后续已发布的病例。
    (tmp_path / "cases" / "one.json").write_text(json.dumps(make_ild_record_json(record_id="new")))
    monkeypatch.setattr(batch, "_require_reader", lambda: pytest.fail("预检前不应加载真实工具"))
    with pytest.raises(ValueError, match="不完整|不一致"):
        batch.main(cohort)
    assert len(published) == 2
