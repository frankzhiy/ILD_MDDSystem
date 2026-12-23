"""有图批量会诊使用与单例相同的工作流，按病例和实验条件续跑。"""

import json
from pathlib import Path

import pytest

from mdd_orchestrator import batch, cli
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
        directory = kw["output_dir"] / mode / case_id
        directory.mkdir(parents=True)
        (directory / f"{case_id}_trace.json").write_text(trace.model_dump_json())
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
        trace = _fake_trace(case)
        trace.run_id = pair.run_id(arm)
        trace.pair_id = pair.pair_id
        trace.decision.ablation_mode = trace.ablation_mode = arm
        directory = kw["output_dir"] / arm / f"{case}_{trace.run_id}"
        directory.mkdir(parents=True)
        (directory / f"{directory.name}_trace.json").write_text(trace.model_dump_json())
        return trace, directory

    monkeypatch.setattr(cli, "run_mdd_workflow", run)
    with pytest.raises(RuntimeError, match="配对中断"):
        batch.main([*cohort, "--paired"])
    batch.main([*cohort, "--paired"])
    batch.main([*cohort, "--paired"])
    assert [arm for case, arm, *_ in calls if case == "P01"] == ["A", "A+B", "A+C", "A+C", "A+B+C"]
    assert [arm for case, arm, *_ in calls if case == "P02"] == list(cli._ABLATION_MODES)
    assert len({c[2:] for c in calls[:5]}) == 1
    assert len({c[2:] for c in calls}) == 2
