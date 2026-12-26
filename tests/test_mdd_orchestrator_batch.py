"""有图批量预检、跨病例隔离和按组恢复，使用合成影像会话。"""

import json

import pytest

from mdd_orchestrator import batch, cli
from schemas.protocol import GROUPS
from tests import test_meta_entry as entry

isolated = entry.isolated


@pytest.fixture
def cohort(isolated, tmp_path, monkeypatch):
    for case in ("03", "04"):
        (tmp_path / "images" / case).mkdir(parents=True)
    monkeypatch.setattr(batch, "_require_reader", lambda: None)
    return isolated


@pytest.mark.parametrize("paired", [False, True])
def test_image_batch_restores_interrupted_case_and_isolates_runs(cohort, monkeypatch, paired):
    entry._offline(monkeypatch)
    run = cli.run_mdd_workflow
    starts = []

    def capture(**kw):
        case = kw["case_views"].case_id
        assert kw["case_views"].radiology_view.hrct_dicom_path
        pair = kw["paired"]
        starts.append((case, kw["ablation_mode"], pair.pair_id if pair else None,
                       kw["ct_config"].cache_dir, kw["ct_quant_config"].cache_dir))
        if len(starts) == (3 if paired else 2):
            raise RuntimeError("模拟批次中断")
        return run(**kw)

    monkeypatch.setattr(cli, "run_mdd_workflow", capture)
    args = [*cohort, "--paired"] if paired else cohort
    with pytest.raises(RuntimeError, match="批次中断"):
        batch.main(args)
    batch.main(args)
    if paired:
        assert [mode for case, mode, *_ in starts if case == "03"] == [
            "usual", "base", "feedback", "feedback", "compare", "full",
        ]
        assert [mode for case, mode, *_ in starts if case == "04"] == list(GROUPS)
        assert len({run[2:] for run in starts if run[0] == "03"}) == 1
        assert len({run[2:] for run in starts}) == 2
    else:
        assert [start[:2] for start in starts] == [("03", "full"), ("04", "full"), ("04", "full")]
        assert starts[1] == starts[2]
    assert len({run[3] for run in starts}) == len({run[4] for run in starts}) == 2
    batch.main([*cohort, "--mode", "base"])
    assert starts[-2][3] != starts[0][3] and starts[-2][4] != starts[0][4]
    count = len(starts)
    monkeypatch.setattr(batch, "_require_reader", lambda: pytest.fail("已完成的批次无需加载 GPU"))
    batch.main([*args, "--resume"])
    assert len(starts) == count


def test_selected_pair_resumes_only_missing_group(cohort, tmp_path, monkeypatch):
    calls = entry._offline(monkeypatch)
    run = cli.run_mdd_workflow

    def interrupt(**kwargs):
        if kwargs["ablation_mode"] == "full":
            raise KeyboardInterrupt
        return run(**kwargs)

    args = [*cohort, "--pair", "usual", "full", "--limit", "1"]
    monkeypatch.setattr(cli, "run_mdd_workflow", interrupt)
    with pytest.raises(KeyboardInterrupt):
        batch.main(args)
    for flags in (["--paired"], ["--pair", "full", "usual"], ["--mode", "usual"]):
        with pytest.raises(ValueError, match="批量断点"):
            batch.main([*cohort, *flags, "--resume"])
    monkeypatch.setattr(cli, "run_mdd_workflow", run)
    batch.main([*args, "--resume"])
    batch.main([*args, "--resume"])
    first, second = entry._index(tmp_path)
    assert calls == ["usual", "full"]
    assert first["pair_id"] == second["pair_id"] != ""
    assert first["run_id"] != second["run_id"]
    with pytest.raises(SystemExit):
        batch.main([*cohort, "--pair", "full", "full"])


def test_batch_requires_images(cohort, monkeypatch):
    monkeypatch.setattr(cli, "_find_matching_dicom", lambda path: None)
    with pytest.raises(SystemExit):
        batch.main(cohort)


@pytest.mark.parametrize("row", ["03,04.json", "04,03.json", "04,missing.json", ",04.json"])
def test_batch_rejects_an_invalid_later_row_before_running(cohort, tmp_path, monkeypatch, row):
    (tmp_path / "cohort.csv").write_text(f"case_id,source_file\n03,03.json\n{row}\n")
    monkeypatch.setattr(batch, "_require_reader", lambda: pytest.fail("清单未通过前不应启动工具"))
    with pytest.raises((SystemExit, FileNotFoundError)):
        batch.main(cohort)


@pytest.mark.parametrize("damage", ["missing", "clinical", "research"])
def test_invalid_later_publication_blocks_all_new_calls(cohort, monkeypatch, damage, tmp_path):
    calls = entry._offline(monkeypatch)
    batch.main(cohort)
    folder = tmp_path / entry._index(tmp_path)[-1]["output_dir"]
    if damage == "missing":
        (folder / "clinical.html").unlink()
    else:
        name = "clinical.html" if damage == "clinical" else f"{folder.name}.html"
        (folder / name).write_text("未完整发布的报告")
    # 第一例资料已变更，仍须在任何推理前先发现第二例报告损坏。
    first = tmp_path / "cases/03.json"
    first.write_text(json.dumps(json.loads(first.read_bytes()), indent=2))
    monkeypatch.setattr(batch, "_require_reader", lambda: pytest.fail("预检前不应加载真实工具"))
    with pytest.raises(ValueError, match="不完整|不一致"):
        batch.main(cohort)
    assert calls == ["full", "full"]
