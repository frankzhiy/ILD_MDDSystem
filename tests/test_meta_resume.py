"""整目录丢失、按任务互斥及多进程重新检查。所有进程只接触合成资料和模型。"""

import multiprocessing
from pathlib import Path

import pytest

from mdd_orchestrator import batch, cli, meta_run, workflow
from schemas.protocol import GROUPS, PROTOCOL
from tests import test_meta_entry as entry
from tests.meta_fixtures import models
from tests.test_mdd_orchestrator_workflow import _role_configs, _StubRetriever


isolated = entry.isolated


@pytest.mark.parametrize("paired", [False, True])
def test_whole_case_deleted_never_resamples_on_resume_or_regular_run(isolated, monkeypatch, tmp_path, paired):
    calls = entry._offline(monkeypatch)
    args = [*isolated, "--no-dicom", "--limit", "1"] + (["--paired"] if paired else [])
    batch.main(args)
    key = entry._index(tmp_path)[0]["task_digest"]
    case_root = tmp_path / "out" / key[:16]
    case_root.rename(tmp_path / "moved")
    for restart in ([], ["--resume"]):
        with pytest.raises(ValueError, match="缺失"):
            batch.main([*args, *restart])
    assert calls == (list(GROUPS) if paired else ["full"])
    # 同一病例仍能显式另开单例，不得把单例误当成缺失的批次结果。
    cli.main(["03", *isolated, "--no-dicom", "--fresh"])
    with pytest.raises(ValueError, match="缺失"):
        batch.main([*args, "--resume"])
    (tmp_path / "moved").rename(case_root)
    before = calls.copy()
    batch.main([*args, "--resume"])
    assert calls == before


def test_lost_published_arm_while_other_arms_pending_is_not_a_fresh_run(isolated, monkeypatch, tmp_path):
    calls = entry._offline(monkeypatch)
    register = cli._append_local_case_index

    def stop(**kwargs):
        register(**kwargs)
        if kwargs["trace"].ablation_mode == "base":
            raise KeyboardInterrupt

    args = [*isolated, "--no-dicom", "--limit", "1", "--paired"]
    monkeypatch.setattr(cli, "_append_local_case_index", stop)
    with pytest.raises(KeyboardInterrupt):
        batch.main(args)
    monkeypatch.setattr(cli, "_append_local_case_index", register)
    folder = tmp_path / entry._index(tmp_path)[0]["output_dir"]
    folder.rename(tmp_path / "moved")
    with pytest.raises(ValueError, match="缺失"):
        batch.main([*args, "--resume"])
    assert calls == ["usual", "base"]
    (tmp_path / "moved").rename(folder)
    batch.main([*args, "--resume"])
    assert calls == list(GROUPS)


def test_removed_pending_for_started_case_is_not_an_unstarted_queue_entry(isolated, monkeypatch, tmp_path):
    def stop(**kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "run_mdd_workflow", stop)
    args = [*isolated, "--no-dicom"]
    with pytest.raises(KeyboardInterrupt):
        batch.main(args)
    pending, = (tmp_path / "out").glob(f"*/{PROTOCOL}/.pending/*/*")
    pending.rename(tmp_path / "moved")
    calls = entry._offline(monkeypatch)
    with pytest.raises(ValueError, match="缺失"):
        batch.main([*args, "--resume"])
    assert calls == []
    (tmp_path / "moved").rename(pending)
    batch.main([*args, "--resume"])
    assert calls == ["full", "full"]


def _worker(project: Path, number: int, variant: str, barrier, started):
    # spawn 不继承主进程的 monkeypatch。先替换路径和推理入口，再执行真实 CLI。
    cli._REPO_ROOT = project
    cli._DEFAULT_CASES_DIR = project / "cases"
    cli._DEFAULT_IMAGES_DIR = project / "images"
    cli.load_dotenv = lambda *a, **kw: True
    output = project / ("second" if variant == "roots" and number else "out")
    flags = ["--output-dir", str(output), "--no-dicom"]
    if number:
        flags.extend(["--protocol", PROTOCOL])
    calls = []

    def offline(**kwargs):
        calls.append(kwargs["case_views"].case_id)
        if variant == "interrupted":
            started.set()
        elif len(calls) == 1 and variant != "same":
            # 不同键、不同输出根或显式启动的单例应能同时进入推理。
            barrier.wait(timeout=20)
        return workflow.run_mdd_workflow(
            **kwargs, retriever=_StubRetriever(), role_models=models(), role_configs=_role_configs(),
        )

    cli.run_mdd_workflow = offline
    if variant == "singles":
        cli.main(["04" if number else "03", *flags, "--fresh"])
    else:
        cohort = project / "cohort.csv"
        if variant == "reverse" and number:
            cohort = project / "reverse.csv"
        register = meta_run.batch_identity

        def sync(*args, **kwargs):
            register(*args, **kwargs)
            # 强制两个进程都完成整批预检后才派发，重现两者均以为尚未启动的时序。
            barrier.wait(timeout=20)
            if variant == "interrupted" and number == 1:
                assert started.wait(timeout=20)

        meta_run.batch_identity = sync
        command = [*flags, "--cohort", str(cohort), "--limit", "2" if variant == "reverse" else "1"]
        if variant == "interrupted" and number == 0:
            def interrupt(**kwargs):
                raise KeyboardInterrupt

            cli._append_local_case_index = interrupt
            with pytest.raises(KeyboardInterrupt):
                batch.main(command)
        else:
            batch.main(command)
    (project / f"worker-{number}").write_text(",".join(calls))


@pytest.mark.parametrize("variant,expected", [
    ("same", ["03"]), ("interrupted", ["03"]), ("reverse", ["03", "04"]),
    ("roots", ["03", "03"]), ("singles", ["03", "04"]),
])
def test_processes_recheck_after_preflight_and_only_serialize_same_batch_task(
    isolated, tmp_path, variant, expected,
):
    (tmp_path / "reverse.csv").write_text("case_id,source_file\n04,04.json\n03,03.json\n")
    context = multiprocessing.get_context("spawn")
    barrier, started = context.Barrier(2), context.Event()
    workers = [context.Process(target=_worker, args=(tmp_path, i, variant, barrier, started)) for i in range(2)]
    try:
        for process in workers:
            process.start()
        for process in workers:
            process.join(35)
            assert process.exitcode == 0
    finally:
        for process in workers:
            if process.is_alive():
                process.kill()
                process.join()
    called = [case for i in range(2) for case in (tmp_path / f"worker-{i}").read_text().split(",") if case]
    rows = entry._index(tmp_path)
    assert sorted(called) == sorted(r["case_id"] for r in rows) == expected
    assert len({r["run_id"] for r in rows}) == len(expected)
    assert len(list(tmp_path.rglob("*_trace.json"))) == len(expected)
    assert not list(tmp_path.rglob(".pending/*/*"))
    if variant == "roots":
        assert {Path(r["output_dir"]).parts[0] for r in rows} == {"out", "second"}
        assert len({r["task_digest"] for r in rows}) == 1
