"""按本地清单顺序运行 ILD-MDD 会诊，默认有图、单组 full。"""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from contextlib import contextmanager
import csv
from pathlib import Path
import subprocess
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from intake.run import run_intake
from mdd_orchestrator import cli, meta_run
from schemas.protocol import PROTOCOL
from mdd_orchestrator.reporter import read_published_trace


def _require_reader() -> None:
    # 无 Metal 时原生 MLX 可能直接退出进程。先在独立进程加载一次，避免整批空耗 API。
    result = subprocess.run(
        [sys.executable, "-c", "from mlx_reason_ct.runtime import import_mlx; import_mlx()"],
        capture_output=True, text=True,
    )
    if result.returncode:
        details = result.stderr.strip().splitlines()
        reason = details[-1] if details else f"退出码 {result.returncode}"
        raise SystemExit(f"NV-Reason-CT 无法加载 MLX/Metal。请在可访问 GPU 的 ILD 环境中运行。{reason}")


@contextmanager
def _job_status(
    output: Path, key: str, case_id: str, arms: tuple[str, ...],
) -> Iterator[tuple[str | None, bool]]:
    """返回启动选项和是否仍需推理。调用方执行期间保留锁，任何时刻只持有一个病例的锁。"""
    root = output / PROTOCOL
    with meta_run.batch_slot(output.parent, key) as (execution, published):
        pending = cli._latest_pending(root / ".pending" / key)
        if execution and pending and pending.name != execution:
            raise ValueError("批次启动编号与已有断点不一致")
        if pending:
            execution = pending.name
        paired = len(arms) > 1
        done = {}
        for arm in arms:
            for directory in (root / arm).glob("*"):
                if not directory.is_dir() or directory.name.startswith(".staging-"):
                    continue
                trace = read_published_trace(directory, case_id, arm)
                meta_run.verify_trace(trace, digest=key, paired=paired)
                if execution and (trace.pair_id or trace.run_id) != (execution if paired else execution[:12]):
                    raise ValueError("批次产物与任务的运行编号不一致")
                if arm in done:
                    raise ValueError("同一批次任务的组有多份产物")
                done[arm] = trace.pair_id
        if published - done.keys() or (execution and not pending and not done):
            raise ValueError("已启动的批次任务缺失已发布产物或断点，禁止重新采样")
        if done and (len(set(done.values())) != 1 or (not pending and set(done) != set(arms))):
            raise ValueError("批次产物缺组或配对编号不一致，未找到可续跑的断点。")
        if done and not pending:
            print(f"保留已完成结果 {output}")
            yield None, False
        else:
            yield "--resume" if pending else "--fresh", set(done) != set(arms)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, default=cli._DEFAULT_CASES_DIR.parent / "cohort.csv")
    parser.add_argument("--output-dir", type=Path, default=cli._REPO_ROOT / "outputs/mdd_batch")
    cli._add_experiment_args(parser)
    parser.add_argument("--limit", type=int, help="仅运行清单前 N 例。")
    parser.add_argument("--no-dicom", action="store_true", help="明确整批无图运行。")
    parser.add_argument("--resume", action="store_true", help="仅续跑相同清单及条件，可扩大 --limit。")
    args = parser.parse_args(argv)
    budget = cli._experiment_budget(parser, args)
    mode, arms = cli._experiment_groups(parser, args)
    if args.limit is not None and args.limit < 1:
        parser.error("--limit 必须为正数。")
    cli.load_dotenv(cli._REPO_ROOT / ".env", override=False)
    with args.cohort.open(encoding="utf-8-sig", newline="") as fp:
        rows = list(csv.DictReader(fp))[:args.limit]
    if not rows:
        parser.error("病例清单为空。")

    jobs = []
    keys = []
    seen_cases, seen_files = set(), set()
    for row in rows:
        case_id = (row.get("case_id") or "").strip()
        name = (row.get("source_file") or "").strip()
        if not case_id or not name:
            parser.error("病例清单每行必须有研究编号和文件名。")
        source = cli._resolve_case_file(name)
        if case_id in seen_cases or source.resolve() in seen_files:
            parser.error("病例清单有重复编号或重复文件，请核对。")
        seen_cases.add(case_id)
        seen_files.add(source.resolve())
        image = None if args.no_dicom else cli._find_matching_dicom(source)
        if not args.no_dicom and not image:
            parser.error(f"{case_id} 未匹配到影像。已停止，补齐后可重新运行。")
        case, _ = cli._load_input(source, dicom_path=image, case_id_override=case_id)
        if case is not None:
            run_intake(case)
        key = cli._checkpoint_root(
            args.output_dir, source, image, case_id, mode, args.max_rounds,
            args.max_ct_probes, budget=budget,
        ).name
        keys.append(key)
        output = args.output_dir / key[:16]
        # 先完整预检清单，后面的损坏也必须在第一例调用前发现。
        with _job_status(output, key, case_id, arms) as (restart, _):
            if restart:
                jobs.append((case_id, source, image, output, key))

    flags = ["--paired"] if mode == "paired" else ["--mode", mode]
    if args.pair:
        flags = ["--pair", *arms]
    for name in cli._LIMIT_NAMES:
        if (value := getattr(args, name)) is not None:
            flags += ["--" + name.replace("_", "-"), str(value)]
    meta_run.batch_identity(args.output_dir, args.cohort, keys, resume=args.resume)
    for method in args.disable_strategy:
        flags += ["--disable-strategy", method]
    reader_checked = False
    for pos, (case_id, source, image, output, key) in enumerate(jobs, 1):
        # 预检后可能已有其它进程发布或中断。持锁重查后再选择跳过、续跑或首次启动。
        with _job_status(output, key, case_id, arms) as (restart, needs_work):
            if not restart:
                continue
            if image and needs_work and not reader_checked:
                _require_reader()
                reader_checked = True
            print(f"\n[{pos}/{len(jobs)}] {case_id}  {mode}", flush=True)
            image_flags = ["--dicom", str(image)] if image else ["--no-dicom"]
            cli.main([
                str(source), "--case-id", case_id, *image_flags,
                "--output-dir", str(output), *flags, restart,
            ], expected_digest=key)
    print(f"\n共 {len(rows)} 例会诊完成。结果目录 {args.output_dir}")


if __name__ == "__main__":
    main()
