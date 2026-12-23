"""按本地病例清单顺序运行完整有图会诊。VS Code 点击运行默认 A+B+C。"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import subprocess
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from intake.run import run_intake
from mdd_orchestrator import cli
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


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, default=cli._DEFAULT_CASES_DIR.parent / "cohort.csv")
    parser.add_argument("--output-dir", type=Path, default=cli._REPO_ROOT / "outputs/mdd_batch")
    experiment = parser.add_mutually_exclusive_group()
    experiment.add_argument("--mode", choices=cli._ABLATION_MODES, default="A+B+C")
    experiment.add_argument("--paired", dest="mode", action="store_const", const="paired")
    args = parser.parse_args(argv)
    with args.cohort.open(encoding="utf-8-sig", newline="") as fp:
        rows = list(csv.DictReader(fp))
    if not rows:
        parser.error("病例清单为空。")

    arms = cli._ABLATION_MODES if args.mode == "paired" else (args.mode,)
    jobs = []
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
        image = cli._find_matching_dicom(source)
        if not image:
            parser.error(f"{case_id} 未匹配到影像。已停止，补齐后可重新运行。")
        case, _ = cli._load_input(source, dicom_path=image, case_id_override=case_id)
        if case is not None:
            run_intake(case)
        key = cli._checkpoint_root(args.output_dir, source, image, case_id, args.mode, 2, None).name
        output = args.output_dir / key[:16]
        pending = cli._latest_pending(output / ".pending" / key)
        if not pending:
            published = {}
            for arm in arms:
                for directory in (output / arm).glob("*"):
                    if directory.is_dir() and not directory.name.startswith("."):
                        trace = read_published_trace(directory, case_id, arm)
                        published.setdefault(trace.pair_id, set()).add(arm)
            if published:
                if len(published) != 1 or not all(
                    set(arms) == done and bool(pair) == (args.mode == "paired")
                    for pair, done in published.items()
                ):
                    raise ValueError("批次产物缺组或配对编号不一致，未找到可续跑的断点。")
                print(f"保留已完成结果 {output}")
                continue
        jobs.append((case_id, source, image, output, pending))

    if jobs:
        _require_reader()
    for pos, (case_id, source, image, output, pending) in enumerate(jobs, 1):
        print(f"\n[{pos}/{len(jobs)}] {case_id}  {args.mode}", flush=True)
        flags = ["--paired"] if args.mode == "paired" else ["--mode", args.mode]
        cli.main([
            str(source), "--case-id", case_id, "--dicom", str(image),
            "--output-dir", str(output), *flags, "--resume" if pending else "--fresh",
        ])
    print(f"\n共 {len(rows)} 例会诊完成。结果目录 {args.output_dir}")


if __name__ == "__main__":
    main()
