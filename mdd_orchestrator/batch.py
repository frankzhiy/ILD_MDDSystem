"""按本地病例清单顺序运行完整有图会诊。VS Code 点击运行默认 A+B+C。"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import subprocess
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mdd_orchestrator import cli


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

    ready = False
    arms = cli._ABLATION_MODES if args.mode == "paired" else (args.mode,)
    for pos, row in enumerate(rows, 1):
        case_id = row["case_id"].strip()
        print(f"\n[{pos}/{len(rows)}] {case_id}  {args.mode}", flush=True)
        source = cli._resolve_case_file(row["source_file"])
        image = cli._find_matching_dicom(source)
        if not image:
            parser.error(f"{case_id} 未匹配到影像。已停止，补齐后可重新运行。")
        key = cli._checkpoint_root(args.output_dir, source, image, case_id, args.mode, 2, None).name
        output = args.output_dir / key[:16]
        pending = cli._latest_pending(output / ".pending" / key)
        if not pending and all(any((output / arm).glob("*/*_trace.json")) for arm in arms):
            print(f"保留已完成结果 {output}")
            continue
        if not ready:
            _require_reader()
            ready = True
        flags = ["--paired"] if args.mode == "paired" else ["--mode", args.mode]
        cli.main([
            str(source), "--case-id", case_id, "--dicom", str(image),
            "--output-dir", str(output), *flags, "--resume" if pending else "--fresh",
        ])
    print(f"\n共 {len(rows)} 例会诊完成。结果目录 {args.output_dir}")


if __name__ == "__main__":
    main()
