"""CT 视觉与定量缓存清理入口（支持 VS Code 直接点击运行或命令行参数调用）。"""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import sys
from typing import Literal

# 支持直接在 VS Code 点击运行或 python mdd_orchestrator/clear_cache.py 启动
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from configs.ct_quant_config import load_ct_quant_config
from configs.ct_reader_config import load_ct_reader_config

CacheTarget = Literal["all", "ct_reader", "ct_quant"]
_TARGET_LABELS: dict[str, str] = {
    "ct_reader": "视觉缓存 (ct_reader)",
    "ct_quant": "定量缓存 (ct_quant)",
}


def _cache_stats(cache_dir: Path | None) -> tuple[int, int]:
    """返回缓存目录下的顶层条目数与总字节数。"""
    if cache_dir is None or not cache_dir.is_dir():
        return 0, 0
    entries = list(cache_dir.iterdir())
    total_bytes = sum(
        p.stat().st_size for p in cache_dir.rglob("*") if p.is_file()
    )
    return len(entries), total_bytes


def _format_size(num_bytes: int) -> str:
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024**2:
        return f"{num_bytes / 1024:.1f} KB"
    if num_bytes < 1024**3:
        return f"{num_bytes / (1024**2):.1f} MB"
    return f"{num_bytes / (1024**3):.2f} GB"


def clear_cache_dir(cache_dir: Path | None) -> tuple[int, int]:
    """清空指定缓存目录下的所有内容，保留目录本身（不触碰其他产物目录）。"""
    if cache_dir is None or not cache_dir.is_dir():
        return 0, 0
    entries = list(cache_dir.iterdir())
    removed_bytes = sum(
        p.stat().st_size for p in cache_dir.rglob("*") if p.is_file()
    )
    for entry in entries:
        if entry.is_dir() and not entry.is_symlink():
            shutil.rmtree(entry)
        else:
            entry.unlink()
    return len(entries), removed_bytes


def clear_caches(
    target: CacheTarget = "all",
    *,
    ct_reader_dir: Path | None = None,
    ct_quant_dir: Path | None = None,
) -> dict[str, tuple[int, int]]:
    """按目标清理 ct_reader / ct_quant 缓存目录，返回各自删除的 (条目数, 字节数)。"""
    reader_dir = ct_reader_dir if ct_reader_dir is not None else load_ct_reader_config().cache_dir
    quant_dir = ct_quant_dir if ct_quant_dir is not None else load_ct_quant_config().cache_dir
    selected: list[tuple[str, Path | None]] = []
    if target in ("all", "ct_reader"):
        selected.append(("ct_reader", reader_dir))
    if target in ("all", "ct_quant"):
        selected.append(("ct_quant", quant_dir))
    return {name: clear_cache_dir(path) for name, path in selected}


def _prompt_target(reader_dir: Path | None, quant_dir: Path | None) -> CacheTarget:
    reader_count, reader_bytes = _cache_stats(reader_dir)
    quant_count, quant_bytes = _cache_stats(quant_dir)
    print("\n=== 当前 CT 缓存状态（不影响 outputs/mdd/ 与 outputs/radiology_demo/）===")
    print(f"  1. 仅清除{_TARGET_LABELS['ct_reader']}  [{reader_dir or '未配置'} | {reader_count} 项 | {_format_size(reader_bytes)}]")
    print(f"  2. 仅清除{_TARGET_LABELS['ct_quant']}  [{quant_dir or '未配置'} | {quant_count} 项 | {_format_size(quant_bytes)}]")
    print("  3. 全部清除")

    mapping: dict[str, CacheTarget] = {"1": "ct_reader", "2": "ct_quant", "3": "all"}
    while True:
        raw = input("请选择要清除的缓存 [默认 3: 全部清除] > ").strip()
        if not raw:
            return "all"
        if raw in mapping:
            return mapping[raw]
        print("请输入 1、2 或 3。")


def _prompt_confirm(target: CacheTarget) -> bool:
    label = (
        "视觉与定量全部缓存"
        if target == "all"
        else _TARGET_LABELS[target]
    )
    while True:
        raw = input(f"确认清除{label}？[Y/n] > ").strip().lower()
        if not raw or raw in {"y", "yes", "是"}:
            return True
        if raw in {"n", "no", "否"}:
            return False
        print("请输入 y 或 n。")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Clear CT visual (ct_reader) and/or quantitative (ct_quant) disk caches."
    )
    parser.add_argument(
        "--target",
        choices=("all", "ct_reader", "ct_quant"),
        default=None,
        help="Cache target to clear (omit in interactive terminal for menu).",
    )
    parser.add_argument(
        "-y",
        "--yes",
        action="store_true",
        help="Skip confirmation prompt.",
    )
    args = parser.parse_args(argv)

    reader_dir = load_ct_reader_config().cache_dir
    quant_dir = load_ct_quant_config().cache_dir

    if args.target is None:
        if not sys.stdin.isatty():
            parser.error("非交互式终端下请指定 --target {all,ct_reader,ct_quant}。")
        target = _prompt_target(reader_dir, quant_dir)
        if not args.yes and not _prompt_confirm(target):
            print("已取消清理。")
            return
    else:
        target = args.target
        if not args.yes and sys.stdin.isatty() and not _prompt_confirm(target):
            print("已取消清理。")
            return

    results = clear_caches(
        target,
        ct_reader_dir=reader_dir,
        ct_quant_dir=quant_dir,
    )
    print("\n=== 缓存清理完成 ===")
    for name, (count, size) in results.items():
        print(f"  - {_TARGET_LABELS[name]}：已清理 {count} 项（释放 {_format_size(size)}）")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n操作已中断。")
