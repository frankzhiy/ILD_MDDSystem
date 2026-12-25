"""会诊任务身份、异常留痕和私有索引。仅任务摘要进入公开产物。"""

from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
import csv
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile
import time
from typing import Iterator
from uuid import uuid4, uuid5, UUID

from schemas.protocol import GROUPS, PROTOCOL
from schemas.mdd_decision import MDDTrace


@contextmanager
def _exclusive(directory: Path, *, wait: bool = False) -> Iterator[None]:
    """在项目运行平台上使用进程锁，异常退出自动释放。"""
    import fcntl

    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
        except BlockingIOError:
            raise RuntimeError("该任务仍在运行，请勿并行续跑同一断点") from None
        yield
    finally:
        os.close(fd)


# 仅批量入口设置。显式单例即使有相同摘要也可另开一次独立实验。
_batch_slot: ContextVar[Path | None] = ContextVar("batch_slot", default=None)


@contextmanager
def batch_slot(output: Path, digest: str) -> Iterator[tuple[str | None, set[str]]]:
    """按输出根和完整任务摘要互斥。回执不放在病例目录内，整例丢失也可识别。"""
    slot = output / PROTOCOL / ".batches" / digest
    slot.mkdir(mode=0o700, parents=True, exist_ok=True)
    with _exclusive(slot, wait=True):
        starts = list(slot.glob("*.started"))
        if len(starts) > 1:
            raise ValueError("同一批次任务登记了多个启动编号")
        execution = starts[0].stem if starts else None
        published = {arm for arm in GROUPS if (slot / arm).is_file()}
        token = _batch_slot.set(slot)
        try:
            yield execution, published
        finally:
            _batch_slot.reset(token)


@contextmanager
def task(directory: Path, *, resume: bool, mode: str) -> Iterator[dict[str, str]]:
    """在派发前持久化一次启动的身份。失败时只记录错误种类和已知消耗。"""
    if not resume:
        directory.mkdir(mode=0o700, parents=True)
    with _exclusive(directory):
        if UUID(directory.name).hex != directory.name or directory.is_symlink():
            raise ValueError("断点目录不合法")
        identity = dict(protocol=PROTOCOL, task_digest=directory.parent.name,
                        execution=directory.name, mode=mode)
        marker = directory / "task"
        if resume:
            if not marker.is_file() or json.loads(marker.read_bytes()) != identity:
                raise ValueError("断点与任务身份不一致")
        else:
            marker.write_text(json.dumps(identity), encoding="utf-8")
        # 已有可恢复的 task 文件后、首次付费调用前才算启动。文件名只含随机编号。
        if slot := _batch_slot.get():
            if slot.name != directory.parent.name:
                raise ValueError("批次启动与任务摘要不一致")
            (slot / f"{directory.name}.started").touch(exist_ok=True)
        start = time.perf_counter()
        progress: dict[str, str] = {}
        try:
            yield progress
        except (Exception, KeyboardInterrupt) as exc:
            totals: Counter[str] = Counter()
            for path in directory.glob("*.json"):
                try:
                    call = json.loads(path.read_bytes())["metrics"]
                    totals.update({name: int(call[name]) for name in (
                        "requests", "tool_calls", "retries", "input_tokens", "output_tokens",
                        "reasoning_tokens", "cache_read_tokens",
                    )})
                    totals["successful_calls"] += 1
                except (KeyError, TypeError, ValueError, OSError):
                    totals["unreadable_checkpoints"] += 1
            failure = dict(identity, **progress, error_type=type(exc).__name__,
                           timestamp=datetime.now(timezone.utc).isoformat(),
                           elapsed_seconds=round(time.perf_counter() - start, 3),
                           cumulative_completed_usage=dict(totals))
            if failed_call := getattr(exc, "mdd_failed_call", None):
                failure["failed_call"] = failed_call
            failures = directory.parents[2] / ".failures"
            failures.mkdir(mode=0o700, exist_ok=True)
            path = failures / f"{directory.name}-{uuid4().hex}.json"
            path.write_text(json.dumps(failure, indent=2), encoding="utf-8")
            raise
        else:
            shutil.rmtree(directory)


def verify_trace(trace: MDDTrace, *, digest: str, paired: bool) -> None:
    """五份产物读回后再核对实验条件与配对归属。"""
    if (trace.protocol != PROTOCOL or trace.task_digest != digest
            or trace.ablation_mode not in GROUPS or bool(trace.pair_id) != paired):
        raise ValueError("已发布记录与当前任务的协议、条件或配对身份不一致")
    if trace.pair_id and uuid5(UUID(trace.pair_id), trace.ablation_mode).hex[:12] != trace.run_id:
        raise ValueError("配对组的独立运行编号不一致")


def index(directory: Path, trace: MDDTrace, source: Path, record_id: str, output: str) -> Path:
    """按运行编号幂等登记私有索引，冲突时保留原记录。"""
    if slot := _batch_slot.get():
        if trace.task_digest != slot.name:
            raise ValueError("已发布记录与批次摘要不一致")
        (slot / trace.ablation_mode).touch(exist_ok=True)
    path = directory / f"case_run_index_{PROTOCOL}.csv"
    row = {
        "protocol": PROTOCOL, "timestamp": trace.timestamp, "ablation_mode": trace.ablation_mode,
        "case_id": trace.case_id, "source_file": source.name, "source_record_id": record_id,
        "final_stage": str(trace.decision.final_stage), "run_id": trace.run_id,
        "pair_id": trace.pair_id or "", "task_digest": trace.task_digest, "output_dir": output,
    }
    with _exclusive(directory, wait=True):
        rows = []
        if path.exists():
            with path.open(encoding="utf-8-sig", newline="") as fp:
                reader = csv.DictReader(fp)
                if reader.fieldnames != list(row):
                    raise ValueError("本地索引字段不一致")
                rows = list(reader)
            existing = [r for r in rows if r["run_id"] == trace.run_id]
            if existing:
                if existing != [row]:
                    raise ValueError("本地索引已有冲突的运行记录")
                return path
        with NamedTemporaryFile(mode="w", dir=directory, encoding="utf-8-sig",
                                newline="", delete=False) as fp:
            writer = csv.DictWriter(fp, fieldnames=list(row))
            writer.writeheader()
            writer.writerows([*rows, row])
        Path(fp.name).replace(path)
    return path


def batch_identity(output: Path, cohort: Path, keys: list[str], *, resume: bool) -> None:
    """允许同一清单从前几例扩大到全量。显式续跑不可悄悄更换已启动的任务。"""
    directory = output / PROTOCOL / ".batches"
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    name = sha256(cohort.read_bytes()).hexdigest() + "-" + keys[0]
    manifest = directory / name
    with _exclusive(directory, wait=True):
        previous = json.loads(manifest.read_bytes()) if manifest.exists() else []
        size = min(len(previous), len(keys))
        if resume and (not previous or previous[:size] != keys[:size]):
            raise ValueError("未找到与清单及已启动条件一致的批量断点")
        if len(keys) > len(previous) or previous[:size] != keys[:size]:
            tmp = manifest.with_suffix(".tmp")
            tmp.write_text(json.dumps(keys), encoding="utf-8")
            tmp.replace(manifest)
