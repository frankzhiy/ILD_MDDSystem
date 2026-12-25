"""一次未完成会诊的本地断点。仅保存已成功的结构化调用和实际工具留痕。"""

from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from hashlib import sha256
import json
from pathlib import Path
from threading import Lock
from typing import Any, Iterator

from pydantic import BaseModel

from schemas.mdd_decision import LLMCallMetrics
from schemas.protocol import AblationMode, GROUPS, SHARED_CALLS
from schemas.ct_observation import VisualObservation
from tools.ragflow.retrieve import RetrievalResult

_shared_scope = ContextVar("shared_scope", default=False)


@contextmanager
def shared_calls() -> Iterator[None]:
    """仅允许在可共享的工作流节点内读取同配对的白名单调用。"""
    token = _shared_scope.set(True)
    try:
        yield
    finally:
        _shared_scope.reset(token)


class CompletedCall(BaseModel):
    owner: AblationMode
    output: dict[str, Any]
    metrics: LLMCallMetrics
    retrievals: list[RetrievalResult]
    probes: list[VisualObservation]

    def restore(self, output_type: type[BaseModel], deps: Any) -> BaseModel:
        result = output_type.model_validate(self.output)
        if self.retrievals:
            deps.retrieval_trace[:] = self.retrievals
        # 已通过输入和契约指纹核对。仅恢复已保存的回答，不能在恢复时重新推理。
        if self.probes:
            deps.restore_observations(self.probes)
        return result


class CallJournal:
    def __init__(self, directory: Path, mode: AblationMode, shared_labels: frozenset[str]):
        if mode not in GROUPS or not shared_labels <= SHARED_CALLS:
            raise ValueError("断点的组别或共享范围无效")
        self.mode = mode
        self.shared_labels = shared_labels
        self.directory = directory
        self._counts: Counter = Counter()
        self._lock = Lock()
        self._slots: dict[Path, str] = {}
        self._ledger = directory / "calls"
        self._completed = {}
        if self._ledger.exists():
            self._completed = json.loads(self._ledger.read_bytes())
            if any(Path(name).name != name or not (directory / name).is_file()
                   for name in self._completed.values()):
                raise ValueError("已登记的成功调用缺失，禁止重新采样")

    def _shared(self, label: str | None) -> bool:
        return _shared_scope.get() and label in self.shared_labels

    def next_path(self, label: str | None, *inputs: Any) -> Path:
        scope = None if self._shared(label) else self.mode
        inputs = (scope, label, *inputs) if scope else (label, *inputs)
        inputs = (self.directory.parent.name, self.directory.name, *inputs)
        digest = sha256(
            json.dumps(inputs, ensure_ascii=False, sort_keys=True).encode()
        ).hexdigest()
        # 同一轮中相同的输入也可能是独立的重复调用，按出现次序分别保存。
        with self._lock:
            self._counts[digest] += 1
            path = self.directory / f"{digest}-{self._counts[digest]}.json"
            # 各角色可并行。按组别、共享范围和角色分别核对本组已成功的第几次调用。
            key = (self.mode, scope, label)
            self._counts[key] += 1
            slot = json.dumps([*key, self._counts[key]])
            if self._completed.get(slot, path.name) != path.name:
                raise ValueError("已完成调用的输入或权限发生变化，禁止覆盖断点")
            self._slots[path] = slot
            return path

    def read(self, path: Path, label: str | None) -> CompletedCall:
        raw = json.loads(path.read_bytes())
        checksum = raw.pop("checksum", None)
        if checksum != _checksum(path, raw):
            raise ValueError("调用断点内容与任务或输入摘要不一致")
        record = CompletedCall.model_validate(raw)
        if record.metrics.label != (label or "agent") or (record.owner != self.mode and not self._shared(label)):
            raise ValueError("调用断点的来源组或任务身份不匹配")
        return record

    def save(
        self, path: Path, result: BaseModel, metrics: LLMCallMetrics, deps: Any
    ) -> None:
        record = CompletedCall(
            owner=self.mode,
            output=result.model_dump(mode="json"),
            metrics=metrics,
            retrievals=getattr(deps, "retrieval_trace", []),
            probes=getattr(deps, "ct_trace", [])
            if getattr(deps, "ct_session", None)
            else [],
        )
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        raw = record.model_dump(mode="json")
        raw["checksum"] = _checksum(path, raw)
        temporary.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
        temporary.replace(path)
        with self._lock:
            self._completed[self._slots[path]] = path.name
            tmp = self._ledger.with_suffix(".tmp")
            tmp.write_text(json.dumps(self._completed), encoding="utf-8")
            tmp.replace(self._ledger)


def _checksum(path: Path, record: dict[str, Any]) -> str:
    return sha256(json.dumps([path.name, record], sort_keys=True).encode()).hexdigest()


current_journal: ContextVar[CallJournal | None] = ContextVar(
    "call_journal", default=None
)


@contextmanager
def checkpoint_calls(
    directory: Path,
    *,
    mode: AblationMode = "full",
    shared_labels: frozenset[str] = frozenset(),
) -> Iterator[None]:
    token = current_journal.set(CallJournal(directory, mode, shared_labels))
    try:
        yield
    finally:
        current_journal.reset(token)
