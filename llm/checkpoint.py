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
from schemas.mdd_state import AblationMode
from tools.ct_reader.cache import CTObservationRecord
from tools.ragflow.retrieve import RetrievalResult


class CompletedCall(BaseModel):
    owner: AblationMode | None = None
    output: dict[str, Any]
    metrics: LLMCallMetrics
    retrievals: list[RetrievalResult]
    probes: list[CTObservationRecord]

    def restore(self, output_type: type[BaseModel], deps: Any) -> BaseModel:
        result = output_type.model_validate(self.output)
        if self.retrievals:
            deps.retrieval_trace[:] = self.retrievals
        # 会话按观察顺序分配 CT 编号。用原问题命中视觉缓存，接续后续追问的编号。
        for probe in self.probes:
            current = deps.ct_session.ask(probe.prompt)
            if (current.obs_id, current.text) != (probe.obs_id, probe.text):
                raise ValueError("影像复核记录与原断点不一致，请全新运行。")
            deps.ct_trace.append(current)
        return result


class CallJournal:
    def __init__(
        self, directory: Path, mode: AblationMode | None, private_labels: frozenset[str]
    ):
        self.mode = mode
        self.private_labels = private_labels
        self.directory = directory
        self._counts: Counter[str] = Counter()
        self._lock = Lock()

    def next_path(self, label: str | None, *inputs: Any) -> Path:
        scope = self.mode if label in self.private_labels else None
        inputs = (scope, label, *inputs) if scope else (label, *inputs)
        digest = sha256(
            json.dumps(inputs, ensure_ascii=False, sort_keys=True).encode()
        ).hexdigest()
        # 同一轮中相同的输入也可能是独立的重复调用，按出现次序分别保存。
        with self._lock:
            self._counts[digest] += 1
            return self.directory / f"{digest}-{self._counts[digest]}.json"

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
        temporary.write_text(record.model_dump_json(), encoding="utf-8")
        temporary.replace(path)


current_journal: ContextVar[CallJournal | None] = ContextVar(
    "call_journal", default=None
)


@contextmanager
def checkpoint_calls(
    directory: Path,
    *,
    mode: AblationMode | None = None,
    private_labels: frozenset[str] = frozenset(),
) -> Iterator[None]:
    token = current_journal.set(CallJournal(directory, mode, private_labels))
    try:
        yield
    finally:
        current_journal.reset(token)
