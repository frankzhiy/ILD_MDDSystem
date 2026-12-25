"""初评按医生框架执行全胸与固定任务。复核另按团队问题取证。"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Literal, get_args

from pydantic import BaseModel, ConfigDict, Field

from agents.radiology_agent.observations import observe, source_ref
from schemas.ct_observation import VisualObservation
from tools.ct_input import CTStudySession
from tools.ct_metadata import is_usable_observation

_PROMPTS = Path(__file__).resolve().parent / "prompts"
ReadingTask = Literal[
    "quality", "distribution", "axial", "fibrosis", "parenchyma",
    "airways", "trapping", "cysts", "associated",
]


class SeriesSelection(BaseModel):
    """针对固定观察任务指定一套可用序列，其他任务沿用主序列。"""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    task: ReadingTask
    series_ref: str = Field(min_length=1)


def fixed_prompts() -> dict[str, str]:
    """按任务名绑定问题，避免增删或调整文件顺序时选序错位。"""
    rows = (_PROMPTS / "ct_pass1_probes.md").read_text(encoding="utf-8").splitlines()
    pairs = [row.split(": ", 1) for row in rows if row.strip()]
    tasks = dict(pairs)
    if (
        tuple(tasks) != get_args(ReadingTask)
        or len(pairs) != len(set(tasks.values()))
        or any(not question.strip() for question in tasks.values())
    ):
        raise ValueError("固定阅片任务或提示词不完整、重复或顺序有误")
    return tasks


def _overview() -> str:
    return (_PROMPTS / "ct_overview.md").read_text(encoding="utf-8").strip()


def read_fixed(
    session, routes: dict[str, str], progress: Callable[[str], None] | None = None,
) -> list[VisualObservation]:
    """全胸先行，同一序列连续调阅。未预设其他时相或体位。"""
    main = source_ref(session)
    prompts = fixed_prompts()
    plan = {task: routes.get(task, main) for task in prompts}
    if progress:
        progress("正在进行全胸 CT 视觉观察……")
    history = [observe(session, [], _overview(), overview=True)]
    for ref in dict.fromkeys([main, *plan.values()]):
        for task, selected in plan.items():
            if selected != ref:
                continue
            record = observe(session, history, prompts[task], series_ref=ref)
            if record.obs_id == history[-1].obs_id and record.failure_code == "grid_mismatch":
                history[-1].reused_fixed_tasks.append(task)
            else:
                history.append(record)
            if progress:
                progress(f"固定阅片 {task} {record.obs_id}")
    if isinstance(session, CTStudySession):
        session.release_reader()
    validate_fixed_reading(history)
    return history


def validate_fixed_reading(records: Sequence[VisualObservation]) -> int:
    """检查完整任务、序列及去重。返回实际固定观察条数，不含全胸和复用编号。"""
    if not records or records[0].kind != "overview" or records[0].prompt != _overview():
        raise ValueError("缺少固定阅片的全胸观察")
    prompts = fixed_prompts()
    tasks = {question: key for key, question in prompts.items()}
    main = records[0].series_ref
    groups: dict[str, list[str]] = {main: []}
    failed = set()
    for i, record in enumerate(records, 1):
        ref = record.series_ref
        if not ref or record.obs_id != f"CT{i}" or record.query_id:
            raise ValueError("固定阅片的序列、观察编号或问题归属有误")
        if not record.failure_code and record.reused_fixed_tasks:
            raise ValueError("只有无法载入的序列可复用失败编号")
        if i == 1:
            continue
        if record.kind != "probe" or record.prompt not in tasks or ref in failed:
            raise ValueError("初评出现未计划的图像调阅")
        if ref != records[i - 2].series_ref and ref in groups:
            raise ValueError("同一序列的固定任务应连续调阅")
        group = groups.setdefault(ref, [])
        group.append(tasks[record.prompt])
        if record.failure_code:
            if ref == main or not is_usable_observation(records[0]):
                raise ValueError("仅在全胸观察有效时允许保留辅助序列载入失败")
            failed.add(ref)
            group.extend(record.reused_fixed_tasks)
    performed = [task for group in groups.values() for task in group]
    if sorted(performed) != sorted(prompts) or any(
        group != [task for task in prompts if task in group] for group in groups.values()
    ):
        raise ValueError("初评固定任务缺失、重复或顺序异常")
    return len(records) - 1
