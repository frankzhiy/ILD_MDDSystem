"""合并前核查。只用当前组已经共享的署名与真实回执，不读取旧裁决。"""

import json
from pathlib import Path

from pydantic_ai import Agent, ModelRetry, UsageLimits

from agents.specialist_runtime import managed_specialist_model, reference_choices
from llm.client import run_agent_sync
from schemas.process_review import ChangeReview, DissentReview, Passage, ProcessReview, references
from schemas.process_review import change_sources as change_sources, current_sources as current_sources


def bind(review: DissentReview | ChangeReview, records: dict[str, Passage]) -> ProcessReview:
    if isinstance(review, ChangeReview):
        roles = sorted({r.role for r in records.values() if r.phase == "event"})
        if sorted(row.role for row in review.changes) != roles:
            raise ModelRetry(f"需要按收到复议的科室各核对一次 {roles}")
        rows = review.changes
        data = {"reconsideration": review}
    else:
        rows = [review.disagreement] if review.disagreement else []
        data = {"dissent": review}
    keys = {key for row in rows for key in references(row)}
    if keys - records.keys():
        raise ModelRetry(f"请核对这些不存在的发言编号 {sorted(keys - records.keys())}")
    try:
        return ProcessReview(passages={k: records[k] for k in sorted(keys)}, **data)
    except ValueError as exc:
        raise ModelRetry(str(exc)) from exc


def review_sources(records: dict[str, Passage], kind: str, *, model=None, config=None, on_progress=None):
    if kind == "B":
        output = DissentReview
        prompt = "dissent.md"
        if len({r.role for r in records.values()}) < 2:
            return bind(DissentReview(disagreement=None, limits="可核对发言不足两科"), records)
        choices = [reference_choices("left", "right", choices=records)]
    elif kind == "C":
        output = ChangeReview
        prompt = "changes.md"
        if not records:
            return bind(ChangeReview(changes=[], limits="未发生追加复议，无前后回执可核对"), records)
        choices = [
            reference_choices(phase, choices=[k for k, r in records.items() if r.phase == phase])
            for phase in ("before", "event", "after")
        ]
    else:
        raise ValueError("未知过程核查")
    with managed_specialist_model("independent", model, config) as (resolved, params):
        agent = Agent(
            resolved, output_type=output, retries=params.max_retries, capabilities=choices,
            system_prompt=Path(__file__).with_name("prompts").joinpath(prompt).read_text(),
        )

        @agent.output_validator
        def check(result):
            bind(result, records)
            return result

        result = run_agent_sync(
            agent, json.dumps({k: r.text for k, r in records.items()}, ensure_ascii=False),
            usage_limits=UsageLimits(request_limit=params.max_retries + 1),
            model_settings=params.model_settings(), label=f"independent:process:{kind}", on_progress=on_progress,
        ).output
    return bind(result, records)
