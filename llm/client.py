"""pydantic-ai 模型客户端的唯一构建入口。"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterable, Callable, Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict
import copy
from threading import Lock
import time
from typing import Any, TypeVar
import warnings

from openai import AsyncOpenAI
from pydantic_ai import Agent, ModelSettings, RunContext, UsageLimits
from pydantic_ai.agent import AgentRunResult
from pydantic_ai.exceptions import (
    ModelAPIError,
    ModelConnectionError,
    ModelHTTPError,
    ModelOverloadedError,
    ModelRateLimitError,
    ModelServerError,
    ModelTimeoutError,
    ModelUnavailableError,
)
from pydantic_ai.messages import (
    AgentStreamEvent,
    FunctionToolCallEvent,
    FunctionToolResultEvent,
    ModelMessage,
    ModelRequest,
    OutputToolResultEvent,
    PartStartEvent,
)
from pydantic_ai.models.function import FunctionModel
from pydantic_ai.models.openai import OpenAIChatModel, OpenAIResponsesModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.providers.ollama import OllamaProvider
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.usage import RunUsage

from configs.llm_config import LLMConfig, load_llm_config
from llm.checkpoint import CompletedCall, current_journal
from schemas.mdd_decision import LLMCallMetrics

OutputT = TypeVar("OutputT")
ProgressCallback = Callable[[str], None]

_MAX_TRANSPORT_RETRIES = 2
_TRANSPORT_RETRY_BASE_DELAY = 1.5
_MAX_TRANSPORT_RETRY_AFTER = 15.0


def _is_retryable_transport_error(exc: BaseException) -> bool:
    """判定是否为可重试的瞬时连接/服务异常（显式排除超时，避免静默白等）。"""
    if isinstance(exc, ModelTimeoutError):
        return False
    if isinstance(exc, ModelHTTPError) and exc.provider_retry_hint is False:
        return False
    # 部分 Responses 网关在 HTTP 200 后以未分类的 SSE 错误提前结束。
    if type(exc) is ModelAPIError and exc.in_stream:
        return exc.provider_error_code in {"stream_incomplete", "upstream_stream_error"} or (
            "upstream ended the stream unexpectedly before completion" in exc.message.casefold()
        )
    return isinstance(
        exc,
        (
            ModelConnectionError,
            ModelRateLimitError,
            ModelUnavailableError,
            ModelServerError,
            ModelOverloadedError,
        ),
    )


def _transport_retry_delay(exc: BaseException, attempt: int) -> float:
    """计算传输层重试退避秒数，优先遵守合理范围内的 provider retry_after。"""
    if (
        isinstance(exc, ModelAPIError)
        and exc.retry_after is not None
        and 0.0 <= exc.retry_after <= _MAX_TRANSPORT_RETRY_AFTER
    ):
        return float(exc.retry_after)
    return _TRANSPORT_RETRY_BASE_DELAY * (2**attempt)


class _LLMUsageRecorder:
    def __init__(self, sink: list[LLMCallMetrics]) -> None:
        self._sink = sink
        self._lock = Lock()

    def record(self, item: LLMCallMetrics) -> None:
        with self._lock:
            self._sink.append(item)


_ACTIVE_USAGE_RECORDER: ContextVar[_LLMUsageRecorder | None] = ContextVar(
    "_ACTIVE_USAGE_RECORDER",
    default=None,
)


@contextmanager
def capture_llm_usage() -> Iterator[list[LLMCallMetrics]]:
    """在当前上下文（及 copy_context 派生的子线程）中线程安全地收集 LLM 调用指标。"""
    records: list[LLMCallMetrics] = []
    token = _ACTIVE_USAGE_RECORDER.set(_LLMUsageRecorder(records))
    try:
        yield records
    finally:
        _ACTIVE_USAGE_RECORDER.reset(token)


def _record_run_metrics(
    run_result: AgentRunResult[Any],
    *,
    label: str | None,
    elapsed_seconds: float,
    on_progress: ProgressCallback | None,
) -> LLMCallMetrics:
    usage = run_result.usage
    retry_reasons = [
        _format_retry_summary(getattr(part, "content", ""))
        for msg in run_result.all_messages()
        for part in getattr(msg, "parts", ())
        if getattr(part, "outcome", None) == "retried"
    ]
    retries = len(retry_reasons)
    metrics = LLMCallMetrics(
        label=label or "agent",
        elapsed_seconds=round(elapsed_seconds, 3),
        requests=int(usage.requests or 0),
        tool_calls=int(usage.tool_calls or 0),
        retries=retries,
        retry_reasons=retry_reasons,
        input_tokens=int(usage.input_tokens or 0),
        output_tokens=int(usage.output_tokens or 0),
        reasoning_tokens=int(usage.output_reasoning_tokens or 0),
        cache_read_tokens=int(usage.cache_read_tokens or 0),
    )
    recorder = _ACTIVE_USAGE_RECORDER.get()
    if recorder is not None:
        recorder.record(metrics)
    if on_progress is not None and label:
        on_progress(
            f"[{label}] 完成（{metrics.elapsed_seconds:.1f}s | {metrics.requests}步 | "
            f"工具{metrics.tool_calls}次 | 重试{metrics.retries}次 | "
            f"in={metrics.input_tokens} out={metrics.output_tokens} think={metrics.reasoning_tokens}）"
        )
    return metrics


def create_model(
    config: LLMConfig | None = None,
    *,
    role: str | None = None,
) -> tuple[OpenAIChatModel | OpenAIResponsesModel, LLMConfig]:
    """按已解析配置或角色名构建 pydantic-ai 模型，并返回 (model, 生效配置)。"""
    if config is not None:
        cfg = config
    elif role:
        cfg = load_llm_config(role)
    else:
        raise ValueError("必须提供 config 或 role 之一")

    # HTTP 层 max_retries 与 Agent 输出校验 retries 解耦，避免 ReadTimeout 静默重发白等。
    openai_client = AsyncOpenAI(
        api_key=cfg.api_key,
        base_url=cfg.base_url,
        timeout=cfg.timeout,
        max_retries=0,
    )
    provider: OpenAIProvider | OllamaProvider = (
        OllamaProvider(openai_client=openai_client)
        if cfg.provider == "ollama"
        else OpenAIProvider(openai_client=openai_client)
    )
    profile = provider.model_profile(cfg.model)
    if profile and profile.get("openai_chat_function_tools_require_reasoning_off", False):
        model: OpenAIChatModel | OpenAIResponsesModel = OpenAIResponsesModel(
            cfg.model, provider=provider
        )
    else:
        model = OpenAIChatModel(cfg.model, provider=provider)
    return model, cfg


def _supports_streaming(model: object) -> bool:
    """判定模型是否支持 pydantic-ai 原生流式请求（兼容单测 FunctionModel）。"""
    if isinstance(model, FunctionModel):
        return model.stream_function is not None
    if isinstance(model, TestModel):
        return True
    return isinstance(model, (OpenAIChatModel, OpenAIResponsesModel)) or hasattr(
        model, "request_stream"
    )


def _format_retry_summary(content: object) -> str:
    text = " ".join(str(content).split())
    return text if len(text) <= 120 else text[:117] + "..."


def run_agent_sync(
    agent: Agent[Any, OutputT],
    user_prompt: str | Sequence[Any],
    *,
    deps: Any = None,
    model_settings: ModelSettings | None = None,
    usage_limits: UsageLimits | None = None,
    on_progress: ProgressCallback | None = None,
    label: str | None = None,
    validated_type: type | None = None,
) -> AgentRunResult[OutputT]:
    """统一同步执行 Agent：支持流式的模型自动启用 SSE 流式接收、轻度进度回调与单步断流续跑。"""
    run_t0 = time.perf_counter()
    tag = f"[{label}] " if label else ""

    journal = current_journal.get()
    if journal is not None:
        result_type = validated_type or agent.output_type
        path = journal.next_path(
            label,
            agent.model.model_name,
            model_settings,
            asdict(usage_limits) if usage_limits is not None else None,
            user_prompt,
            agent.output_json_schema(),
            result_type.model_json_schema(),
        )
        if path.is_file():
            saved = CompletedCall.model_validate_json(path.read_bytes())
            output = saved.restore(result_type, deps)
            recorder = _ACTIVE_USAGE_RECORDER.get()
            shared = saved.owner if saved.owner != journal.mode else None
            if recorder is not None:
                recorder.record(saved.metrics.model_copy(update={
                    "restored": not shared, "shared_from": shared,
                }))
            if on_progress:
                on_progress(f"{tag}复用配对组 {shared} 的结果。" if shared else f"{tag}已从断点恢复。")
            return AgentRunResult(output=output)

    def finish(result: AgentRunResult[OutputT]) -> AgentRunResult[OutputT]:
        metrics = _record_run_metrics(
            result,
            label=label,
            elapsed_seconds=time.perf_counter() - run_t0,
            on_progress=on_progress,
        )
        if journal is not None:
            journal.save(path, result.output, metrics, deps)
        return result

    if not _supports_streaming(agent.model):
        run_result: AgentRunResult[OutputT] | None = None
        for transport_attempt in range(_MAX_TRANSPORT_RETRIES + 1):
            try:
                run_result = agent.run_sync(
                    user_prompt,
                    deps=deps,
                    model_settings=model_settings,
                    usage_limits=usage_limits,
                )
                break
            except Exception as exc:
                if (
                    not _is_retryable_transport_error(exc)
                    or transport_attempt >= _MAX_TRANSPORT_RETRIES
                ):
                    raise
                delay = _transport_retry_delay(exc, transport_attempt)
                if on_progress is not None:
                    on_progress(
                        f"{tag}模型连接中断（{type(exc).__name__}），{delay:.1f}s 后重试"
                        f"（第 {transport_attempt + 1}/{_MAX_TRANSPORT_RETRIES} 次）……"
                    )
                time.sleep(delay)
        assert run_result is not None
        return finish(run_result)

    step = 0
    step_t0 = time.perf_counter()
    resume_messages: list[ModelMessage] | None = None
    resume_usage: RunUsage | None = None

    async def _handle_stream_events(
        ctx: RunContext[Any],
        events: AsyncIterable[AgentStreamEvent],
    ) -> None:
        nonlocal step, step_t0, resume_messages, resume_usage
        if ctx.messages and isinstance(ctx.messages[-1], ModelRequest):
            resume_messages = list(ctx.messages)
            resume_usage = copy.deepcopy(ctx.usage)
        got_first_part = False
        step_incremented_this_call = False
        try:
            async for ev in events:
                if isinstance(ev, PartStartEvent) and not got_first_part:
                    got_first_part = True
                    step += 1
                    step_incremented_this_call = True
                    if on_progress is not None:
                        elapsed = time.perf_counter() - step_t0
                        on_progress(f"{tag}第 {step} 步开始流式接收模型输出（{elapsed:.1f}s）")
                elif isinstance(ev, FunctionToolCallEvent):
                    if on_progress is not None:
                        on_progress(f"{tag}调用工具：{ev.part.tool_name}")
                elif isinstance(ev, (OutputToolResultEvent, FunctionToolResultEvent)):
                    if getattr(ev.part, "outcome", None) == "retried":
                        if on_progress is not None:
                            retry = getattr(ev.part, "retry", None)
                            attempt = getattr(retry, "attempt", "?")
                            max_retries = getattr(retry, "max_retries", "?")
                            summary = _format_retry_summary(getattr(ev.part, "content", ""))
                            on_progress(
                                f"{tag}校验重试（第 {attempt}/{max_retries} 次）：{summary}"
                            )
                        step_t0 = time.perf_counter()
        except Exception:
            if step_incremented_this_call:
                step -= 1
            raise
        if got_first_part:
            step_t0 = time.perf_counter()

    run_result = None
    for transport_attempt in range(_MAX_TRANSPORT_RETRIES + 1):
        try:
            if transport_attempt == 0:
                run_result = agent.run_sync(
                    user_prompt,
                    deps=deps,
                    model_settings=model_settings,
                    usage_limits=usage_limits,
                    event_stream_handler=_handle_stream_events,
                )
            else:
                run_result = agent.run_sync(
                    None if resume_messages else user_prompt,
                    message_history=resume_messages or None,
                    usage=resume_usage,
                    deps=deps,
                    model_settings=model_settings,
                    usage_limits=usage_limits,
                    event_stream_handler=_handle_stream_events,
                )
            break
        except Exception as exc:
            if (
                not _is_retryable_transport_error(exc)
                or transport_attempt >= _MAX_TRANSPORT_RETRIES
            ):
                raise
            delay = _transport_retry_delay(exc, transport_attempt)
            if on_progress is not None:
                on_progress(
                    f"{tag}模型连接中断（{type(exc).__name__}），{delay:.1f}s 后重试当前步骤"
                    f"（第 {transport_attempt + 1}/{_MAX_TRANSPORT_RETRIES} 次）……"
                )
            time.sleep(delay)
            step_t0 = time.perf_counter()

    assert run_result is not None
    return finish(run_result)


def close_model(model: object) -> None:
    """在当前线程的事件循环上显式关闭 AsyncOpenAI 连接池，避免跨事件循环 GC 报错。"""
    client = getattr(model, "client", None)
    if not isinstance(client, AsyncOpenAI) or client.is_closed():
        return
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            loop = asyncio.get_event_loop()
    except RuntimeError:
        loop = None
    if loop is None or loop.is_closed():
        asyncio.run(client.close())
        return
    loop.run_until_complete(client.close())
