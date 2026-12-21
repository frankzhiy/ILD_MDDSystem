"""pydantic-ai 模型客户端的唯一构建入口。"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterable, Callable, Sequence
import time
from typing import Any, TypeVar
import warnings

from openai import AsyncOpenAI
from pydantic_ai import Agent, ModelSettings, RunContext, UsageLimits
from pydantic_ai.agent import AgentRunResult
from pydantic_ai.messages import (
    AgentStreamEvent,
    FunctionToolCallEvent,
    FunctionToolResultEvent,
    OutputToolResultEvent,
    PartStartEvent,
)
from pydantic_ai.models.function import FunctionModel
from pydantic_ai.models.openai import OpenAIChatModel, OpenAIResponsesModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.providers.openai import OpenAIProvider

from configs.llm_config import LLMConfig, load_llm_config

OutputT = TypeVar("OutputT")
ProgressCallback = Callable[[str], None]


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
    provider = OpenAIProvider(openai_client=openai_client)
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
) -> AgentRunResult[OutputT]:
    """统一同步执行 Agent：支持流式的模型自动启用 SSE 流式接收与轻度进度回调。"""
    if not _supports_streaming(agent.model):
        return agent.run_sync(
            user_prompt,
            deps=deps,
            model_settings=model_settings,
            usage_limits=usage_limits,
        )

    tag = f"[{label}] " if label else ""
    step = 0
    step_t0 = time.perf_counter()

    async def _handle_stream_events(
        ctx: RunContext[Any],
        events: AsyncIterable[AgentStreamEvent],
    ) -> None:
        nonlocal step, step_t0
        del ctx
        got_first_part = False
        async for ev in events:
            if isinstance(ev, PartStartEvent) and not got_first_part:
                got_first_part = True
                step += 1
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
        if got_first_part:
            step_t0 = time.perf_counter()

    return agent.run_sync(
        user_prompt,
        deps=deps,
        model_settings=model_settings,
        usage_limits=usage_limits,
        event_stream_handler=_handle_stream_events,
    )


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
