"""llm/client.py：pydantic-ai 模型构建与 APIYI 凭据隔离。"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import pytest
from pydantic import BaseModel
from pydantic_ai import Agent, ModelRetry, RunContext
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, FunctionModel
from pydantic_ai.models.openai import OpenAIChatModel, OpenAIResponsesModel
from pydantic_ai.providers.ollama import OllamaProvider

from configs.llm_config import (
    DEFAULT_APIYI_BASE_URL,
    DEFAULT_OLLAMA_BASE_URL,
    load_llm_config,
)
from llm import capture_llm_usage, close_model, create_model, run_agent_sync


def test_create_model_uses_apiyi_credentials_without_openai_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("APIYI_API_KEY", "sk-apiyi-test")
    monkeypatch.delenv("APIYI_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)

    model, cfg = create_model(load_llm_config("chair", profile="qwen4-max"))

    assert cfg.api_key == "sk-apiyi-test"
    assert model.model_name == cfg.model
    assert str(model.client.base_url).rstrip("/") == DEFAULT_APIYI_BASE_URL
    assert model.client.api_key == "sk-apiyi-test"
    # HTTP 层重试必须与 Agent 输出校验 retries 解耦
    assert model.client.max_retries == 0


def test_create_model_accepts_explicit_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("APIYI_API_KEY", "sk-explicit")
    monkeypatch.setenv("APIYI_BASE_URL", "https://custom.apiyi.example/v1")
    cfg = load_llm_config("chair", profile="qwen4-max", model="deepseek-chat", max_retries=1)

    model, effective = create_model(cfg)

    assert effective == cfg
    assert model.model_name == "deepseek-chat"
    assert str(model.client.base_url).rstrip("/") == "https://custom.apiyi.example/v1"
    assert model.client.max_retries == 0
    assert effective.max_retries == 1


def test_create_model_uses_ollama_provider_for_local_roles(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("APIYI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OLLAMA_BASE_URL", raising=False)

    for role in ("chair", "pulmonology"):
        model, cfg = create_model(role=role, config=load_llm_config(role, profile="qwen4-35b-a3b-nvfp4"))
        assert isinstance(model, OpenAIChatModel)
        assert isinstance(model.provider, OllamaProvider)
        assert cfg.provider == "ollama"
        assert model.model_name == "qwen4:35b-a3b-nvfp4"
        assert str(model.client.base_url).rstrip("/") == DEFAULT_OLLAMA_BASE_URL
        assert model.client.max_retries == 0
        close_model(model)
        assert model.client.is_closed()


def test_create_model_requires_config_or_role() -> None:
    with pytest.raises(ValueError, match="config 或 role"):
        create_model()


def test_create_model_uses_responses_model_for_reasoning_tool_models(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("APIYI_API_KEY", "sk-apiyi-test")
    monkeypatch.delenv("APIYI_BASE_URL", raising=False)

    gpt61_cfg = load_llm_config("pulmonology", profile="gpt-6.1-sol")
    gpt_cfg = load_llm_config("pulmonology", profile="gpt-6.2-sol")
    qwen_cfg = load_llm_config("pulmonology", profile="qwen4-max")
    neon_cfg = load_llm_config("chair", profile="gemini-4-neon")

    gpt61_model, _ = create_model(gpt61_cfg)
    gpt_model, _ = create_model(gpt_cfg)
    qwen_model, _ = create_model(qwen_cfg)
    neon_model, _ = create_model(neon_cfg)

    assert isinstance(gpt61_model, OpenAIResponsesModel)
    assert isinstance(gpt_model, OpenAIResponsesModel)
    assert isinstance(qwen_model, OpenAIChatModel)
    assert isinstance(neon_model, OpenAIChatModel)


def test_close_model_closes_openai_client_and_is_idempotent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("APIYI_API_KEY", "sk-apiyi-test")
    monkeypatch.delenv("APIYI_BASE_URL", raising=False)

    model, _ = create_model(role="chair")
    assert not model.client.is_closed()

    close_model(model)
    assert model.client.is_closed()

    close_model(model)
    assert model.client.is_closed()


def test_close_model_in_worker_thread_closes_cleanly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio

    monkeypatch.setenv("APIYI_API_KEY", "sk-apiyi-test")
    monkeypatch.delenv("APIYI_BASE_URL", raising=False)

    def _worker() -> bool:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            model, _ = create_model(role="chair")
            close_model(model)
            return model.client.is_closed()
        finally:
            loop.close()

    with ThreadPoolExecutor(max_workers=1) as pool:
        assert pool.submit(_worker).result() is True


def test_close_model_ignores_non_openai_models() -> None:
    close_model(object())


def test_run_agent_sync_streams_progress_and_retries() -> None:
    class Out(BaseModel):
        value: int

    attempts = 0
    logs: list[str] = []

    async def stream_fn(messages: list[ModelMessage], info: AgentInfo):
        nonlocal attempts
        del messages, info
        attempts += 1
        args = '{"value": 0}' if attempts == 1 else '{"value": 7}'
        yield {0: DeltaToolCall(name="final_result", json_args=args)}

    agent = Agent(FunctionModel(stream_function=stream_fn), output_type=Out, retries=2)

    @agent.output_validator
    def _validate(ctx: RunContext[None], out: Out) -> Out:
        del ctx
        if out.value == 0:
            raise ModelRetry("数值不能为零")
        return out

    res = run_agent_sync(agent, "go", on_progress=logs.append, label="unit")
    assert res.output.value == 7
    assert attempts == 2
    assert any("第 1 步开始流式接收模型输出" in line and line.startswith("[unit] ") for line in logs)
    assert any("校验重试（第 1/2 次）" in line and "数值不能为零" in line for line in logs)


def test_run_agent_sync_falls_back_for_non_streaming_function_model() -> None:
    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del messages, info
        return ModelResponse(parts=[TextPart("ok")])

    agent = Agent(FunctionModel(respond))
    res = run_agent_sync(agent, "hi", label="nonstream")
    assert res.output == "ok"


def test_capture_llm_usage_records_steps_retries_and_threads() -> None:
    from contextvars import copy_context

    class Out(BaseModel):
        value: int

    attempts = 0

    async def stream_fn(messages: list[ModelMessage], info: AgentInfo):
        nonlocal attempts
        del messages, info
        attempts += 1
        args = '{"value": 0}' if attempts == 1 else '{"value": 3}'
        yield {0: DeltaToolCall(name="final_result", json_args=args)}

    agent = Agent(FunctionModel(stream_function=stream_fn), output_type=Out, retries=2)

    @agent.output_validator
    def _validate(ctx: RunContext[None], out: Out) -> Out:
        del ctx
        if out.value == 0:
            raise ModelRetry("不能为零")
        return out

    with capture_llm_usage() as records:
        with ThreadPoolExecutor(max_workers=1) as pool:
            res = pool.submit(
                copy_context().run,
                run_agent_sync,
                agent,
                "go",
                label="worker-agent",
            ).result()

    assert res.output.value == 3
    assert len(records) == 1
    assert records[0].label == "worker-agent"
    assert records[0].requests == 2
    assert records[0].retries == 1
    assert records[0].retry_reasons == ["不能为零"]
    assert records[0].elapsed_seconds >= 0.0


@pytest.mark.parametrize("gateway_error", [False, True])
def test_run_agent_sync_resumes_step_on_mid_stream_connection_error(
    monkeypatch: pytest.MonkeyPatch,
    gateway_error: bool,
) -> None:
    from pydantic_ai.exceptions import ModelConnectionError

    from llm import client as client_mod

    monkeypatch.setattr(client_mod.time, "sleep", lambda _: None)

    class Out(BaseModel):
        value: int

    model_calls = 0
    tool_calls = 0
    logs: list[str] = []

    async def stream_fn(messages: list[ModelMessage], info: AgentInfo):
        nonlocal model_calls
        del messages, info
        model_calls += 1
        if model_calls == 1:
            yield {0: DeltaToolCall(name="ping", json_args="{}")}
        elif model_calls == 2:
            yield "partial..."
            if gateway_error:
                from pydantic_ai.exceptions import ModelAPIError

                raise ModelAPIError(
                    "test-model",
                    "upstream ended the stream unexpectedly before completion",
                    in_stream=True,
                )
            raise ModelConnectionError(
                "test-model",
                "incomplete chunked read",
                in_stream=True,
            )
        else:
            yield {0: DeltaToolCall(name="final_result", json_args='{"value": 42}')}

    agent = Agent(FunctionModel(stream_function=stream_fn), output_type=Out)

    @agent.tool_plain
    def ping() -> str:
        nonlocal tool_calls
        tool_calls += 1
        return "pong"

    with capture_llm_usage() as records:
        res = run_agent_sync(agent, "go", on_progress=logs.append, label="rad")
    assert records[0].retries == 1
    assert records[0].retry_reasons == ["连接重试 " + ("ModelAPIError" if gateway_error else "ModelConnectionError")]
    assert res.output.value == 42
    assert model_calls == 3
    assert tool_calls == 1
    assert any("模型连接中断" in line and "第 1/2 次" in line for line in logs)


def test_run_agent_sync_does_not_retry_timeout_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from pydantic_ai.exceptions import ModelTimeoutError

    from llm import client as client_mod

    monkeypatch.setattr(client_mod.time, "sleep", lambda _: None)

    attempts = 0

    async def stream_fn(messages: list[ModelMessage], info: AgentInfo):
        nonlocal attempts
        del messages, info
        attempts += 1
        yield "waiting..."
        raise ModelTimeoutError("test-model", "read timed out", in_stream=True)

    agent = Agent(FunctionModel(stream_function=stream_fn))

    with pytest.raises(ModelTimeoutError):
        run_agent_sync(agent, "go", label="timeout-test")

    assert attempts == 1


def test_run_agent_sync_raises_after_transport_retry_budget_exhausted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from pydantic_ai.exceptions import ModelConnectionError

    from llm import client as client_mod

    monkeypatch.setattr(client_mod.time, "sleep", lambda _: None)

    attempts = 0
    logs: list[str] = []

    async def stream_fn(messages: list[ModelMessage], info: AgentInfo):
        nonlocal attempts
        del messages, info
        attempts += 1
        yield "partial..."
        raise ModelConnectionError("test-model", "peer closed", in_stream=True)

    agent = Agent(FunctionModel(stream_function=stream_fn))

    with pytest.raises(ModelConnectionError):
        run_agent_sync(agent, "go", on_progress=logs.append, label="exhaust-test")

    assert attempts == 3
    assert sum("模型连接中断（ModelConnectionError）" in line for line in logs) == 2

def test_unrelated_api_error_does_not_replay():
    from pydantic_ai.exceptions import ModelAPIError

    calls = 0

    async def stream_fn(messages, info):
        nonlocal calls
        calls += 1
        yield "start"
        raise ModelAPIError("test-model", "blocked", in_stream=True)

    with pytest.raises(ModelAPIError, match="blocked"):
        run_agent_sync(Agent(FunctionModel(stream_function=stream_fn)), "go")
    assert calls == 1


def test_resume_requires_identical_usage_limits(tmp_path) -> None:
    from pydantic_ai import UsageLimits
    from pydantic_ai.messages import ToolCallPart
    from llm.checkpoint import checkpoint_calls

    class Result(BaseModel):
        value: int

    calls = []

    def respond(messages, info):
        calls.append(1)
        return ModelResponse(parts=[ToolCallPart("final_result", {"value": len(calls)})])

    agent = Agent(model=FunctionModel(respond), output_type=Result)
    def execute(path, limit):
        with checkpoint_calls(path):
            return run_agent_sync(agent, "go", usage_limits=UsageLimits(request_limit=limit)).output.value

    assert execute(tmp_path, 2) == execute(tmp_path, 2) == 1
    with pytest.raises(ValueError, match="输入或权限"):
        execute(tmp_path, 3)
    assert len(calls) == 1
    assert execute(tmp_path / "separate", 3) == 2
    assert len(calls) == 2


def test_retry_summary_does_not_export_raw_agent_input():
    from llm.client import _format_retry_summary

    reason = _format_retry_summary([dict(loc=("output", "test"), type="invalid",
                                         input="private raw answer", msg="检查类型")])
    assert "private" not in reason and "output.test" in reason and "检查类型" in reason
