"""用真实 Agent 和合成服务验证运行条件、工具去重及运行上下文隔离。"""
import json
from typing import get_args

import pytest
from pydantic import BaseModel
from pydantic_ai import Agent, UsageLimits
from pydantic_ai.exceptions import UnexpectedModelBehavior, UsageLimitExceeded
from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import DeltaToolCall, FunctionModel

from agents.radiology_agent.agent import CTFinding
from agents.specialist_runtime import resolve_effective_max_steps
from configs.llm_config import LLMParams
from llm.checkpoint import checkpoint_calls
from llm.client import exploration_limits, run_agent_sync
from schemas.mdd_decision import MDDTrace
from schemas.metacognition import MetaBudget
from tests.test_mdd_orchestrator_workflow import _StubCTSession, _specialist_model
from tests.test_metacognition import run


@pytest.mark.parametrize("streaming", [False, True])
def test_native_request_count_and_generation_limits_and_context_isolation(streaming):
    lookups, settings = [], []
    profile = LLMParams(max_steps=1, max_tokens=51, timeout=82, reasoning_effort="high")
    configured = profile.model_settings()

    def step(info):
        settings.append(info.model_settings)
        return {"query": f"问题{len(lookups)}"} if len(lookups) < 51 else None

    def answer(messages, info):
        args = step(info)
        return ModelResponse(parts=[ToolCallPart("search_guidelines", args) if args else TextPart("完成")])

    async def stream(messages, info):
        args = step(info)
        yield {0: DeltaToolCall(name="search_guidelines", json_args=json.dumps(args))} if args else "完成"

    agent = Agent(FunctionModel(stream_function=stream) if streaming else FunctionModel(answer))

    @agent.tool_plain
    def search_guidelines(query: str) -> str:
        lookups.append(query)
        return query

    def invoke():
        return run_agent_sync(agent, "开始", model_settings=configured, usage_limits=UsageLimits(request_limit=1))

    with exploration_limits():
        assert resolve_effective_max_steps("chair", LLMParams(), None) is None
        result = invoke()
        assert result.output == "完成" and result.usage.requests == 52 and len(set(lookups)) == 51
        assert all("max_tokens" not in s and s["openai_reasoning_effort"] == "high"
                   and s["timeout"] == 82 for s in settings)
        lookups.clear()
        with exploration_limits(max_model_requests=2), pytest.raises(UsageLimitExceeded):
            invoke()
        assert len(lookups) == 2
        assert resolve_effective_max_steps("chair", profile, None) is None
    assert resolve_effective_max_steps("chair", profile, None) == 1
    with pytest.raises(UsageLimitExceeded):
        invoke()
    assert len(lookups) == 3
    assert settings[-1]["max_tokens"] == configured["max_tokens"] == profile.max_tokens == 51


@pytest.mark.parametrize("limit", [None, 0, 2])
def test_ct_initial_and_recheck_stop_independently_of_profile(limit):
    ct = _StubCTSession()
    normal = _specialist_model("radiology")
    count = {"initial": 0, "recheck": 0}

    def radiology(messages, info):
        fields = info.output_tools[0].parameters_json_schema["properties"]
        if "small_airway" in fields:
            return normal.function(messages, info)
        name = "recheck" if "updated_opinion" in fields else "initial"
        n = count[name]
        tools = {tool.name for tool in info.function_tools}
        assert ("inspect_ct" in tools) == (name == "recheck" and (limit is None or n < limit))
        if "inspect_ct" in tools and n < 15:
            count[name] += 1
            return ModelResponse(parts=[ToolCallPart("inspect_ct", {
                "region": "upper lobes" if name == "initial" else "lower lobes", "finding": get_args(CTFinding)[n],
            })])
        if name == "recheck":
            return ModelResponse(parts=[ToolCallPart("final_result", {"responses": [
                dict(query_id="Q1", target_specialty="radiology", status="limited_by_exam", answer="仍受分辨率限制")
            ]})])
        return normal.function(messages, info)

    def usual(result, data, messages, info):
        if "dispatched_queries" in result and data["next_round"] == 1:
            result["dispatched_queries"] = [dict(query_id="Q1", target_specialty="radiology", question="下叶分布？")]
        return result

    trace = run("usual", usual, ct=ct, overrides={"radiology": FunctionModel(radiology)},
                role_configs={"radiology": LLMParams(max_steps=1)}, max_ct_probes=limit)
    n = 15 if limit is None else limit
    assert count == {"initial": 0, "recheck": n}
    assert len(ct.asked) == 9 + n
    assert trace.metrics.ct_probes_pass1 == 9 and trace.metrics.ct_probes_pass2 == n
    assert trace.metacognition.max_ct_probes == limit
    MDDTrace.model_validate_json(trace.model_dump_json())


@pytest.mark.parametrize("mode", ["usual", "base", "feedback", "compare", "full"])
@pytest.mark.parametrize("limit", [None, 4])
def test_workflow_applies_same_settings_to_every_agent(monkeypatch, mode, limit):
    seen = []
    original = Agent.run_sync

    def capture(self, *args, **kwargs):
        seen.append(kwargs["usage_limits"].request_limit)
        assert "max_tokens" not in kwargs["model_settings"]
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Agent, "run_sync", capture)
    trace = run(mode, ct=_StubCTSession(), budget=MetaBudget(max_model_requests=limit))
    assert len(seen) == len(trace.metrics.llm_calls)
    assert set(seen) == {limit}


@pytest.mark.parametrize("tool", ["inspect_ct", "search_guidelines"])
def test_only_duplicate_lookups_use_correction_budget(tool):
    calls, attempts = [], []

    def reply(messages, info):
        attempts.append(1)
        if len(attempts) > 4:
            raise AssertionError("相同工具调用无限循环")
        return ModelResponse(parts=[ToolCallPart(tool, dict(query="同一问题", condition=min(2, len(attempts))))])

    agent = Agent(FunctionModel(reply), retries=1)

    @agent.tool_plain(name=tool)
    def lookup(query: str, condition: int):
        calls.append((query, condition))
        return "已返回"

    with exploration_limits(), pytest.raises(UnexpectedModelBehavior, match="retries"):
        run_agent_sync(agent, "开始")
    assert calls == [("同一问题", 1), ("同一问题", 2)] and len(attempts) == 4


def test_replay_cannot_ignore_changed_exploration_limits(tmp_path):
    class Result(BaseModel):
        value: int

    calls = []

    def reply(messages, info):
        calls.append(1)
        return ModelResponse(parts=[ToolCallPart("final_result", {"value": 3})])

    agent = Agent(FunctionModel(reply), output_type=Result)

    def invoke(**kwargs):
        with exploration_limits(**kwargs), checkpoint_calls(tmp_path, mode="base"):
            return run_agent_sync(agent, "开始", label="chair").output.value

    assert invoke() == invoke() == 3
    for change in (dict(max_model_requests=3), dict(max_ct_probes=1)):
        with pytest.raises(ValueError, match="禁止覆盖断点"):
            invoke(**change)
    assert len(calls) == 1


@pytest.mark.parametrize("kwargs", [dict(max_ct_probes=-1), dict(max_model_requests=0)])
def test_invalid_limits(kwargs):
    with pytest.raises(ValueError), exploration_limits(**kwargs):
        pytest.fail("非法参数不应进入模型调用")


@pytest.mark.parametrize("failure", ["nonstream", "opening", "midstream"])
def test_transport_resumes_after_lookup_without_losing_tool_answers(failure, monkeypatch):
    from pydantic_ai.exceptions import ModelConnectionError
    from pydantic_ai.messages import ToolReturnPart
    from llm.client import capture_llm_usage

    monkeypatch.setattr("llm.client._transport_retry_delay", lambda *args: 0)
    looked_up, calls = [], []

    def step(messages):
        replies = [p.content for m in messages for p in m.parts if isinstance(p, ToolReturnPart)]
        calls.append(replies)
        if len(calls) == 2:
            raise ModelConnectionError("synthetic", "断开", in_stream=failure == "midstream")
        return not replies

    def reply(messages, info):
        return ModelResponse(parts=[
            ToolCallPart("search_guidelines", {"query": "条件"}) if step(messages) else TextPart("完成")
        ])

    async def stream(messages, info):
        if len(calls) == 1 and failure == "midstream":
            yield "未完成"
        if step(messages):
            yield {0: DeltaToolCall(name="search_guidelines", json_args='{"query":"条件"}')}
        else:
            yield "完成"

    agent = Agent(FunctionModel(reply) if failure == "nonstream" else FunctionModel(stream_function=stream))

    @agent.tool_plain
    def search_guidelines(query: str) -> str:
        looked_up.append(query)
        assert len(looked_up) == 1
        return "查到原文"

    with exploration_limits(), capture_llm_usage() as recorded:
        result = run_agent_sync(agent, "开始")
    assert result.output == "完成" and calls == [[], ["查到原文"], ["查到原文"]]
    assert looked_up == ["条件"] and recorded[0].retries == 1 and recorded[0].tool_calls == 1
    assert recorded[0].requests == 2
