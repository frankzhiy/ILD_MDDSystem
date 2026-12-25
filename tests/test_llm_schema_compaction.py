"""离线比较 SDK 实际发出的工具定义，保留模型契约和本地校验。"""

from copy import deepcopy
import json
from unittest.mock import patch

import httpx
from openai import AsyncOpenAI
from pydantic_ai import Agent, ToolOutput
from pydantic_ai.exceptions import ModelHTTPError
from pydantic_ai.models.openai import OpenAIChatModel, OpenAIResponsesModel
import pytest

from agents.specialist_runtime import fact_choices
from configs.llm_config import LLMConfig
from llm.client import close_model, create_model, run_agent_sync
from llm.schema_compaction import compact_schema
from schemas.metacognition import Synthesis
from schemas.radiology_reading import HRCTReadingAssessment


def _expand_added(schema, original):
    schema = deepcopy(schema)
    definitions = schema["$defs"]
    added = {f"#/$defs/{key}": definitions.pop(key)
             for key in definitions.keys() - original["$defs"].keys()}
    assert added

    def expand(node):
        if isinstance(node, list):
            return [expand(item) for item in node]
        if isinstance(node, dict):
            if node.get("$ref") in added:
                assert node.keys() == {"$ref"}
                return added[node["$ref"]]
            return {key: expand(value) for key, value in node.items()}
        return node

    return expand(schema)


@pytest.mark.parametrize("name,adapter", [
    ("qwen4-max", OpenAIChatModel),
    ("gpt-6.2-sol", OpenAIResponsesModel),
])
@pytest.mark.parametrize("contract,strict", [(Synthesis, None), (HRCTReadingAssessment, True)])
def test_outbound_tool_is_smaller_and_reversible(name, adapter, contract, strict):
    sent = []

    def intercept(request):
        sent.append(json.loads(request.content))
        return httpx.Response(400, json={"error": {"message": "offline", "type": "invalid_request_error"}})

    client = httpx.AsyncClient(transport=httpx.MockTransport(intercept))
    with patch("llm.client.AsyncOpenAI", lambda **kwargs: AsyncOpenAI(http_client=client, **kwargs)):
        model, _ = create_model(LLMConfig(model=name, api_key="test", base_url="https://offline.invalid/v1"))
    try:
        for current in (adapter(name, provider=model.provider), model):
            agent = Agent(current, output_type=ToolOutput(contract, strict=strict),
                          capabilities=[fact_choices([f"F{i:03}" for i in range(20)])])
            with pytest.raises(ModelHTTPError):
                run_agent_sync(agent, "仅捕获请求")
    finally:
        close_model(model)
    before, after = sent  # 各一次，无兼容性探测或附加重试。
    old_tool, new_tool = before["tools"][0], after["tools"][0]
    old = old_tool.get("function", old_tool)["parameters"]
    new = new_tool.get("function", new_tool)
    assert len(json.dumps(new["parameters"])) < len(json.dumps(old))
    new["parameters"] = _expand_added(new["parameters"], old)
    assert after == before


def test_only_equivalent_enum_leaves_are_replaced():
    leaf = {"type": "string", "minLength": 1, "enum": ["标签" + str(i) for i in range(20)]}
    schema = {
        "type": "object",
        "$defs": {"Nested": {"type": "array", "items": leaf}},
        "properties": {
            "a": {"$ref": "#/$defs/Nested"},
            "b": leaf.copy(),
            "c": dict(leaf, description="保留字段说明"),
            "d": dict(leaf, enum=list(reversed(leaf["enum"]))),
            "e": {"type": "object", "default": leaf},
        },
    }
    original = deepcopy(schema)
    result = compact_schema(schema)
    assert original == schema == _expand_added(result, original)
    assert result["properties"]["b"] == result["$defs"]["Nested"]["items"]
    for key in ("c", "d", "e"):
        assert result["properties"][key] == original["properties"][key]
    assert compact_schema(result) == result


def test_inline_small_and_nonlocal_schemas_are_unchanged():
    large = {"type": "string", "enum": [str(i) for i in range(50)]}
    small = {"type": "string", "enum": ["A", "B"]}
    inline = {"type": "object", "properties": {"a": large, "b": large}}
    assert compact_schema(inline) is inline
    for ref, field in [("#/$defs/Nested", small), ("https://offline.invalid/nested", large)]:
        schema = {"type": "object", "$defs": {"Nested": {"type": "string"}},
                  "properties": {"original": {"$ref": ref}, "a": field, "b": field}}
        assert compact_schema(schema) is schema


def test_nullable_fields_share_only_matching_descriptions_and_defaults():
    leaf = {"anyOf": [{"type": "string"}, {"type": "null"}], "default": None, "description": "完整保留说明"}
    schema = {
        "type": "object", "$defs": {"One": {"type": "string"}},
        "properties": {"original": {"$ref": "#/$defs/One"}, "a": leaf, "b": leaf, "c": leaf,
                       "d": dict(leaf, description="含义有别"), "e": dict(leaf, default="未知")},
    }
    sent = compact_schema(schema)
    assert _expand_added(sent, schema) == schema
    assert "$ref" in sent["properties"]["a"]
    for key in ("d", "e"):
        assert sent["properties"][key] == schema["properties"][key]
