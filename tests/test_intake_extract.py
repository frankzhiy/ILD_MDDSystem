"""intake/extract.py：pydantic-ai 结构化抽取、参数透传、case_id 覆盖与缓存。"""

from __future__ import annotations

from pathlib import Path

from pydantic_ai.messages import ModelMessage, ModelResponse, SystemPromptPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from configs.llm_config import LLMParams
from intake.extract import extract_intake_record
from schemas.case_views import CaseInput, IntakeRecord
from tests.factories import make_intake


def _mock_model(reply: IntakeRecord) -> tuple[FunctionModel, list[dict]]:
    calls: list[dict] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        system_prompts = [
            part.content
            for part in messages[0].parts
            if isinstance(part, SystemPromptPart)
        ]
        calls.append(
            {
                "system_prompt": "\n".join(system_prompts),
                "output_tools": info.output_tools,
                "model_settings": dict(info.model_settings or {}),
            }
        )
        return ModelResponse(
            parts=[ToolCallPart(tool_name="final_result", args=reply.model_dump())]
        )

    return FunctionModel(respond), calls


def test_agent_exposes_intake_schema_and_prompt() -> None:
    expected = make_intake("case_16")
    model, calls = _mock_model(expected)

    extract_intake_record(
        CaseInput(case_id="case_16", raw_text="患者女，47岁..."),
        model=model,
        config=LLMParams(),
    )

    assert len(calls) == 1
    assert "提取客观医学事实" in calls[0]["system_prompt"]
    output_tool = calls[0]["output_tools"][0]
    assert "prior_imaging_facts" in output_tool.parameters_json_schema["properties"]
    assert "pulmonology_facts" in output_tool.parameters_json_schema["properties"]


def test_extract_forwards_settings_overrides_case_id_and_reuses_cache(tmp_path: Path) -> None:
    model_reply = make_intake("wrong_id")
    model, calls = _mock_model(model_reply)
    case_input = CaseInput(case_id="case_16", raw_text="患者女，47岁...")
    params = LLMParams(
        model="deepseek-chat",
        temperature=0.2,
        top_p=0.9,
        max_tokens=2048,
        timeout=60.0,
        max_retries=1,
    )

    first = extract_intake_record(case_input, model=model, config=params, cache_dir=tmp_path)
    assert first == make_intake("case_16")
    assert first.case_id == "case_16"
    assert len(calls) == 1
    assert calls[0]["model_settings"] == {
        "temperature": 0.2,
        "top_p": 0.9,
        "max_tokens": 2048,
        "timeout": 60.0,
    }
    assert (tmp_path / "case_16_intake.json").is_file()

    # 第二次命中缓存，不再调用模型
    second = extract_intake_record(case_input, model=model, config=params, cache_dir=tmp_path)
    assert second == first
    assert len(calls) == 1


def test_force_refresh_bypasses_cache_and_uses_role_defaults(tmp_path: Path) -> None:
    expected = make_intake("case_16")
    model, calls = _mock_model(expected)
    case_input = CaseInput(case_id="case_16", raw_text="患者女，47岁...")

    extract_intake_record(case_input, model=model, config=LLMParams(), cache_dir=tmp_path)
    extract_intake_record(case_input, model=model, cache_dir=tmp_path, force_refresh=True)

    assert len(calls) == 2
    assert calls[1]["model_settings"]["temperature"] == 0.0
    assert calls[1]["model_settings"]["max_tokens"] == 4096
