"""llm/client.py：pydantic-ai 模型构建与 APIYI 凭据隔离。"""

from __future__ import annotations

import pytest
from pydantic_ai.models.openai import OpenAIChatModel, OpenAIResponsesModel

from configs.llm_config import DEFAULT_APIYI_BASE_URL, load_llm_config
from llm import create_model


def test_create_model_uses_apiyi_credentials_without_openai_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("APIYI_API_KEY", "sk-apiyi-test")
    monkeypatch.delenv("APIYI_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)

    model, cfg = create_model(role="intake")

    assert cfg.api_key == "sk-apiyi-test"
    assert model.model_name == cfg.model
    assert str(model.client.base_url).rstrip("/") == DEFAULT_APIYI_BASE_URL
    assert model.client.api_key == "sk-apiyi-test"
    assert model.client.max_retries == cfg.max_retries


def test_create_model_accepts_explicit_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("APIYI_API_KEY", "sk-explicit")
    monkeypatch.setenv("APIYI_BASE_URL", "https://custom.apiyi.example/v1")
    cfg = load_llm_config("intake", model="deepseek-chat", max_retries=1)

    model, effective = create_model(cfg)

    assert effective == cfg
    assert model.model_name == "deepseek-chat"
    assert str(model.client.base_url).rstrip("/") == "https://custom.apiyi.example/v1"
    assert model.client.max_retries == 1


def test_create_model_requires_config_or_role() -> None:
    with pytest.raises(ValueError, match="config 或 role"):
        create_model()


def test_create_model_uses_responses_model_for_reasoning_tool_models(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("APIYI_API_KEY", "sk-apiyi-test")
    monkeypatch.delenv("APIYI_BASE_URL", raising=False)

    pulmo_model, _ = create_model(role="pulmonology")
    intake_model, _ = create_model(role="intake")

    assert isinstance(pulmo_model, OpenAIResponsesModel)
    assert isinstance(intake_model, OpenAIChatModel)
