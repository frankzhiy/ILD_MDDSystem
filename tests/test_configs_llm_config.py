"""configs/llm_config.py：配置来源唯一、缺项快速失败。"""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from configs.llm_config import DEFAULT_APIYI_BASE_URL, load_llm_config, load_llm_params

_REPO_YAML = """intake:
  model: gpt-4o-mini
  temperature: 0.0
  top_p: 1.0
  max_tokens: 4096
  timeout: 120
  max_retries: 2
"""


def test_unconfigured_role_fails_fast() -> None:
    with pytest.raises(ValueError, match="not configured"):
        load_llm_params("nonexistent_role")


def test_missing_api_key_fails_fast(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("APIYI_API_KEY", raising=False)
    with pytest.raises(ValueError, match="APIYI_API_KEY"):
        load_llm_config("intake")


def test_placeholder_api_key_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APIYI_API_KEY", "sk-your-apiyi-key-here")
    with pytest.raises(ValueError, match="APIYI_API_KEY"):
        load_llm_config("intake")


def test_env_credentials_plus_yaml_params(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    config_path = tmp_path / "llm.yaml"
    config_path.write_text(_REPO_YAML, encoding="utf-8")
    monkeypatch.setenv("APIYI_API_KEY", "sk-test-from-env")
    monkeypatch.delenv("APIYI_BASE_URL", raising=False)

    cfg = load_llm_config("intake", config_path=config_path)

    assert cfg.api_key == "sk-test-from-env"
    assert cfg.base_url == DEFAULT_APIYI_BASE_URL
    assert cfg.model == "gpt-4o-mini"
    # 凭据不得出现在 repr 或 Trace 元数据里
    assert "sk-test-from-env" not in repr(cfg)
    assert "api_key" not in cfg.safe_metadata()

    # 验证仓库默认 configs/llm.yaml 中各已配置角色均可正常解析（不耦合具体模型名）
    for role in (
        "intake",
        "radiology",
        "pulmonology",
        "rheumatology",
        "pathology",
        "chair",
        "reporter",
    ):
        role_cfg = load_llm_config(role)
        assert role_cfg.model
        assert "sk-test-from-env" not in repr(role_cfg)
        assert "api_key" not in role_cfg.safe_metadata()

    chair_params = load_llm_params("chair")
    assert chair_params.reasoning_effort == "high"
    reporter_params = load_llm_params("reporter")
    assert reporter_params.temperature == 0.35


def test_custom_yaml_and_explicit_overrides(tmp_path: Path) -> None:
    config_path = tmp_path / "llm.yaml"
    config_path.write_text(_REPO_YAML, encoding="utf-8")

    base = load_llm_params("intake", config_path=config_path)
    assert base.timeout == 120.0

    overridden = load_llm_params(
        "intake",
        config_path=config_path,
        model="gemini-2.5-pro",
        temperature=0.3,
        max_tokens=2048,
    )
    assert overridden.model == "gemini-2.5-pro"
    assert overridden.temperature == 0.3
    assert overridden.max_tokens == 2048
    assert overridden.timeout == 120.0


def test_out_of_range_parameters_rejected(tmp_path: Path) -> None:
    config_path = tmp_path / "llm.yaml"
    config_path.write_text(_REPO_YAML, encoding="utf-8")
    with pytest.raises(ValidationError):
        load_llm_params("intake", config_path=config_path, temperature=3.0)


def test_model_settings_conversion(tmp_path: Path) -> None:
    config_path = tmp_path / "llm.yaml"
    config_path.write_text(_REPO_YAML, encoding="utf-8")

    params = load_llm_params("intake", config_path=config_path, temperature=0.2, max_tokens=2048)
    assert params.model_settings() == {
        "temperature": 0.2,
        "top_p": 1.0,
        "max_tokens": 2048,
        "timeout": 120.0,
    }

    no_max_tokens = params.model_copy(update={"max_tokens": None})
    assert "max_tokens" not in no_max_tokens.model_settings()


def test_reasoning_role_params_and_max_steps_validation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    config_path = tmp_path / "llm.yaml"
    config_path.write_text(
        _REPO_YAML
        + "\npulmonology:\n"
        "  model: reasoning-test-model\n"
        "  reasoning_effort: medium\n"
        "  max_tokens: 6144\n"
        "  timeout: 120.0\n"
        "  max_retries: 2\n"
        "  max_steps: 6\n",
        encoding="utf-8",
    )
    params = load_llm_params("pulmonology", config_path=config_path)
    assert params.model == "reasoning-test-model"
    assert params.temperature is None
    assert params.top_p is None
    assert params.reasoning_effort == "medium"
    assert params.max_steps == 6
    settings = params.model_settings()
    assert "temperature" not in settings
    assert "top_p" not in settings
    assert "max_steps" not in settings
    assert settings["openai_reasoning_effort"] == "medium"

    monkeypatch.setenv("APIYI_API_KEY", "sk-test-from-env")
    cfg = load_llm_config("pulmonology", config_path=config_path)
    assert cfg.safe_metadata()["max_steps"] == 6
    assert cfg.safe_metadata()["reasoning_effort"] == "medium"

    with pytest.raises(ValidationError):
        load_llm_params("intake", config_path=config_path, max_steps=0)
    with pytest.raises(ValidationError):
        load_llm_params("intake", config_path=config_path, reasoning_effort="ultra")
