"""configs/llm_config.py：配置来源唯一、缺项快速失败。"""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from configs.llm_config import (
    DEFAULT_APIYI_BASE_URL,
    DEFAULT_OLLAMA_BASE_URL,
    load_llm_config,
    load_llm_params,
)

_REPO_YAML = """pulmonology:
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
        load_llm_config("pulmonology", profile="qwen4-max")


def test_placeholder_api_key_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APIYI_API_KEY", "sk-your-apiyi-key-here")
    with pytest.raises(ValueError, match="APIYI_API_KEY"):
        load_llm_config("pulmonology", profile="qwen4-max")


def test_env_credentials_plus_yaml_params(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    config_path = tmp_path / "llm.yaml"
    config_path.write_text(_REPO_YAML, encoding="utf-8")
    monkeypatch.setenv("APIYI_API_KEY", "sk-test-from-env")
    monkeypatch.delenv("APIYI_BASE_URL", raising=False)

    cfg = load_llm_config("pulmonology", config_path=config_path)

    assert cfg.api_key == "sk-test-from-env"
    assert cfg.base_url == DEFAULT_APIYI_BASE_URL
    assert cfg.model == "gpt-4o-mini"
    # 凭据不得出现在 repr 或 Trace 元数据里
    assert "sk-test-from-env" not in repr(cfg)
    assert "api_key" not in cfg.safe_metadata()

    # 验证仓库默认 configs/llm.yaml 中各已配置角色均可正常解析（不耦合具体模型名）
    for role in (
        "radiology",
        "pulmonology",
        "rheumatology",
        "pathology",
        "chair",
        "independent",
        "reporter",
    ):
        role_cfg = load_llm_config(role)
        assert role_cfg.model
        assert "sk-test-from-env" not in repr(role_cfg)
        assert "api_key" not in role_cfg.safe_metadata()

    chair_params = load_llm_params("chair")
    assert load_llm_params("independent").model != chair_params.model
    assert chair_params.provider == "apiyi"
    assert chair_params.model == "gpt-6.1-sol"
    assert chair_params.reasoning_effort == "medium"
    assert chair_params.temperature is None
    assert chair_params.top_p is None
    assert chair_params.max_tokens == 32768
    assert chair_params.timeout == 180.0
    assert chair_params.max_steps == 12
    for specialist_role in ("radiology", "pulmonology", "rheumatology", "pathology"):
        sp_params = load_llm_params(specialist_role)
        assert sp_params.provider == "apiyi"
        assert sp_params.model == "gpt-6.1-sol"
        assert sp_params.reasoning_effort == "low"
        assert sp_params.temperature is None
        assert sp_params.max_steps == (14 if specialist_role == "radiology" else 10)
    reporter_params = load_llm_params("reporter")
    assert reporter_params.provider == "apiyi"
    assert reporter_params.model == "gemini-4-neon"
    assert reporter_params.timeout == 240.0
    assert reporter_params.max_steps == 4


def test_custom_yaml_and_explicit_overrides(tmp_path: Path) -> None:
    config_path = tmp_path / "llm.yaml"
    config_path.write_text(_REPO_YAML, encoding="utf-8")

    base = load_llm_params("pulmonology", config_path=config_path)
    assert base.timeout == 120.0

    overridden = load_llm_params(
        "pulmonology",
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
        load_llm_params("pulmonology", config_path=config_path, temperature=3.0)


def test_model_settings_conversion(tmp_path: Path) -> None:
    config_path = tmp_path / "llm.yaml"
    config_path.write_text(_REPO_YAML, encoding="utf-8")

    params = load_llm_params("pulmonology", config_path=config_path, temperature=0.2, max_tokens=2048)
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
        + "\nchair:\n"
        "  model: reasoning-test-model\n"
        "  reasoning_effort: medium\n"
        "  max_tokens: 6144\n"
        "  timeout: 120.0\n"
        "  max_retries: 2\n"
        "  max_steps: 6\n",
        encoding="utf-8",
    )
    params = load_llm_params("chair", config_path=config_path)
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
    cfg = load_llm_config("chair", config_path=config_path)
    assert cfg.safe_metadata()["max_steps"] == 6
    assert cfg.safe_metadata()["reasoning_effort"] == "medium"

    with pytest.raises(ValidationError):
        load_llm_params("pulmonology", config_path=config_path, max_steps=0)
    with pytest.raises(ValidationError):
        load_llm_params("pulmonology", config_path=config_path, reasoning_effort="ultra")


def test_repo_model_profiles_switch_and_keep_role_overrides() -> None:
    local_chair = load_llm_params("chair", profile="qwen4-35b-a3b-nvfp4")
    assert local_chair.provider == "ollama"
    assert local_chair.model == "qwen4:35b-a3b-nvfp4"
    assert local_chair.temperature == 0.6
    assert local_chair.top_p == 0.95
    assert local_chair.reasoning_effort == "medium"
    assert local_chair.max_tokens == 32768
    assert local_chair.timeout == 180.0
    assert local_chair.max_steps == 12

    qwen_chair = load_llm_params("chair", profile="qwen4-max")
    assert qwen_chair.provider == "apiyi"
    assert qwen_chair.model == "qwen4-max"
    assert qwen_chair.temperature == 0.6
    assert qwen_chair.top_p == 0.95
    assert qwen_chair.reasoning_effort == "medium"
    assert qwen_chair.max_tokens == 32768
    assert qwen_chair.timeout == 180.0
    assert qwen_chair.max_steps == 12

    gpt61_chair = load_llm_params("chair", profile="gpt-6.1-sol")
    assert gpt61_chair.provider == "apiyi"
    assert gpt61_chair.model == "gpt-6.1-sol"
    assert gpt61_chair.reasoning_effort == "medium"
    assert gpt61_chair.temperature is None
    assert gpt61_chair.max_tokens == 32768
    assert gpt61_chair.timeout == 180.0
    assert gpt61_chair.max_steps == 12
    assert load_llm_params("pulmonology", profile="gpt-6.1-sol").reasoning_effort == "low"

    gpt_chair = load_llm_params("chair", profile="gpt-6.2-sol")
    assert gpt_chair.provider == "apiyi"
    assert gpt_chair.model == "gpt-6.2-sol"
    assert gpt_chair.reasoning_effort == "medium"
    assert gpt_chair.temperature is None
    assert gpt_chair.max_tokens == 32768
    assert gpt_chair.timeout == 180.0
    assert gpt_chair.max_steps == 12
    assert load_llm_params("pulmonology", profile="gpt-6.2-sol").reasoning_effort == "medium"

    neon_chair = load_llm_params("chair", profile="gemini-4-neon")
    assert neon_chair.provider == "apiyi"
    assert neon_chair.model == "gemini-4-neon"
    assert neon_chair.temperature == 0.35
    assert neon_chair.top_p == 1.0
    assert neon_chair.max_tokens == 32768


def test_ollama_provider_skips_apiyi_key_and_supports_base_url_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("APIYI_API_KEY", raising=False)
    monkeypatch.delenv("OLLAMA_BASE_URL", raising=False)
    monkeypatch.delenv("OLLAMA_API_KEY", raising=False)

    for role in ("pulmonology", "chair"):
        cfg = load_llm_config(role, profile="qwen4-35b-a3b-nvfp4")
        assert cfg.provider == "ollama"
        assert cfg.base_url == DEFAULT_OLLAMA_BASE_URL
        meta = cfg.safe_metadata()
        assert meta["provider"] == "ollama"
        assert "api_key" not in meta

    monkeypatch.setenv("OLLAMA_BASE_URL", "http://127.0.0.1:11435/v1")
    custom_cfg = load_llm_config("chair", profile="qwen4-35b-a3b-nvfp4")
    assert custom_cfg.base_url == "http://127.0.0.1:11435/v1"

    with pytest.raises(ValidationError):
        load_llm_params("chair", provider="unknown-provider")


def test_model_profile_merge_precedence_and_validation(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    (models_dir / "alpha.yaml").write_text(
        "model: alpha-1\n"
        "temperature: 0.1\n"
        "top_p: 0.8\n"
        "max_tokens: 4096\n"
        "timeout: 90.0\n"
        "max_retries: 1\n",
        encoding="utf-8",
    )
    (models_dir / "nested.yaml").write_text(
        "profile: alpha\n"
        "model: nested-1\n",
        encoding="utf-8",
    )
    config_path = tmp_path / "llm.yaml"
    config_path.write_text(
        "chair:\n"
        "  profile: alpha\n"
        "  max_tokens: 8192\n"
        "  max_steps: 6\n"
        "empty_profile:\n"
        "  profile: ''\n"
        "null_profile:\n"
        "  profile: null\n"
        "traversal_profile:\n"
        "  profile: ../alpha\n"
        "missing_profile:\n"
        "  profile: nonexistent\n"
        "nested_profile:\n"
        "  profile: nested\n",
        encoding="utf-8",
    )

    merged = load_llm_params("chair", config_path=config_path, temperature=0.4)
    assert merged.model == "alpha-1"
    assert merged.temperature == 0.4
    assert merged.top_p == 0.8
    assert merged.max_tokens == 8192
    assert merged.timeout == 90.0
    assert merged.max_retries == 1
    assert merged.max_steps == 6

    with pytest.raises(FileNotFoundError, match="nonexistent.yaml"):
        load_llm_params("missing_profile", config_path=config_path)

    for bad_role in ("empty_profile", "null_profile", "traversal_profile", "nested_profile"):
        with pytest.raises(ValueError):
            load_llm_params(bad_role, config_path=config_path)

    with pytest.raises(ValueError):
        load_llm_params("chair", config_path=config_path, profile="../alpha")
