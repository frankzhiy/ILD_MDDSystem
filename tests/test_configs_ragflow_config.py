"""configs/ragflow_config.py：配置来源唯一、环境变量覆盖与缺项快速失败。"""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from configs.ragflow_config import load_ragflow_config, load_ragflow_params


def test_missing_api_key_fails_fast(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("RAGFLOW_API_KEY", raising=False)
    with pytest.raises(ValueError, match="RAGFLOW_API_KEY"):
        load_ragflow_config()


def test_placeholder_api_key_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAGFLOW_API_KEY", "ragflow-your-api-key-here")
    with pytest.raises(ValueError, match="RAGFLOW_API_KEY"):
        load_ragflow_config()


def test_env_credentials_plus_yaml_params_and_safe_metadata(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("RAGFLOW_API_KEY", "ragflow-secret-token")
    monkeypatch.delenv("RAGFLOW_BASE_URL", raising=False)

    default_cfg = load_ragflow_config()
    assert default_cfg.api_key == "ragflow-secret-token"
    assert default_cfg.base_url
    assert default_cfg.dataset_id
    assert "ragflow-secret-token" not in repr(default_cfg)
    assert "api_key" not in default_cfg.safe_metadata()

    yaml_path = tmp_path / "ragflow.yaml"
    yaml_path.write_text(
        "base_url: http://localhost:8090\n"
        "dataset_id: ds-test\n"
        "page_size: 5\n"
        "top_k: 1024\n"
        "similarity_threshold: 0.2\n"
        "vector_similarity_weight: 0.3\n"
        "min_hits_for_fallback: 2\n"
        "timeout: 30.0\n",
        encoding="utf-8",
    )
    cfg = load_ragflow_config(config_path=yaml_path)

    assert cfg.api_key == "ragflow-secret-token"
    assert cfg.base_url == "http://localhost:8090"
    assert cfg.dataset_id == "ds-test"
    assert cfg.page_size == 5
    assert cfg.top_k == 1024
    assert cfg.similarity_threshold == 0.2
    assert cfg.vector_similarity_weight == 0.3
    assert cfg.min_hits_for_fallback == 2
    assert "ragflow-secret-token" not in repr(cfg)
    assert "api_key" not in cfg.safe_metadata()


def test_env_base_url_override_and_explicit_override_precedence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RAGFLOW_API_KEY", "ragflow-secret-token")
    monkeypatch.setenv("RAGFLOW_BASE_URL", "http://ragflow.internal:9380")

    env_cfg = load_ragflow_config()
    assert env_cfg.base_url == "http://ragflow.internal:9380"

    explicit_cfg = load_ragflow_config(
        base_url="http://explicit.local:8090",
        page_size=8,
        similarity_threshold=0.35,
    )
    assert explicit_cfg.base_url == "http://explicit.local:8090"
    assert explicit_cfg.page_size == 8
    assert explicit_cfg.similarity_threshold == 0.35


def test_extra_yaml_key_rejected(tmp_path: Path) -> None:
    bad_yaml = tmp_path / "ragflow.yaml"
    bad_yaml.write_text(
        "base_url: http://localhost:8090\n"
        "dataset_id: ds-1\n"
        "unknown_key: 123\n",
        encoding="utf-8",
    )
    with pytest.raises(ValidationError):
        load_ragflow_params(config_path=bad_yaml)
