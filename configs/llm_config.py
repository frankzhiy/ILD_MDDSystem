"""LLM 接入凭据与各角色采样参数的唯一读取入口。

两类配置各有且只有一个来源：
* 凭据与地址：
  * `provider == "apiyi"`：`APIYI_API_KEY` / `APIYI_BASE_URL` 只来自环境变量；
  * `provider == "ollama"`：默认直连 `http://localhost:11434/v1`（可选 `OLLAMA_BASE_URL` / `OLLAMA_API_KEY` 覆盖），不校验 `APIYI_API_KEY`。
* 采样参数（provider、模型名、temperature 等）来自 `configs/llm.yaml` 及其引用的 `configs/models/<profile>.yaml`。

本模块不解析 `.env` 文件。本地开发需要时由 shell 载入，参考 `.env.example`。
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field
from pydantic_ai import ModelSettings
import yaml

_REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_APIYI_BASE_URL = "https://api.apiyi.com/v1"
DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434/v1"
DEFAULT_CONFIG_PATH = _REPO_ROOT / "configs" / "llm.yaml"

_API_KEY_ENV = "APIYI_API_KEY"
_BASE_URL_ENV = "APIYI_BASE_URL"
_PLACEHOLDER_KEY = "sk-your-apiyi-key-here"

_OLLAMA_BASE_URL_ENV = "OLLAMA_BASE_URL"
_OLLAMA_API_KEY_ENV = "OLLAMA_API_KEY"
_DEFAULT_OLLAMA_API_KEY = "ollama"

LLMProvider = Literal["apiyi", "ollama"]
ReasoningEffort = Literal["low", "medium", "high", "xhigh", "max"]


class LLMParams(BaseModel):
    """来自 configs/llm.yaml 的单角色模型与采样/推理参数。"""

    model_config = ConfigDict(extra="forbid")

    provider: LLMProvider = "apiyi"
    model: str = "gpt-4o-mini"
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    top_p: float | None = Field(default=None, gt=0.0, le=1.0)
    reasoning_effort: ReasoningEffort | None = None
    max_tokens: int | None = Field(default=4096, gt=0)
    timeout: float = Field(default=120.0, gt=0.0)
    max_retries: int = Field(default=2, ge=0)
    max_steps: int | None = Field(default=None, ge=1)

    def model_settings(self) -> ModelSettings:
        """返回传给 pydantic-ai 的 ModelSettings。"""
        settings: ModelSettings = {
            "timeout": self.timeout,
        }
        if self.temperature is not None:
            settings["temperature"] = self.temperature
        if self.top_p is not None:
            settings["top_p"] = self.top_p
        if self.reasoning_effort is not None:
            settings["openai_reasoning_effort"] = self.reasoning_effort
        if self.max_tokens is not None:
            settings["max_tokens"] = self.max_tokens
        return settings


class LLMConfig(LLMParams):
    """凭据 + 参数的完整运行配置。"""

    api_key: str = Field(repr=False)
    base_url: str = DEFAULT_APIYI_BASE_URL

    def safe_metadata(self) -> dict[str, Any]:
        """返回可安全写入 Trace 的非敏感运行设置。"""
        return {
            "provider": self.provider,
            "base_url": self.base_url,
            "model": self.model,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "reasoning_effort": self.reasoning_effort,
            "max_tokens": self.max_tokens,
            "timeout": self.timeout,
            "max_retries": self.max_retries,
            "max_steps": self.max_steps,
        }


def _load_model_profile(
    profile_name: object,
    *,
    models_dir: Path,
) -> dict[str, Any]:
    """从 configs/models/<profile>.yaml 读取单模型预设参数。"""
    if not isinstance(profile_name, str):
        raise ValueError(f"Model profile must be a non-empty string, got {profile_name!r}")
    name = profile_name.strip()
    if not name or "/" in name or "\\" in name or ".." in name or Path(name).name != name:
        raise ValueError(f"Invalid model profile name: {profile_name!r}")

    profile_path = models_dir / f"{name}.yaml"
    if not profile_path.is_file():
        raise FileNotFoundError(f"Model profile file not found: {profile_path}")

    raw = yaml.safe_load(profile_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Expected YAML mapping at top level of {profile_path}")
    if "profile" in raw:
        raise ValueError(f"Nested 'profile' reference is not allowed in {profile_path}")
    return raw


def load_llm_params(
    role: str,
    *,
    config_path: Path | None = None,
    **overrides: Any,
) -> LLMParams:
    """从 configs/llm.yaml（及可选 configs/models/<profile>.yaml）读取单角色参数。"""
    target = config_path if config_path is not None else DEFAULT_CONFIG_PATH
    if not target.is_file():
        raise FileNotFoundError(f"LLM config file not found: {target}")

    raw = yaml.safe_load(target.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Expected YAML mapping at top level of {target}")

    role_section = raw.get(role)
    if not isinstance(role_section, dict):
        raise ValueError(f"Role '{role}' is not configured in {target}")

    clean_overrides = {k: v for k, v in overrides.items() if v is not None}
    has_profile = "profile" in clean_overrides or "profile" in role_section
    if has_profile:
        profile_name = (
            clean_overrides.pop("profile")
            if "profile" in clean_overrides
            else role_section["profile"]
        )
        profile_raw = _load_model_profile(
            profile_name,
            models_dir=target.parent / "models",
        )
        role_overrides = {k: v for k, v in role_section.items() if k != "profile"}
        merged = {**profile_raw, **role_overrides, **clean_overrides}
    else:
        merged = {**role_section, **clean_overrides}
    return LLMParams.model_validate(merged)


def load_llm_config(
    role: str,
    *,
    config_path: Path | None = None,
    **overrides: Any,
) -> LLMConfig:
    """从环境变量取凭据、从 configs/llm.yaml 取参数，合成运行配置。"""
    params = load_llm_params(role, config_path=config_path, **overrides)
    if params.provider == "ollama":
        base_url = os.environ.get(_OLLAMA_BASE_URL_ENV, "").strip() or DEFAULT_OLLAMA_BASE_URL
        api_key = os.environ.get(_OLLAMA_API_KEY_ENV, "").strip() or _DEFAULT_OLLAMA_API_KEY
    else:
        api_key = os.environ.get(_API_KEY_ENV, "").strip()
        if not api_key or api_key == _PLACEHOLDER_KEY:
            raise ValueError(
                f"{_API_KEY_ENV} 缺失或仍是占位值。运行前请在环境中导出该变量。"
            )
        base_url = os.environ.get(_BASE_URL_ENV, "").strip() or DEFAULT_APIYI_BASE_URL
    return LLMConfig(api_key=api_key, base_url=base_url, **params.model_dump())
