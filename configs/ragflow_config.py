"""RAGFlow 凭据与检索参数的唯一读取入口。

两类配置各有且只有一个来源：
* 凭据（`RAGFLOW_API_KEY`）与可选地址覆盖（`RAGFLOW_BASE_URL`）只来自环境变量；
* 检索参数（`base_url`、`dataset_id`、`page_size`、`top_k` 等）只来自 `configs/ragflow.yaml`。

本模块不解析 `.env` 文件。本地开发需要时由 shell 载入，参考 `.env.example`。
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field
import yaml

_REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = _REPO_ROOT / "configs" / "ragflow.yaml"

_API_KEY_ENV = "RAGFLOW_API_KEY"
_BASE_URL_ENV = "RAGFLOW_BASE_URL"
_PLACEHOLDER_KEY = "ragflow-your-api-key-here"


class RagFlowParams(BaseModel):
    """来自 configs/ragflow.yaml 的检索运行参数。"""

    model_config = ConfigDict(extra="forbid")

    base_url: str = "http://localhost:8090"
    dataset_id: str
    page_size: int = Field(default=5, ge=1)
    top_k: int = Field(default=1024, ge=1)
    similarity_threshold: float = Field(default=0.2, ge=0.0, le=1.0)
    vector_similarity_weight: float = Field(default=0.3, ge=0.0, le=1.0)
    min_hits_for_fallback: int = Field(default=2, ge=1)
    timeout: float = Field(default=30.0, gt=0.0)


class RagFlowConfig(RagFlowParams):
    """凭据 + 检索参数的完整运行配置。"""

    api_key: str = Field(repr=False)

    def safe_metadata(self) -> dict[str, Any]:
        """返回可安全写入 Trace 的非敏感检索设置。"""
        return {
            "base_url": self.base_url,
            "dataset_id": self.dataset_id,
            "page_size": self.page_size,
            "top_k": self.top_k,
            "similarity_threshold": self.similarity_threshold,
            "vector_similarity_weight": self.vector_similarity_weight,
            "min_hits_for_fallback": self.min_hits_for_fallback,
            "timeout": self.timeout,
        }


def load_ragflow_params(
    *,
    config_path: Path | None = None,
    **overrides: Any,
) -> RagFlowParams:
    """从 configs/ragflow.yaml 读取并校验检索参数。"""
    target = config_path if config_path is not None else DEFAULT_CONFIG_PATH
    if not target.is_file():
        raise FileNotFoundError(f"RAGFlow config file not found: {target}")

    raw = yaml.safe_load(target.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Expected YAML mapping at top level of {target}")

    clean_overrides = {k: v for k, v in overrides.items() if v is not None}
    merged = {**raw, **clean_overrides}
    return RagFlowParams.model_validate(merged)


def load_ragflow_config(
    *,
    config_path: Path | None = None,
    **overrides: Any,
) -> RagFlowConfig:
    """从环境变量取凭据、从 configs/ragflow.yaml 取检索参数，合成运行配置。"""
    api_key = os.environ.get(_API_KEY_ENV, "").strip()
    if not api_key or api_key == _PLACEHOLDER_KEY:
        raise ValueError(
            f"{_API_KEY_ENV} 缺失或仍是占位值。运行前请在环境中导出该变量。"
        )

    clean_overrides = {k: v for k, v in overrides.items() if v is not None}
    env_base_url = os.environ.get(_BASE_URL_ENV, "").strip()
    if "base_url" not in clean_overrides and env_base_url:
        clean_overrides["base_url"] = env_base_url

    params = load_ragflow_params(config_path=config_path, **clean_overrides)
    return RagFlowConfig(api_key=api_key, **params.model_dump())
