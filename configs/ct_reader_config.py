"""本地 MLX-Reason-CT 视觉感知器运行参数的唯一读取入口。"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator
import yaml

_REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = _REPO_ROOT / "configs" / "ct_reader.yaml"

AnatomyRegion = Literal["chest", "abdomen"]
PrecisionProfile = Literal["fast-bf16", "source-bf16"]
PrefillReuse = Literal["exact", "fast"]


class CTReaderConfig(BaseModel):
    """来自 configs/ct_reader.yaml 的本地 3D CT 视觉模型配置。"""

    model_config = ConfigDict(extra="forbid")

    weights_path: Path
    anatomy_region: AnatomyRegion | None = "chest"
    precision: PrecisionProfile = "fast-bf16"
    prefill_reuse: PrefillReuse = "exact"
    cache_chunk_size: int = Field(default=256, ge=0)
    enable_thinking: bool = False
    overview_max_new_tokens: int = Field(default=1536, ge=1, le=8192)
    probe_max_new_tokens: int = Field(default=768, ge=1, le=8192)
    cache_dir: Path | None = None

    @model_validator(mode="after")
    def _validate_and_resolve(self) -> CTReaderConfig:
        if self.prefill_reuse == "fast" and self.precision != "fast-bf16":
            raise ValueError('prefill_reuse="fast" 仅支持 precision="fast-bf16"')
        if self.cache_chunk_size != 0 and self.cache_chunk_size % 256 != 0:
            raise ValueError("cache_chunk_size 必须为 0 或 256 的正整数倍")

        resolved_weights = (
            self.weights_path
            if self.weights_path.is_absolute()
            else (_REPO_ROOT / self.weights_path)
        )
        object.__setattr__(self, "weights_path", resolved_weights.resolve())

        if self.cache_dir is not None:
            resolved_cache = (
                self.cache_dir
                if self.cache_dir.is_absolute()
                else (_REPO_ROOT / self.cache_dir)
            )
            object.__setattr__(self, "cache_dir", resolved_cache.resolve())

        return self

    def safe_metadata(self) -> dict[str, Any]:
        """返回可安全写入 Trace 的配置字典。"""
        return {
            "weights_path": str(self.weights_path),
            "anatomy_region": self.anatomy_region,
            "precision": self.precision,
            "prefill_reuse": self.prefill_reuse,
            "cache_chunk_size": self.cache_chunk_size,
            "enable_thinking": self.enable_thinking,
            "overview_max_new_tokens": self.overview_max_new_tokens,
            "probe_max_new_tokens": self.probe_max_new_tokens,
            "cache_dir": str(self.cache_dir) if self.cache_dir is not None else None,
        }


def load_ct_reader_config(
    *,
    config_path: Path | None = None,
    **overrides: Any,
) -> CTReaderConfig:
    """从 configs/ct_reader.yaml 读取并校验本地 ct_reader 参数。"""
    target = config_path if config_path is not None else DEFAULT_CONFIG_PATH
    if not target.is_file():
        raise FileNotFoundError(f"CTReader config file not found: {target}")

    raw = yaml.safe_load(target.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Expected YAML mapping at top level of {target}")

    clean_overrides = {k: v for k, v in overrides.items() if v is not None}
    merged = {**raw, **clean_overrides}
    return CTReaderConfig.model_validate(merged)
