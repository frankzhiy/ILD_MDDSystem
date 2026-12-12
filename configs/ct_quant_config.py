"""本地 TotalSegmentator 3D CT 定量测量工具运行参数的唯一读取入口。"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator
import yaml

_REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = _REPO_ROOT / "configs" / "ct_quant.yaml"

QuantDevice = Literal["mps", "cpu", "gpu"]


class CTQuantConfig(BaseModel):
    """来自 configs/ct_quant.yaml 的本地 3D CT 定量测量配置。"""

    model_config = ConfigDict(extra="forbid")

    totalseg_python: Path
    device: QuantDevice = "mps"
    enable_mps_fallback: bool = True
    timeout_seconds: int = Field(default=600, ge=30, le=3600)
    cache_dir: Path | None = None

    @model_validator(mode="after")
    def _validate_and_resolve(self) -> CTQuantConfig:
        raw_py = self.totalseg_python.expanduser()
        resolved_py = (
            Path(os.path.abspath(str(raw_py)))
            if raw_py.is_absolute()
            else Path(os.path.abspath(str(_REPO_ROOT / raw_py)))
        )
        object.__setattr__(self, "totalseg_python", resolved_py)

        if self.cache_dir is not None:
            raw_cache = self.cache_dir.expanduser()
            resolved_cache = (
                raw_cache.resolve()
                if raw_cache.is_absolute()
                else (_REPO_ROOT / raw_cache).resolve()
            )
            object.__setattr__(self, "cache_dir", resolved_cache)

        return self

    def safe_metadata(self) -> dict[str, Any]:
        """返回可安全写入 Trace 的配置字典。"""
        return {
            "totalseg_python": str(self.totalseg_python),
            "device": self.device,
            "enable_mps_fallback": self.enable_mps_fallback,
            "timeout_seconds": self.timeout_seconds,
            "cache_dir": str(self.cache_dir) if self.cache_dir is not None else None,
        }


def load_ct_quant_config(
    *,
    config_path: Path | None = None,
    **overrides: Any,
) -> CTQuantConfig:
    """从 configs/ct_quant.yaml 读取并校验本地 ct_quant 参数。"""
    target = config_path if config_path is not None else DEFAULT_CONFIG_PATH
    if not target.is_file():
        raise FileNotFoundError(f"CTQuant config file not found: {target}")

    raw = yaml.safe_load(target.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Expected YAML mapping at top level of {target}")

    clean_overrides = {k: v for k, v in overrides.items() if v is not None}
    merged = {**raw, **clean_overrides}
    return CTQuantConfig.model_validate(merged)
