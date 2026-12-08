"""CT 视觉观察记录契约与基于影像指纹的磁盘缓存。"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel

from configs.ct_reader_config import CTReaderConfig

ObservationKind = Literal["overview", "probe"]


class CTObservationRecord(BaseModel):
    """单次 NV-Reason-CT 视觉观察或追问的完整留痕记录。"""

    obs_id: str
    kind: ObservationKind
    prompt: str
    text: str
    cached: bool = False
    elapsed_s: float | None = None
    ct_geometry: dict[str, Any] | None = None


def build_cache_key(
    fingerprint: str,
    kind: ObservationKind,
    prompt: str,
    config: CTReaderConfig,
    *,
    max_new_tokens: int,
) -> str:
    """根据影像指纹、调用类型、英文提示词与关键推理配置生成确定性缓存键。"""
    payload = {
        "fingerprint": fingerprint,
        "kind": kind,
        "prompt": prompt,
        "weights_path": str(config.weights_path),
        "anatomy_region": config.anatomy_region,
        "precision": config.precision,
        "prefill_reuse": config.prefill_reuse,
        "enable_thinking": config.enable_thinking,
        "max_new_tokens": max_new_tokens,
    }
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def cache_file_path(cache_dir: Path, key: str) -> Path:
    """返回指定缓存键对应的 JSON 文件路径。"""
    return cache_dir / f"{key}.json"


def read_cached_observation(cache_dir: Path, key: str) -> dict[str, Any] | None:
    """命中缓存时返回原始观察载荷，未命中返回 None。"""
    path = cache_file_path(cache_dir, key)
    if not path.is_file():
        return None
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"CT observation cache file is malformed: {path}")
    return raw


def write_cached_observation(
    cache_dir: Path,
    key: str,
    payload: dict[str, Any],
) -> None:
    """将确定性视觉观察输出写入磁盘缓存。"""
    path = cache_file_path(cache_dir, key)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
