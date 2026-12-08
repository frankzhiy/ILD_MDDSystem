"""专科 Agent 公共入口：加载全队唯一静态团队规约。"""

from __future__ import annotations

from pathlib import Path

_SHARED_MENTAL_MODEL_PATH = Path(__file__).resolve().parent / "shared_mental_model.md"


def load_shared_mental_model() -> str:
    """读取全队唯一的静态团队规约文本。"""
    return _SHARED_MENTAL_MODEL_PATH.read_text(encoding="utf-8").strip()
