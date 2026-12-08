"""IntakeRecord 的逐病例磁盘缓存。"""

from __future__ import annotations

from pathlib import Path

from schemas.case_views import IntakeRecord


def cache_path(cache_dir: Path, case_id: str) -> Path:
    """返回指定病例的缓存文件路径。"""
    return cache_dir / f"{case_id}_intake.json"


def read_cached(cache_dir: Path, case_id: str) -> IntakeRecord | None:
    """命中则返回缓存记录，未命中返回 None。"""
    path = cache_path(cache_dir, case_id)
    if not path.is_file():
        return None
    return IntakeRecord.model_validate_json(path.read_text(encoding="utf-8"))


def write_cached(cache_dir: Path, record: IntakeRecord) -> None:
    """把抽取结果写入缓存。"""
    path = cache_path(cache_dir, record.case_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(record.model_dump_json(indent=2), encoding="utf-8")
