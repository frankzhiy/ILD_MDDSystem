"""configs/ct_reader_config.py：YAML 参数读取、路径解析、覆盖与非法组合快速失败。"""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from configs.ct_reader_config import CTReaderConfig, load_ct_reader_config


def test_load_default_ct_reader_config_resolves_paths_and_safe_metadata(
    tmp_path: Path,
) -> None:
    default_cfg = load_ct_reader_config()
    assert isinstance(default_cfg, CTReaderConfig)
    assert default_cfg.weights_path.is_absolute()
    assert default_cfg.cache_dir is not None and default_cfg.cache_dir.is_absolute()

    yaml_path = tmp_path / "ct_reader.yaml"
    yaml_path.write_text(
        "weights_path: models/MLX-Reason-CT\n"
        "anatomy_region: chest\n"
        "precision: fast-bf16\n"
        "prefill_reuse: exact\n"
        "cache_chunk_size: 256\n"
        "enable_thinking: false\n"
        "overview_max_new_tokens: 1536\n"
        "probe_max_new_tokens: 768\n"
        "cache_dir: outputs/ct_reader_cache\n",
        encoding="utf-8",
    )
    cfg = load_ct_reader_config(config_path=yaml_path)

    assert cfg.weights_path.is_absolute()
    assert cfg.weights_path.name == "MLX-Reason-CT"
    assert cfg.anatomy_region == "chest"
    assert cfg.precision == "fast-bf16"
    assert cfg.prefill_reuse == "exact"
    assert cfg.cache_chunk_size == 256
    assert cfg.enable_thinking is False
    assert cfg.overview_max_new_tokens == 1536
    assert cfg.probe_max_new_tokens == 768
    assert cfg.cache_dir is not None and cfg.cache_dir.is_absolute()
    meta = cfg.safe_metadata()
    assert meta["precision"] == "fast-bf16"
    assert meta["weights_path"] == str(cfg.weights_path)


def test_explicit_overrides_and_relative_paths(tmp_path: Path) -> None:
    cfg = load_ct_reader_config(
        precision="source-bf16",
        prefill_reuse="exact",
        cache_chunk_size=0,
        overview_max_new_tokens=1024,
        cache_dir=tmp_path / "custom_cache",
    )
    assert cfg.precision == "source-bf16"
    assert cfg.cache_chunk_size == 0
    assert cfg.overview_max_new_tokens == 1024
    assert cfg.cache_dir == (tmp_path / "custom_cache").resolve()


def test_invalid_prefill_reuse_or_chunk_size_rejected(tmp_path: Path) -> None:
    yaml_path = tmp_path / "ct_reader.yaml"
    yaml_path.write_text(
        "weights_path: models/MLX-Reason-CT\n"
        "precision: source-bf16\n"
        "prefill_reuse: fast\n",
        encoding="utf-8",
    )
    with pytest.raises(ValidationError):
        load_ct_reader_config(config_path=yaml_path)

    with pytest.raises(ValidationError):
        load_ct_reader_config(cache_chunk_size=128)


def test_extra_yaml_key_and_missing_file_rejected(tmp_path: Path) -> None:
    bad_yaml = tmp_path / "ct_reader.yaml"
    bad_yaml.write_text(
        "weights_path: models/MLX-Reason-CT\n"
        "unknown_key: true\n",
        encoding="utf-8",
    )
    with pytest.raises(ValidationError):
        load_ct_reader_config(config_path=bad_yaml)

    with pytest.raises(FileNotFoundError):
        load_ct_reader_config(config_path=tmp_path / "missing.yaml")
