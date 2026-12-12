"""configs/ct_quant_config.py：YAML 参数读取、路径解析、覆盖与非法字段快速失败。"""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from configs.ct_quant_config import CTQuantConfig, load_ct_quant_config


def test_load_default_ct_quant_config_resolves_paths_and_safe_metadata(
    tmp_path: Path,
) -> None:
    default_cfg = load_ct_quant_config()
    assert isinstance(default_cfg, CTQuantConfig)
    assert default_cfg.totalseg_python.is_absolute()
    assert default_cfg.cache_dir is not None and default_cfg.cache_dir.is_absolute()

    yaml_path = tmp_path / "ct_quant.yaml"
    yaml_path.write_text(
        "totalseg_python: /opt/anaconda3/envs/totalseg/bin/python\n"
        "device: mps\n"
        "enable_mps_fallback: true\n"
        "timeout_seconds: 600\n"
        "cache_dir: outputs/ct_quant_cache\n",
        encoding="utf-8",
    )
    cfg = load_ct_quant_config(config_path=yaml_path)

    assert cfg.totalseg_python == Path("/opt/anaconda3/envs/totalseg/bin/python")
    assert cfg.device == "mps"
    assert cfg.enable_mps_fallback is True
    assert cfg.timeout_seconds == 600
    assert cfg.cache_dir is not None and cfg.cache_dir.is_absolute()
    meta = cfg.safe_metadata()
    assert meta["device"] == "mps"
    assert meta["totalseg_python"] == str(cfg.totalseg_python)


def test_explicit_overrides_and_relative_paths(tmp_path: Path) -> None:
    cfg = load_ct_quant_config(
        device="cpu",
        enable_mps_fallback=False,
        timeout_seconds=120,
        cache_dir=tmp_path / "custom_quant_cache",
    )
    assert cfg.device == "cpu"
    assert cfg.enable_mps_fallback is False
    assert cfg.timeout_seconds == 120
    assert cfg.cache_dir == (tmp_path / "custom_quant_cache").resolve()


def test_invalid_device_or_extra_key_or_missing_file_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValidationError):
        load_ct_quant_config(device="tpu")

    bad_yaml = tmp_path / "ct_quant.yaml"
    bad_yaml.write_text(
        "totalseg_python: /usr/bin/python3\n"
        "unknown_key: true\n",
        encoding="utf-8",
    )
    with pytest.raises(ValidationError):
        load_ct_quant_config(config_path=bad_yaml)

    with pytest.raises(FileNotFoundError):
        load_ct_quant_config(config_path=tmp_path / "missing.yaml")
