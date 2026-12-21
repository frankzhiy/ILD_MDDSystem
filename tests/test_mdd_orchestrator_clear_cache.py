"""mdd_orchestrator/clear_cache.py：CT 视觉与定量缓存定向清理与独立脚本运行测试。"""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import pytest

from mdd_orchestrator import clear_cache


def test_clear_cache_direct_script_execution_from_any_cwd(tmp_path: Path) -> None:
    script = Path(__file__).resolve().parents[1] / "mdd_orchestrator" / "clear_cache.py"
    proc = subprocess.run(
        [sys.executable, str(script), "--help"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "ct_reader" in proc.stdout
    assert "ct_quant" in proc.stdout


def test_clear_caches_targets_only_selected_dirs(tmp_path: Path) -> None:
    reader_dir = tmp_path / "ct_reader_cache"
    quant_dir = tmp_path / "ct_quant_cache"
    mdd_dir = tmp_path / "mdd"
    reader_dir.mkdir()
    quant_dir.mkdir()
    mdd_dir.mkdir()

    (reader_dir / "obs.json").write_text("{}", encoding="utf-8")
    quant_entry = quant_dir / "abc123"
    quant_entry.mkdir()
    (quant_entry / "quant.json").write_text("{}", encoding="utf-8")
    (mdd_dir / "decision.json").write_text("{}", encoding="utf-8")

    res_reader = clear_cache.clear_caches(
        "ct_reader",
        ct_reader_dir=reader_dir,
        ct_quant_dir=quant_dir,
    )
    assert res_reader["ct_reader"][0] == 1
    assert "ct_quant" not in res_reader
    assert reader_dir.is_dir() and list(reader_dir.iterdir()) == []
    assert quant_entry.is_dir()
    assert (mdd_dir / "decision.json").is_file()

    res_all = clear_cache.clear_caches(
        "all",
        ct_reader_dir=reader_dir,
        ct_quant_dir=quant_dir,
    )
    assert res_all["ct_reader"] == (0, 0)
    assert res_all["ct_quant"][0] == 1
    assert quant_dir.is_dir() and list(quant_dir.iterdir()) == []
    assert (mdd_dir / "decision.json").is_file()


def test_clear_cache_cli_interactive_and_cancel(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    reader_dir = tmp_path / "reader"
    quant_dir = tmp_path / "quant"
    reader_dir.mkdir()
    quant_dir.mkdir()
    (reader_dir / "a.json").write_text("1234", encoding="utf-8")
    (quant_dir / "b.json").write_text("5678", encoding="utf-8")

    monkeypatch.setattr(clear_cache, "load_ct_reader_config", lambda: type("C", (), {"cache_dir": reader_dir})())
    monkeypatch.setattr(clear_cache, "load_ct_quant_config", lambda: type("C", (), {"cache_dir": quant_dir})())
    monkeypatch.setattr(clear_cache.sys.stdin, "isatty", lambda: True)

    # 选 1 并取消，不得删除文件
    answers = iter(["1", "n"])
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(answers))
    clear_cache.main([])
    assert (reader_dir / "a.json").is_file()
    assert (quant_dir / "b.json").is_file()

    # 选 2 并回车确认，仅清定量缓存
    answers = iter(["2", ""])
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(answers))
    clear_cache.main([])
    assert (reader_dir / "a.json").is_file()
    assert not (quant_dir / "b.json").exists()

    # 非交互式 --target ct_reader --yes
    monkeypatch.setattr(clear_cache.sys.stdin, "isatty", lambda: False)
    clear_cache.main(["--target", "ct_reader", "--yes"])
    assert not (reader_dir / "a.json").exists()
