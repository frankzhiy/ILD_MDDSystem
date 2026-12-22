"""mdd_orchestrator/cli.py：VS Code 直接点击运行、无参数交互选参、.env 载入与报告打开测试。"""

from __future__ import annotations

import csv
import json
from pathlib import Path
import subprocess
import sys

import pytest

from intake.project import build_case_views
from mdd_orchestrator import cli
from schemas.case_views import CaseInput, CaseViews
from schemas.mdd_decision import MDDDecision, MDDRunMetrics, MDDTrace
from schemas.mdd_state import MergedEvidenceSummary, RecommendedWorkup
from schemas.specialist_opinion import SpecialistOpinion
from tests.factories import make_case_input, make_ild_record_json


def _fake_trace(case_id: str) -> MDDTrace:
    views = build_case_views(make_case_input(case_id))
    op = SpecialistOpinion(case_id=case_id, specialty="pulmonology", clinical_summary="摘要")
    return MDDTrace(
        run_id="cli01",
        timestamp="20261209_123000",
        case_id=case_id,
        ablation_mode="A",
        case_views=views,
        initial_opinions={"pulmonology": op},
        latest_opinions={"pulmonology": op},
        merged_evidence=MergedEvidenceSummary(),
        decision=MDDDecision(
            case_id=case_id,
            ablation_mode="A",
            final_stage=1,
            recommended_workups=[RecommendedWorkup(
                item="病史", priority="essential", purpose="明确病程", expected_impact="判断进展",
                feasibility_note="可访谈",
            )],
            stage_rationale="待补查",
            narrative_report_md="# Stage 1",
        ),
        metrics=MDDRunMetrics(
            ablation_mode="A",
            active_specialties=["pulmonology"],
            has_hrct=False,
            arbitration_rounds_used=0,
        ),
    )


def test_cli_direct_script_execution_from_any_cwd(tmp_path: Path) -> None:
    cli_path = Path(__file__).resolve().parents[1] / "mdd_orchestrator" / "cli.py"
    proc = subprocess.run(
        [sys.executable, str(cli_path), "--help"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "ILD-MDD" in proc.stdout


def test_cli_interactive_defaults_and_browser_open(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    cases_dir = tmp_path / "cases"
    images_dir = tmp_path / "images"
    cases_dir.mkdir()
    (cases_dir / "03.json").write_text(
        json.dumps(make_ild_record_json(record_id="03"), ensure_ascii=False),
        encoding="utf-8",
    )
    (images_dir / "03").mkdir(parents=True)

    run_dir = tmp_path / "out_run"
    run_dir.mkdir()
    (run_dir / f"{run_dir.name}.html").write_text("<html></html>", encoding="utf-8")

    monkeypatch.setattr(cli, "_DEFAULT_CASES_DIR", cases_dir)
    monkeypatch.setattr(cli, "_DEFAULT_IMAGES_DIR", images_dir)
    monkeypatch.setattr(cli, "load_dotenv", lambda *a, **kw: True)
    monkeypatch.setattr(cli.sys.stdin, "isatty", lambda: True)

    # 三次回车：选默认病例 03（自动匹配同名影像 03）、默认模式 A、打开报告
    inputs = iter(["", "", ""])
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(inputs))

    captured: dict[str, object] = {}

    def fake_run_mdd_workflow(**kwargs: object) -> tuple[MDDTrace, Path]:
        captured.update(kwargs)
        return _fake_trace("03"), run_dir

    opened_urls: list[str] = []
    monkeypatch.setattr(cli, "run_mdd_workflow", fake_run_mdd_workflow)
    monkeypatch.setattr(cli.webbrowser, "open", lambda url: opened_urls.append(url) or True)

    cli.main([])

    case_input = captured["case_input"]
    assert isinstance(case_input, CaseInput)
    assert case_input.case_id == "05440934"
    assert case_input.hrct_dicom_path == str(images_dir / "03")
    assert captured["ablation_mode"] == "A"
    assert captured["max_rounds"] == 2
    assert captured["max_ct_probes"] is None
    assert "use_ct_cache" not in captured
    assert opened_urls == [(run_dir / f"{run_dir.name}.html").resolve().as_uri()]


def test_cli_interactive_pick_by_case_name_and_auto_match(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    cases_dir = tmp_path / "cases"
    images_dir = tmp_path / "images"
    cases_dir.mkdir()
    (cases_dir / "A_first.json").write_text(
        json.dumps(make_ild_record_json(record_id="A_first"), ensure_ascii=False),
        encoding="utf-8",
    )
    (cases_dir / "测试病例 01234567.json").write_text(
        json.dumps(make_ild_record_json(record_id="ILD-4852"), ensure_ascii=False),
        encoding="utf-8",
    )
    (images_dir / "测试病例 01234567").mkdir(parents=True)

    run_dir = tmp_path / "out_run"
    run_dir.mkdir()
    (run_dir / f"{run_dir.name}.html").write_text("<html></html>", encoding="utf-8")

    monkeypatch.setattr(cli, "_DEFAULT_CASES_DIR", cases_dir)
    monkeypatch.setattr(cli, "_DEFAULT_IMAGES_DIR", images_dir)
    monkeypatch.setattr(cli, "load_dotenv", lambda *a, **kw: True)
    monkeypatch.setattr(cli.sys.stdin, "isatty", lambda: True)

    inputs = iter(["测试病例 01234567", "", "n"])
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(inputs))

    captured: dict[str, object] = {}

    def fake_run_mdd_workflow(**kwargs: object) -> tuple[MDDTrace, Path]:
        captured.update(kwargs)
        return _fake_trace("ILD-4852"), run_dir

    monkeypatch.setattr(cli, "run_mdd_workflow", fake_run_mdd_workflow)
    cli.main([])

    case_input = captured["case_input"]
    assert isinstance(case_input, CaseInput)
    assert case_input.case_id == "05440934"
    assert case_input.hrct_dicom_path == str(images_dir / "测试病例 01234567")


def test_cli_noninteractive_case_name_auto_matches_and_no_dicom_overrides(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    cases_dir = tmp_path / "cases"
    images_dir = tmp_path / "images"
    cases_dir.mkdir()
    (cases_dir / "测试病例 01234567.json").write_text(
        json.dumps(make_ild_record_json(record_id="ILD-4852"), ensure_ascii=False),
        encoding="utf-8",
    )
    (images_dir / "测试病例 01234567").mkdir(parents=True)

    monkeypatch.setattr(cli, "_DEFAULT_CASES_DIR", cases_dir)
    monkeypatch.setattr(cli, "_DEFAULT_IMAGES_DIR", images_dir)
    monkeypatch.setattr(cli, "load_dotenv", lambda *a, **kw: True)

    captured: list[CaseInput] = []

    def fake_run_mdd_workflow(**kwargs: object) -> tuple[MDDTrace, None]:
        captured.append(kwargs["case_input"])  # type: ignore[arg-type]
        return _fake_trace("ILD-4852"), None

    monkeypatch.setattr(cli, "run_mdd_workflow", fake_run_mdd_workflow)

    cli.main(["测试病例 01234567"])
    cli.main(["测试病例 01234567", "--no-dicom"])

    assert captured[0].hrct_dicom_path == str(images_dir / "测试病例 01234567")
    assert captured[1].hrct_dicom_path is None


def test_no_dicom_overrides_embedded_path_and_masks_manual_id(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    payload = build_case_views(make_case_input("demo")).model_dump()
    payload["radiology_view"]["hrct_dicom_path"] = "/private/sensitive"
    path = tmp_path / "demo.json"
    path.write_text(json.dumps(payload))
    captured = {}

    def fake(**kwargs: object) -> tuple[MDDTrace, None]:
        captured.update(kwargs)
        return _fake_trace("demo"), None

    monkeypatch.setattr(cli, "run_mdd_workflow", fake)
    cli.main([str(path), "--case-id", "private-name", "--no-dicom"])
    views = captured["case_views"]
    assert isinstance(views, CaseViews)
    assert views.case_id == "private-name"
    assert views.radiology_view.hrct_dicom_path is None


@pytest.mark.parametrize("mode", ["A", "A+B", "A+C", "A+B+C"])
def test_cli_accepts_all_four_ablation_modes(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    mode: str,
) -> None:
    case_path = tmp_path / "case.json"
    case_path.write_text(
        json.dumps(make_ild_record_json(record_id="03"), ensure_ascii=False),
        encoding="utf-8",
    )
    monkeypatch.setattr(cli, "load_dotenv", lambda *a, **kw: True)
    captured: dict[str, object] = {}

    def fake_run(**kwargs: object) -> tuple[MDDTrace, None]:
        captured.update(kwargs)
        return _fake_trace("03"), None

    monkeypatch.setattr(cli, "run_mdd_workflow", fake_run)
    cli.main([str(case_path), "--mode", mode, "--no-dicom"])
    assert captured["ablation_mode"] == mode


@pytest.mark.parametrize("bad_args", [["--mode", "INVALID"], ["--no-ct-cache"]])
def test_cli_rejects_unimplemented_mode_and_removed_cache_flag(bad_args: list[str]) -> None:
    with pytest.raises(SystemExit) as exc_info:
        cli.main(["dummy.json", *bad_args])
    assert exc_info.value.code == 2


def test_cli_appends_local_case_run_index_without_leaking_to_outputs(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    cases_dir = tmp_path / "cases"
    cases_dir.mkdir()
    raw_name = "测试患者 01234567.json"
    (cases_dir / raw_name).write_text(
        json.dumps(make_ild_record_json(record_id="ILD-SRC-01"), ensure_ascii=False),
        encoding="utf-8",
    )
    out_root = tmp_path / "outputs" / "mdd"

    monkeypatch.setattr(cli, "_DEFAULT_CASES_DIR", cases_dir)
    monkeypatch.setattr(cli, "_DEFAULT_IMAGES_DIR", tmp_path / "images")
    monkeypatch.setattr(cli, "load_dotenv", lambda *a, **kw: True)

    saved_dirs: list[Path] = []

    def fake_run_mdd_workflow(**kwargs: object) -> tuple[MDDTrace, Path]:
        mode = kwargs["ablation_mode"]
        case_input = kwargs["case_input"]
        assert isinstance(case_input, CaseInput)
        trace = _fake_trace(case_input.case_id).model_copy(
            update={
                "ablation_mode": mode,
                "run_id": f"run_{str(mode).replace('+', '_')}",
            }
        )
        run_dir = out_root / str(mode) / f"{trace.case_id}_{trace.timestamp}_{str(mode).replace('+', '_')}_{trace.run_id}"
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / f"{run_dir.name}.md").write_text(f"**病例编号**：{trace.case_id}\n", encoding="utf-8")
        (run_dir / f"{run_dir.name}.html").write_text("<html></html>", encoding="utf-8")
        saved_dirs.append(run_dir)
        return trace, run_dir

    monkeypatch.setattr(cli, "run_mdd_workflow", fake_run_mdd_workflow)

    cli.main(["测试患者 01234567", "--mode", "A", "--no-dicom"])
    cli.main(["测试患者 01234567", "--mode", "A+B+C", "--no-dicom"])

    index_path = tmp_path / "case_run_index.csv"
    assert index_path.is_file()
    raw_bytes = index_path.read_bytes()
    assert raw_bytes.startswith(b"\xef\xbb\xbf")
    assert raw_bytes.count(b"\xef\xbb\xbf") == 1

    with index_path.open("r", encoding="utf-8-sig", newline="") as fp:
        rows = list(csv.DictReader(fp))
    assert len(rows) == 2
    expected_fields = [
        "timestamp",
        "ablation_mode",
        "case_id",
        "source_file",
        "source_record_id",
        "final_stage",
        "run_id",
        "output_dir",
    ]
    assert list(rows[0].keys()) == expected_fields
    for row, mode, saved_dir in zip(rows, ("A", "A+B+C"), saved_dirs):
        assert row["ablation_mode"] == mode
        assert row["case_id"] == "05440934"
        assert row["source_file"] == raw_name
        assert row["source_record_id"] == "ILD-SRC-01"
        assert row["final_stage"] == "1"
        assert row["output_dir"] == str(saved_dir.resolve())
        for artifact in saved_dir.iterdir():
            text = artifact.read_text(encoding="utf-8")
            assert "测试患者" not in text
            assert "ILD-SRC-01" not in text
