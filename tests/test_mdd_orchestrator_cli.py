"""mdd_orchestrator/cli.py：VS Code 直接点击运行、无参数交互选参、.env 载入与报告打开测试。"""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import pytest

from intake.project import build_case_views
from mdd_orchestrator import cli
from schemas.case_views import CaseInput
from schemas.mdd_decision import MDDDecision, MDDRunMetrics, MDDTrace
from schemas.mdd_state import MergedEvidenceSummary
from schemas.specialist_opinion import SpecialistOpinion
from tests.factories import make_intake


def _fake_trace(case_id: str) -> MDDTrace:
    intake = make_intake(case_id)
    views = build_case_views(CaseInput(case_id=case_id, raw_text="text"), intake)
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
            final_stage=2,
            stage_rationale="待补查",
            narrative_report_md="# Stage 2",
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
    (cases_dir / "03.txt").write_text("病例 03 文本", encoding="utf-8")
    (images_dir / "03").mkdir(parents=True)

    run_dir = tmp_path / "out_run"
    run_dir.mkdir()
    (run_dir / "report.html").write_text("<html></html>", encoding="utf-8")

    monkeypatch.setattr(cli, "_DEFAULT_CASES_DIR", cases_dir)
    monkeypatch.setattr(cli, "_DEFAULT_IMAGES_DIR", images_dir)
    monkeypatch.setattr(cli, "load_dotenv", lambda *a, **kw: True)
    monkeypatch.setattr(cli.sys.stdin, "isatty", lambda: True)

    # 连续回车：默认病例 03.txt、默认匹配影像 03、默认模式 A、默认轮次 2、默认追问 3、默认复用缓存、默认打开浏览器
    inputs = iter(["", "", "", "", "", "", ""])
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
    assert case_input.case_id == "03"
    assert case_input.hrct_dicom_path == str(images_dir / "03")
    assert captured["ablation_mode"] == "A"
    assert captured["max_rounds"] == 2
    assert captured["max_ct_probes"] == 3
    assert captured["use_ct_cache"] is True
    assert captured["force_refresh_intake"] is False
    assert opened_urls == [(run_dir / "report.html").resolve().as_uri()]
