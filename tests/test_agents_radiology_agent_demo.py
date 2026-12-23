"""影像科演示入口的独立缓存选择与表单展示。"""

from contextlib import contextmanager
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from agents.radiology_agent import RadiologyRunResult, demo
from agents.radiology_agent.reading_sheet import finalize_reading_record
from schemas.case_views import BaseAnchors, RadiologyView
from schemas.radiology_reading import HRCTReadingAssessment
from schemas.specialist_opinion import (
    DifferentialCandidate,
    GuidelineCitation,
    ObjectiveFinding,
    SpecialistOpinion,
)
from tools.ct_reader.cache import CTObservationRecord
from tools.ct_reader.dicom import CTSeriesInfo


def test_demo_always_uses_cache_closes_model_and_rejects_removed_flag(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("sys.argv", ["demo.py"])
    monkeypatch.setattr("builtins.input", Mock(side_effect=["", ""]))
    study = SimpleNamespace(patient_name="TEST", patient_key=("P01", ""), study_uid="1.2.3", series=[])
    monkeypatch.setattr(demo, "_select_study", lambda _: study)
    stack = SimpleNamespace(paths=[], info=None)
    monkeypatch.setattr(demo, "research_stack", lambda selected: selected)
    monkeypatch.setattr(demo, "select_visual_series", lambda _: stack)
    monkeypatch.setattr(demo, "select_quant_series", lambda _: stack)
    for loader in ("load_llm_config", "load_ct_reader_config", "load_ct_quant_config"):
        monkeypatch.setattr(demo, loader, Mock(return_value=None))

    lifecycle: list[str] = []

    @contextmanager
    def fake_managed_model(role: str, model: object, cfg: object):
        del role, model, cfg
        lifecycle.append("enter")
        try:
            yield None, demo.LLMParams(max_steps=4)
        finally:
            lifecycle.append("exit")

    monkeypatch.setattr(demo, "managed_specialist_model", fake_managed_model)
    measure = Mock(return_value=SimpleNamespace(cached=False))
    session = Mock(side_effect=RuntimeError("stop before inference"))
    monkeypatch.setattr(demo, "run_ct_quant", measure)
    monkeypatch.setattr(demo, "CTReadSession", session)
    with pytest.raises(RuntimeError, match="stop before inference"):
        demo.main()
    assert measure.call_args.kwargs["use_cache"] is True
    assert session.call_args.kwargs["use_cache"] is True
    assert lifecycle == ["enter", "exit"]

    monkeypatch.setattr("sys.argv", ["demo.py", "--no-ct-cache"])
    with pytest.raises(SystemExit) as exc_info:
        demo.main()
    assert exc_info.value.code == 2


def test_demo_renders_pattern_first_and_collapsible_reading_sheet(tmp_path: Path) -> None:
    assessment = HRCTReadingAssessment.model_validate(
        {
            "inspiratory_quality": "good",
            "inspiratory_quality_note": "",
            "distribution": {
                "craniocaudal": "lower_predominant",
                "craniocaudal_other": None,
                "symmetry": "symmetric",
                "axial": "subpleural_predominant",
                "axial_other": None,
                "subpleural_sparing": "no",
                "supporting_fact_ids": ["CT1"],
            },
            "fibrosis": {
                "reticulation": {
                    "status": "present",
                    "reticulation_type": "coarse",
                    "distribution": ["subpleural"],
                    "supporting_fact_ids": ["CT1"],
                },
                "traction_bronchiectasis": {
                    "status": "present",
                    "severity": "moderate",
                    "distribution": ["peripheral"],
                    "supporting_fact_ids": ["CT1"],
                },
                "honeycombing": {"status": "absent", "supporting_fact_ids": ["CT1"]},
                "architectural_distortion": {"status": "not_reported"},
                "lobar_volume_loss": {"status": "absent", "supporting_fact_ids": ["CT1"]},
            },
            "infiltrative_active": {
                "ggo": {"status": "absent", "supporting_fact_ids": ["CT1"]},
                "consolidation": {"status": "absent", "supporting_fact_ids": ["CT1"]},
                "nodules": {"status": "absent", "supporting_fact_ids": ["CT1"]},
            },
            "small_airway": {
                "mosaic_attenuation": {"status": "not_reported"},
                "air_trapping": {
                    "status": "unassessable",
                    "unassessable_reason": "未提供呼气相序列，无法直接确认空气潴留。",
                },
                "three_density_sign": {"status": "not_reported"},
            },
            "cystic_emphysema": {
                "cysts": {"status": "absent", "supporting_fact_ids": ["CT1"]},
                "emphysema_bullae": {"status": "absent", "supporting_fact_ids": ["CT1"]},
            },
            "other_findings": {
                "lymphadenopathy": {"status": "not_reported"},
                "pleural_effusion": {"status": "absent", "supporting_fact_ids": ["CT1"]},
                "pleural_thickening": {"status": "absent", "supporting_fact_ids": ["CT1"]},
                "pleural_calcification": {"status": "absent", "supporting_fact_ids": ["CT1"]},
                "pulmonary_artery": {
                    "mpa_enlarged": "unassessable",
                    "pa_ao_ratio_enlarged": "unassessable",
                    "unassessable_reason": "未提供纵隔窗大血管径线测量。",
                },
                "esophagus": {"status": "not_reported"},
            },
            "pattern_synthesis": {
                "primary_pattern": "可能UIP型",
                "primary_differentials": ["特发性肺纤维化"],
                "summary_rationale": "双下肺胸膜下网格伴牵拉支扩。",
                "supporting_fact_ids": ["CT1"],
            },
        }
    )
    series = CTSeriesInfo(
        label="轴位 · 肺窗",
        thickness="1.0",
        patient_key=("P01", ""),
        patient_name="TEST",
        study_uid="1.2.3",
        study_date="20250929",
        kernel="LUNG",
        frames=300,
        source_path="/anon",
    )
    reading = finalize_reading_record(
        assessment,
        case_id="case_demo",
        view=RadiologyView(base_anchors=BaseAnchors(age="65岁", sex="男")),
        series=series,
        quant_record=None,
    )
    run_result = RadiologyRunResult(
        opinion=SpecialistOpinion(
            case_id="case_demo",
            specialty="radiology",
            clinical_summary="影像呈现可能 UIP 模式。",
            objective_findings=[
                ObjectiveFinding(
                    dimension="纤维化征象",
                    finding="双下肺可见胸膜下网格与牵拉支扩。",
                    supporting_fact_ids=["CT1"],
                    cited_chunk_ids=["chk-demo-123"],
                )
            ],
            differential_diagnoses=[
                DifferentialCandidate(
                    diagnosis="可能 UIP 型",
                    support_strength="strong",
                    supporting_fact_ids=["CT1"],
                    rationale="胸膜下网格伴牵拉支扩。",
                )
            ],
            cited_guidelines=[
                GuidelineCitation(
                    chunk_id="chk-demo-123",
                    document_name="009_Fibrotic_ILD.pdf",
                    key_point="外周基底部网格伴牵拉支扩支持可能 UIP。",
                )
            ],
        ),
        reading_record=reading,
        series=series,
        ct_trace=[CTObservationRecord(obs_id="CT1", kind="overview", prompt="p", text="obs")],
    )

    md = demo.format_demo_markdown(
        run_result,
        qa_turns=[("有蜂窝吗？", "CT1 未见典型蜂窝。")],
    )
    assert md.index("影像形态学模式及鉴别方向") < md.index("附录：影像科完整 HRCT 结构化阅片表单")
    assert "<details>" in md
    assert "胸膜下、基底段为主的蜂窝+网状影+牵拉性支扩" in md
    assert "《009_Fibrotic_ILD.pdf》" in md
    assert "观察依据:" not in md
    assert "（Q1）" not in md
    assert "[依据:" not in md
    assert "chk-demo-123" not in md

    out_dir = tmp_path / "demo_artifacts"
    demo._save_demo_artifacts(
        out_dir,
        run_result,
        qa_turns=[("有蜂窝吗？", "CT1 未见典型蜂窝。")],
        retrieval_trace=[],
    )
    saved = json.loads((out_dir / "result.json").read_text(encoding="utf-8"))
    assert saved["reading_record"]["pattern_synthesis"]["primary_pattern"] == "可能UIP型"
    assert saved["initial_review"]["cited_guidelines"][0]["chunk_id"] == "chk-demo-123"
    assert saved["followup_qa"][0]["question"] == "有蜂窝吗？"

    for artifact in ("result.json", "report.md"):
        body = (out_dir / artifact).read_text()
        for identifier in ("TEST", "P01", "/anon", "1.2.3"):
            assert identifier not in body
        assert "case_demo" in body
