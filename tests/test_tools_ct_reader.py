"""tools/ct_reader：序列优选、影像指纹、缓存契约与 CTReadSession 懒加载/追问行为。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from configs.ct_reader_config import load_ct_reader_config
from tools.ct_reader.cache import (
    build_cache_key,
    read_cached_observation,
    write_cached_observation,
)
from tools.ct_reader.dicom import (
    CTSeriesInfo,
    CTSeriesStack,
    compute_image_fingerprint,
    group_studies,
    select_best_series,
)
from tools.ct_reader.session import CTReadSession, load_overview_prompt


def _make_stack(
    *,
    label: str = "轴位 · 肺窗",
    thickness: str = "1",
    kernel: str = "LUNG",
    frames: int = 300,
    patient_name: str = "TEST PATIENT",
    study_uid: str = "1.2.3",
    paths: list[Path] | None = None,
) -> CTSeriesStack:
    return CTSeriesStack(
        info=CTSeriesInfo(
            label=label,
            thickness=thickness,
            patient_key=("P001", ""),
            patient_name=patient_name,
            study_uid=study_uid,
            study_date="2026-10-01",
            kernel=kernel,
            frames=frames,
            source_path="/tmp/test",
        ),
        paths=paths or [],
    )


def test_select_best_series_prefers_native_axial_thin_lung_kernel() -> None:
    coronal = _make_stack(label="冠状位重建 · 肺窗", thickness="1", kernel="LUNG", frames=400)
    thick_mediastinal = _make_stack(label="轴位 · 软组织窗", thickness="5", kernel="STANDARD", frames=80)
    thin_lung = _make_stack(label="轴位 · 肺窗", thickness="1.25", kernel="B70f_LUNG", frames=280)

    chosen = select_best_series([coronal, thick_mediastinal, thin_lung])
    assert chosen is thin_lung

    with pytest.raises(ValueError):
        select_best_series([])


def test_group_studies_sorts_deterministically() -> None:
    s1 = _make_stack(patient_name="ZHANG", study_uid="2")
    s2 = _make_stack(patient_name="CHEN", study_uid="1")
    studies = group_studies([s1, s2])
    assert [entry.patient_name for entry in studies] == ["CHEN", "ZHANG"]


def test_fingerprint_and_cache_roundtrip(tmp_path: Path) -> None:
    nifti_file = tmp_path / "scan.nii.gz"
    nifti_file.write_bytes(b"fake-nifti-data")

    fp1 = compute_image_fingerprint(nifti_file)
    fp2 = compute_image_fingerprint(nifti_file)
    assert fp1 == fp2

    nifti_file.write_bytes(b"modified-nifti-data-length")
    fp3 = compute_image_fingerprint(nifti_file)
    assert fp3 != fp1

    cfg = load_ct_reader_config(cache_dir=tmp_path / "cache")
    key1 = build_cache_key(fp1, "overview", "prompt-a", cfg, max_new_tokens=1536)
    key2 = build_cache_key(fp1, "overview", "prompt-b", cfg, max_new_tokens=1536)
    assert key1 != key2

    assert read_cached_observation(tmp_path / "cache", key1) is None
    write_cached_observation(tmp_path / "cache", key1, {"text": "Subpleural reticulation."})
    loaded = read_cached_observation(tmp_path / "cache", key1)
    assert loaded is not None and loaded["text"] == "Subpleural reticulation."


def test_overview_prompt_is_operational_and_grounded() -> None:
    prompt = load_overview_prompt()
    assert "in English" not in prompt
    for section in (
        "TECHNIQUE",
        "DISTRIBUTION",
        "FIBROSIS & PARENCHYMA",
        "SMALL AIRWAYS & ANCILLARY LUNG SIGNS",
        "PLEURA, MEDIASTINUM & EXTRAPULMONARY",
    ):
        assert section in prompt
    for term in (
        "subpleural sparing",
        "honeycombing",
        "traction bronchiectasis",
        "pure GGO",
        "mosaic attenuation",
    ):
        assert term in prompt


def test_ct_read_session_lazy_backend_and_cache_hit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    nifti_file = tmp_path / "chest.nii.gz"
    nifti_file.write_bytes(b"dummy-ct-volume")
    cfg = load_ct_reader_config(cache_dir=tmp_path / "ct_cache")

    load_calls: list[dict[str, Any]] = []
    run_calls: list[dict[str, Any]] = []
    closed_count = 0

    class _FakeBackendSession:
        def run(self, **kwargs: Any) -> dict[str, Any]:
            run_calls.append(kwargs)
            idx = len(run_calls)
            return {
                "details": {
                    "report": f"Observation text {idx}.\n<answer> Lymphadenopathy </answer>",
                    "generation": {"elapsed_s": 1.25},
                    "ct_geometry": {"shape": [192, 192, 192]},
                }
            }

        def close(self) -> None:
            nonlocal closed_count
            closed_count += 1

    import mlx_reason_ct

    def fake_load_model(**kwargs: Any) -> _FakeBackendSession:
        load_calls.append(kwargs)
        return _FakeBackendSession()

    monkeypatch.setattr(mlx_reason_ct, "load_model", fake_load_model)

    with CTReadSession(nifti_file, config=cfg, use_cache=True) as session:
        obs1 = session.read_overview()
        obs2 = session.ask("Is subpleural honeycombing present?")
        assert obs1.obs_id == "CT1"
        assert obs1.cached is False
        assert obs1.text == "Observation text 1."
        assert "<answer>" not in obs1.text
        assert obs2.obs_id == "CT2"
        assert obs2.cached is False
        assert run_calls[1]["history"] is None
        with pytest.raises(ValueError):
            session.ask("   ")

    assert len(load_calls) == 1
    assert closed_count == 1

    # Second session with identical inputs must hit cache without loading MLX weights
    load_calls.clear()
    run_calls.clear()
    with CTReadSession(nifti_file, config=cfg, use_cache=True) as cached_session:
        c1 = cached_session.read_overview()
        c2 = cached_session.ask("Is subpleural honeycombing present?")
        assert c1.obs_id == "CT1"
        assert c1.cached is True
        assert c1.text == "Observation text 1."
        assert c2.obs_id == "CT2"
        assert c2.cached is True
        assert c2.text == "Observation text 2."
    assert load_calls == []
    assert run_calls == []
