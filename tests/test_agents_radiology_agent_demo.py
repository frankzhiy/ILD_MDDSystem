"""影像科演示入口的独立缓存选择。"""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from agents.radiology_agent import demo


@pytest.mark.parametrize(
    ("args", "answers", "visual", "quant"),
    [
        ([], ["", ""], True, True),
        ([], ["n", "Y"], False, True),
        ([], ["是", "否"], True, False),
        ([], ["?", "no", "n"], False, False),
        (["--no-ct-cache"], [], False, False),
    ],
)
def test_demo_cache_choices(
    monkeypatch: pytest.MonkeyPatch,
    args: list[str],
    answers: list[str],
    visual: bool,
    quant: bool,
) -> None:
    monkeypatch.setattr("sys.argv", ["demo.py", *args])
    monkeypatch.setattr("builtins.input", Mock(side_effect=[*answers, "", "", ""]))
    study = SimpleNamespace(patient_name="TEST", series=[])
    monkeypatch.setattr(demo, "_select_study", lambda _: study)
    stack = SimpleNamespace(paths=[], info=None)
    monkeypatch.setattr(demo, "select_visual_series", lambda _: stack)
    monkeypatch.setattr(demo, "select_quant_series", lambda _: stack)
    for loader in ("load_llm_config", "load_ct_reader_config", "load_ct_quant_config"):
        monkeypatch.setattr(demo, loader, Mock(return_value=None))
    monkeypatch.setattr(demo, "resolve_specialist_model", Mock(return_value=(None, demo.LLMParams(max_steps=4))))
    measure = Mock(return_value=SimpleNamespace(cached=False))
    session = Mock(side_effect=RuntimeError("stop before inference"))
    monkeypatch.setattr(demo, "run_ct_quant", measure)
    monkeypatch.setattr(demo, "CTReadSession", session)
    with pytest.raises(RuntimeError, match="stop before inference"):
        demo.main()
    assert measure.call_args.kwargs["use_cache"] is quant
    assert session.call_args.kwargs["use_cache"] is visual
