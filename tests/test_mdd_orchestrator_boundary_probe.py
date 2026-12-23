"""mdd_orchestrator/boundary_probe.py：通用规范化、语义等价翻转比对、去锚定快照与并发探针留痕测试。"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
import json
from threading import Lock, get_ident
from typing import Any

from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
import pytest

from configs.llm_config import LLMParams
from llm.client import capture_llm_usage
from mdd_orchestrator import boundary_probe
from mdd_orchestrator.boundary_probe import (
    build_anchor_free_evidence_snapshot,
    normalize_etiology_label,
    normalize_pattern_label,
    run_boundary_probes_batch,
    states_differ,
)
from schemas.mdd_state import DiagnosticAxisState, SharedMDDState
from schemas.specialist_opinion import DifferentialCandidate, ObjectiveFinding, SpecialistOpinion


def test_label_normalization_and_states_differ() -> None:
    # 权威 HRCTPattern 闭集仅做空白标点折叠与大小写归一化
    assert normalize_pattern_label("UIP型") == "uip型"
    assert normalize_pattern_label("uip 型") == "uip型"
    assert normalize_pattern_label("结节病模式") == "结节病模式"

    # 病因仅做通用清洗与通用 ILD 后缀剥离（零病种词典）
    assert normalize_etiology_label("甲类疾病相关 ILD") == "甲类疾病"
    assert normalize_etiology_label("甲类疾病合并间质性肺疾病") == "甲类疾病"

    base = DiagnosticAxisState(imaging_pattern="UIP型", primary_etiology="甲类疾病相关ILD")
    same = DiagnosticAxisState(imaging_pattern="UIP型", primary_etiology="甲类疾病")
    assert states_differ(base, same) == []

    flipped_pat = DiagnosticAxisState(imaging_pattern="NSIP型", primary_etiology="甲类疾病")
    assert states_differ(base, flipped_pat) == ["imaging_pattern"]
    assert states_differ(base, flipped_pat, check_pattern=False, check_etiology=True) == []

    flipped_both = DiagnosticAxisState(imaging_pattern="OP型", primary_etiology="乙类疾病")
    assert states_differ(base, flipped_both) == ["imaging_pattern", "primary_etiology"]


def test_states_differ_semantic_equivalence_check() -> None:
    base = DiagnosticAxisState(imaging_pattern="UIP型", primary_etiology="IPF")
    same_norm = DiagnosticAxisState(imaging_pattern="UIP型", primary_etiology="IPF")
    # 字面一致不触发 LLM 调用
    with capture_llm_usage() as calls_zero:
        assert states_differ(
            base,
            same_norm,
            semantic_check=True,
            model=FunctionModel(lambda m, i: (_ for _ in ()).throw(AssertionError("should not call LLM"))),
            config=LLMParams(model="test-model", max_steps=2),
        ) == []
    assert len(calls_zero) == 0

    def _equiv_model(is_equiv: bool) -> FunctionModel:
        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            del messages, info
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="final_result",
                        args={"candidate_1": is_equiv},
                    )
                ]
            )

        return FunctionModel(respond)

    # 字面不同但语义等价 -> 不判翻转
    syn = DiagnosticAxisState(imaging_pattern="UIP型", primary_etiology="特发性肺纤维化")
    with capture_llm_usage() as calls_equiv:
        assert states_differ(
            base,
            syn,
            semantic_check=True,
            model=_equiv_model(True),
            config=LLMParams(model="test-model", max_steps=2),
        ) == []
    assert len(calls_equiv) == 1
    assert calls_equiv[0].label == "independent:equivalence"

    # 字面不同且语义不等价 -> 正确判翻转
    diff = DiagnosticAxisState(imaging_pattern="UIP型", primary_etiology="过敏性肺炎")
    with capture_llm_usage() as calls_diff:
        assert states_differ(
            base,
            diff,
            semantic_check=True,
            model=_equiv_model(False),
            config=LLMParams(model="test-model", max_steps=2),
        ) == ["primary_etiology"]
    assert len(calls_diff) == 1


def test_anchor_free_snapshot_excludes_primary_diagnosis_labels() -> None:
    state = SharedMDDState(
        case_id="03",
        active_specialties=["radiology", "pulmonology"],
        has_hrct=True,
        latest_opinions={
            "radiology": SpecialistOpinion(
                case_id="03",
                specialty="radiology",
                clinical_summary="锚定摘要：UIP型",
                objective_findings=[
                    ObjectiveFinding(dimension="实质", finding="双下肺网状影", supporting_fact_ids=["CT1"])
                ],
                differential_diagnoses=[
                    DifferentialCandidate(
                        diagnosis="SECRET_ANCHOR_LABEL",
                        support_strength="strong",
                        supporting_fact_ids=["CT1"],
                        rationale="锚定理由",
                    )
                ],
            )
        },
    )
    snapshot = build_anchor_free_evidence_snapshot(state, boundary_probe.observation_index(state))
    dumped = json.dumps(snapshot, ensure_ascii=False)
    assert "SECRET_ANCHOR_LABEL" not in dumped
    assert "双下肺网状影" in dumped
    assert "differential_diagnoses" not in dumped

    from types import SimpleNamespace
    from schemas.radiology_reading import ObservationClarification

    state.ablation_mode = "A+C"
    finding = state.latest_opinions["radiology"].objective_findings[0]
    finding.finding += "，推断为未经验证的病因"
    reading = SimpleNamespace(clarifications=[
        ObservationClarification(finding_number="1", observed="双下肺网状影", unspecified="病因")
    ])
    state.verified_imaging = boundary_probe.verified_imaging(state, reading)
    before = build_anchor_free_evidence_snapshot(state, boundary_probe.observation_index(state))
    assert list(before["observations"].values()) == ["双下肺网状影"]
    assert state.falsification_result is None
    finding.finding = "重新阅片的独立所见"
    assert "重新阅片的独立所见" in str(boundary_probe.observation_index(state))


def test_run_boundary_probes_batch_captures_llm_usage() -> None:
    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del messages, info
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="final_result",
                    args={
                        "imaging_pattern": "NSIP型",
                        "primary_etiology": "未知病因",
                        "anchor_stable": True,
                        "rationale": "移除关键征象后结论偏移。",
                    },
                )
            ]
        )

    with capture_llm_usage() as calls:
        results = run_boundary_probes_batch(
            [
                ({"observations": {}}, "chair:probe_1"),
                ({"observations": {}}, "chair:probe_2"),
            ],
            model=FunctionModel(respond),
            config=LLMParams(model="test-model", max_steps=3),
            max_workers=2,
        )

    assert len(results) == 2
    assert all(r.imaging_pattern == "NSIP型" for r in results)
    assert len(calls) == 2
    assert {c.label for c in calls} == {"chair:probe_1", "chair:probe_2"}


def test_run_boundary_probes_batch_isolates_model_per_worker_when_model_is_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del messages, info
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="final_result",
                    args={
                        "imaging_pattern": "OP型",
                        "primary_etiology": "机化性肺炎",
                        "anchor_stable": True,
                        "rationale": "单线程独立客户端执行成功。",
                    },
                )
            ]
        )

    events: list[tuple[Any, int, int, int]] = []
    lock = Lock()

    @contextmanager
    def fake_managed_model(
        role: str,
        model: Any,
        config: Any,
    ) -> Iterator[tuple[FunctionModel, LLMParams]]:
        assert role == "independent"
        created = FunctionModel(respond)
        enter_tid = get_ident()
        try:
            yield created, config
        finally:
            exit_tid = get_ident()
            with lock:
                events.append((model, id(created), enter_tid, exit_tid))

    monkeypatch.setattr(boundary_probe, "managed_specialist_model", fake_managed_model)

    results = run_boundary_probes_batch(
        [
            ({"observations": {}}, "chair:probe_1"),
            ({"observations": {}}, "chair:probe_2"),
            ({"observations": {}}, "chair:probe_3"),
        ],
        model=None,
        config=LLMParams(model="test-model", max_steps=3),
        max_workers=3,
    )

    assert len(results) == 3
    assert all(r.imaging_pattern == "OP型" for r in results)
    assert len(events) == 3
    assert all(model_arg is None for model_arg, _, _, _ in events)
    assert len({created_id for _, created_id, _, _ in events}) == 3
    assert all(enter_tid == exit_tid for _, _, enter_tid, exit_tid in events)


def test_equivalent_names_compared_once_per_batch():
    def respond(messages, info):
        props = info.output_tools[0].parameters_json_schema["properties"]
        assert set(props) == {"candidate_1", "candidate_2"}
        assert all(field["type"] == "boolean" for field in props.values())
        return ModelResponse(parts=[ToolCallPart("final_result", {"candidate_1": True, "candidate_2": False})])

    with capture_llm_usage() as calls:
        changes = boundary_probe.compare_states(
            DiagnosticAxisState(primary_etiology="甲"),
            [DiagnosticAxisState(primary_etiology=x) for x in ("乙", "丙", "乙", "", "甲")],
            model=FunctionModel(respond),
            config=LLMParams(model="test-model", max_steps=2),
        )
    assert changes == [[], ["primary_etiology"], [], ["primary_etiology"], []]
    assert len(calls) == 1


def test_full_probe_accepts_omitted_demographics_and_checks_known_sex():
    attempts = []

    def respond(messages, info):
        attempts.append(1)
        text = "患者为女性，资料不完整。" if len(attempts) < 3 else "资料不完整。"
        return ModelResponse(parts=[ToolCallPart("final_result", {"rationale": text})])

    kwargs = dict(model=FunctionModel(respond), config=LLMParams(max_steps=4))
    snapshot = {"observations": {"X1": "影像记录"}, "has_hrct": True}
    boundary_probe.run_boundary_probe(snapshot, **kwargs)
    assert len(attempts) == 1
    result = boundary_probe.run_boundary_probe({**snapshot, "base_anchors": {"sex": "男"}}, **kwargs)
    assert len(attempts) == 3
    assert result.rationale == "资料不完整。"
