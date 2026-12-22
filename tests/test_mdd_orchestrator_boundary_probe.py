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
    does_diagnosis_match_imaging_pattern,
    normalize_etiology_label,
    normalize_pattern_label,
    run_boundary_probes_batch,
    states_differ,
)
from schemas.mdd_state import DiagnosticAxisState, SharedMDDState
from schemas.specialist_opinion import DifferentialCandidate, ReasoningItem, SpecialistOpinion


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
                        args={"equivalent": is_equiv, "reason": "判定"},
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
    assert calls_equiv[0].label == "chair:boundary_probe:equivalence"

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
                reasoning_chain=[
                    ReasoningItem(dimension="实质", finding="双下肺网状影", supporting_fact_ids=["CT1"])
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
    snapshot = build_anchor_free_evidence_snapshot(state)
    dumped = json.dumps(snapshot, ensure_ascii=False)
    assert "SECRET_ANCHOR_LABEL" not in dumped
    assert "双下肺网状影" in dumped
    assert "differential_diagnoses" not in dumped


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
            {"case_id": "03", "has_hrct": True},
            [
                ("remove_observed", "移除征象 A", "chair:probe_1"),
                ("remove_observed", "移除征象 B", "chair:probe_2"),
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
        assert role == "chair"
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
        {"case_id": "03", "has_hrct": True},
        [
            ("remove_observed", "移除证据 1", "chair:probe_1"),
            ("remove_observed", "移除证据 2", "chair:probe_2"),
            ("remove_observed", "移除证据 3", "chair:probe_3"),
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


def test_equivalence_prompt_and_imaging_pattern_match() -> None:
    captured_system_prompts: list[str] = []

    def respond_equiv(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del info
        for msg in messages:
            for part in msg.parts:
                if getattr(part, "part_kind", "") == "system-prompt":
                    captured_system_prompts.append(str(part.content))
        return ModelResponse(
            parts=[ToolCallPart(tool_name="final_result", args={"equivalent": True, "reason": "同一疾病细分标注"})]
        )

    base = DiagnosticAxisState(imaging_pattern="NSIP型", primary_etiology="抗合成酶综合征相关间质性肺疾病")
    refined = DiagnosticAxisState(
        imaging_pattern="NSIP型",
        primary_etiology="抗合成酶综合征相关间质性肺疾病（抗PL-7型）",
    )
    assert states_differ(
        base,
        refined,
        semantic_check=True,
        model=FunctionModel(respond_equiv),
        config=LLMParams(model="test-model", max_steps=2),
    ) == []
    assert any("抗PL-7型" in sp and "视为等价" in sp for sp in captured_system_prompts)

    # 显式影像模式匹配：字面相等零调用；纯临床病名通过 LLM 判定不误匹配
    assert does_diagnosis_match_imaging_pattern(
        "UIP型",
        "UIP 型",
        model=FunctionModel(lambda m, i: (_ for _ in ()).throw(AssertionError("should not call LLM"))),
        config=LLMParams(model="test-model", max_steps=2),
    ) is True

    def _match_model(matched: bool) -> FunctionModel:
        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            del messages, info
            return ModelResponse(
                parts=[ToolCallPart(tool_name="final_result", args={"matched": matched, "reason": "判定"})]
            )

        return FunctionModel(respond)

    with capture_llm_usage() as calls_hit:
        assert does_diagnosis_match_imaging_pattern(
            "抗合成酶综合征相关ILD（纤维化性NSIP伴OP重叠模式）",
            "NSIP型",
            model=_match_model(True),
            config=LLMParams(model="test-model", max_steps=2),
        ) is True
    assert len(calls_hit) == 1
    assert calls_hit[0].label == "chair:boundary_probe:pattern_match"

    assert does_diagnosis_match_imaging_pattern(
        "抗合成酶综合征相关ILD",
        "NSIP型",
        model=_match_model(False),
        config=LLMParams(model="test-model", max_steps=2),
    ) is False


def test_anchor_free_snapshot_filters_conclusion_dimensions_and_batch_dedups() -> None:
    from mdd_orchestrator.boundary_probe import (
        are_etiologies_equivalent_batch,
        build_anchor_free_evidence_snapshot,
    )
    from schemas.mdd_state import SharedMDDState
    from schemas.specialist_opinion import ReasoningItem, SpecialistOpinion

    state = SharedMDDState(
        case_id="03",
        active_specialties=["radiology"],
        has_hrct=True,
        latest_opinions={
            "radiology": SpecialistOpinion(
                case_id="03",
                specialty="radiology",
                clinical_summary="主诊断纤维化性NSIP",
                reasoning_chain=[
                    ReasoningItem(dimension="空间分布", finding="双下叶胸膜下受累", supporting_fact_ids=["CT1"]),
                    ReasoningItem(dimension="模式识别与鉴别结论", finding="纤维化性NSIP", supporting_fact_ids=["CT1"]),
                ],
            )
        },
    )
    snap = build_anchor_free_evidence_snapshot(state)
    dims = [r["dimension"] for r in snap["observations_by_specialty"]["radiology"]["reasoning_findings"]]
    assert dims == ["空间分布"]
    assert "confirmed_key_findings" not in snap

    calls = 0

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal calls
        del messages, info
        calls += 1
        return ModelResponse(
            parts=[ToolCallPart(tool_name="final_result", args={"equivalent": True, "reason": "同病"})]
        )

    pairs = [
        ("特发性肺纤维化", "IPF"),
        ("IPF", "特发性肺纤维化"),
        ("特发性肺纤维化", "特发性肺纤维化"),
    ]
    verdicts = are_etiologies_equivalent_batch(
        pairs,
        model=FunctionModel(respond),
        config=LLMParams(model="test-model", max_steps=2),
    )
    assert calls == 1
    assert all(verdicts.values())
