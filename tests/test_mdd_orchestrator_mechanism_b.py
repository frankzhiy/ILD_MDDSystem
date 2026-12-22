"""mdd_orchestrator/mechanism_b.py：通用全征象可靠度评分、双轴对称 Shafer 折扣融合与对比证伪闭环测试。"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any, get_args

from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
import pytest

from configs.llm_config import LLMParams
from mdd_orchestrator import mechanism_b
from mdd_orchestrator.mechanism_b import (
    _SIGN_POLARITY_PATTERNS,
    MechanismBPlan,
    DisputedAxisDraft,
    compute_evidence_reliability,
    dempster_combine,
    evaluate_discounted_fusion,
    finalize_mechanism_b_falsification,
    plan_mechanism_b_falsification,
    shafer_discount,
)
from schemas.mdd_state import DiagnosticAxisState, ObservedEvidenceItem, QueryResponse, SharedMDDState
from schemas.radiology_reading import HRCTReadingRecord, HRCTSignKey
from schemas.specialist_opinion import DifferentialCandidate, ReasoningItem, SpecialistOpinion
from tools.ct_reader.cache import CTObservationRecord


def _make_reading(
    *,
    primary_pattern: str = "UIP型",
    hc_morph: str = "not_specified",
    hc_wall: str = "not_specified",
    hc_size: str = "not_specified",
    hc_dist: list[str] | None = None,
    cyst_status: str = "absent",
    cyst_shape: str | None = None,
    cyst_wall: str | None = None,
    cyst_size: str | None = None,
    cyst_dist: list[str] | None = None,
    axial: str = "diffuse_random",
    subpleural_sparing: str = "no",
) -> HRCTReadingRecord:
    cyst_node: dict[str, object] = {"status": cyst_status}
    if cyst_status == "present":
        cyst_node.update({
            "shape": cyst_shape or "not_specified",
            "wall": cyst_wall or "not_specified",
            "size": cyst_size or "not_specified",
            "distribution": cyst_dist or [],
        })
    return HRCTReadingRecord.model_validate(
        {
            "scan_info": {"case_id": "03"},
            "inspiratory_quality": "good",
            "distribution": {
                "craniocaudal": "lower_predominant",
                "symmetry": "symmetric",
                "axial": axial,
                "subpleural_sparing": subpleural_sparing,
            },
            "fibrosis": {
                "reticulation": {"status": "present", "reticulation_type": "fine"},
                "traction_bronchiectasis": {"status": "present", "severity": "moderate"},
                "honeycombing": {
                    "status": "present",
                    "morphology": hc_morph,
                    "wall": hc_wall,
                    "size": hc_size,
                    "distribution": hc_dist or [],
                },
                "architectural_distortion": {"status": "not_reported"},
                "lobar_volume_loss": {"status": "present", "laterality": "bilateral"},
            },
            "infiltrative_active": {
                "ggo": {"status": "present", "density": "faint"},
                "consolidation": {"status": "absent"},
                "nodules": {"status": "not_reported"},
            },
            "small_airway": {
                "mosaic_attenuation": {"status": "absent"},
                "air_trapping": {"status": "absent"},
                "three_density_sign": {"status": "absent"},
            },
            "cystic_emphysema": {
                "cysts": cyst_node,
                "emphysema_bullae": {"status": "absent"},
            },
            "other_findings": {
                "lymphadenopathy": {"status": "present"},
                "pleural_effusion": {"status": "absent"},
                "pleural_thickening": {"status": "absent"},
                "pleural_calcification": {"status": "absent"},
                "pulmonary_artery": {"mpa_enlarged": "absent", "pa_ao_ratio_enlarged": "absent"},
                "esophagus": {"status": "dilated"},
            },
            "pattern_synthesis": {"primary_pattern": primary_pattern},
        }
    )


def test_compute_evidence_reliability_uniform_across_all_sign_keys() -> None:
    # 全部 23 项 HRCTSignKey 均可统一评分，无未识别回退
    reading = _make_reading(
        cyst_status="present",
        cyst_shape="round",
        cyst_wall="thin_le_2mm",
        cyst_size="uniform_2_10mm",
        cyst_dist=["diffuse"],
    )
    for sign_key in get_args(HRCTSignKey):
        item = ObservedEvidenceItem(
            evidence_id="E1",
            source_specialty="radiology",
            modality="radiology_sign",
            sign_key=sign_key,
            statement=f"征象 {sign_key}",
            supporting_fact_ids=["CT1"],
        )
        score, reasons = compute_evidence_reliability(
            item,
            reading=reading,
            raw_ct_observations=[],
            pending_fact_ids=[],
        )
        assert 0.25 <= score <= 1.0
        assert not any("未识别" in r for r in reasons)

    # 泛型细分完整度公式：honeycombing 与 cysts 对称计分（0/4 -> 0.30, 4/4 -> 0.95）
    hc_item = ObservedEvidenceItem(
        evidence_id="E1",
        source_specialty="radiology",
        modality="radiology_sign",
        sign_key="honeycombing",
        statement="蜂窝",
        supporting_fact_ids=["CT4"],
    )
    hc_low, _ = compute_evidence_reliability(
        hc_item, reading=_make_reading(), raw_ct_observations=[], pending_fact_ids=[]
    )
    assert hc_low == 0.30

    hc_high, _ = compute_evidence_reliability(
        hc_item,
        reading=_make_reading(
            hc_morph="multilayer_ge_3_layers",
            hc_wall="thick_ge_1mm",
            hc_size="uniform_3_10mm",
            hc_dist=["subpleural", "basal"],
        ),
        raw_ct_observations=[],
        pending_fact_ids=[],
    )
    assert hc_high == 0.95

    cyst_item = ObservedEvidenceItem(
        evidence_id="E2",
        source_specialty="radiology",
        modality="radiology_sign",
        sign_key="cysts",
        statement="囊肿",
        supporting_fact_ids=["CT5"],
    )
    cyst_low, _ = compute_evidence_reliability(
        cyst_item,
        reading=_make_reading(cyst_status="present"),
        raw_ct_observations=[],
        pending_fact_ids=[],
    )
    cyst_high, _ = compute_evidence_reliability(
        cyst_item, reading=reading, raw_ct_observations=[], pending_fact_ids=[]
    )
    assert cyst_low == 0.30
    assert cyst_high == 0.95

    # 分布标量键统一评分（不再偏心打压 subpleural_sparing == "no"）
    sparing_item = ObservedEvidenceItem(
        evidence_id="E3",
        source_specialty="radiology",
        modality="radiology_distribution",
        sign_key="subpleural_sparing",
        statement="胸膜下豁免状态",
        supporting_fact_ids=["CT3"],
    )
    sparing_no, _ = compute_evidence_reliability(
        sparing_item,
        reading=_make_reading(axial="diffuse_random", subpleural_sparing="no"),
        raw_ct_observations=[],
        pending_fact_ids=[],
    )
    sparing_yes, _ = compute_evidence_reliability(
        sparing_item,
        reading=_make_reading(axial="diffuse_random", subpleural_sparing="yes"),
        raw_ct_observations=[],
        pending_fact_ids=[],
    )
    assert sparing_no == sparing_yes == 0.80

    # limited_by_exam 强制封顶
    capped, reasons = compute_evidence_reliability(
        hc_item,
        reading=_make_reading(
            hc_morph="multilayer_ge_3_layers",
            hc_wall="thick_ge_1mm",
            hc_size="uniform_3_10mm",
            hc_dist=["subpleural"],
        ),
        raw_ct_observations=[],
        pending_fact_ids=[],
        recheck_responses=[
            QueryResponse(
                query_id="B1",
                target_specialty="radiology",
                status="limited_by_exam",
                answer="扫描条件受限，无法进一步细化",
                supporting_fact_ids=["CT4"],
            )
        ],
    )
    assert capped <= 0.35
    assert any("limited_by_exam" in r for r in reasons)

    # 非蜂窝征象的跨观察极性冲突折减（英文 & 中文）
    assert len(_SIGN_POLARITY_PATTERNS) == 20
    conflict_en, _ = compute_evidence_reliability(
        cyst_item,
        reading=reading,
        raw_ct_observations=[
            CTObservationRecord(obs_id="CT1", kind="overview", prompt="p", text="Thin-walled cysts are present."),
            CTObservationRecord(obs_id="CT6", kind="probe", prompt="p", text="No cysts are identified."),
        ],
        pending_fact_ids=[],
    )
    assert conflict_en < cyst_high

    mosaic_item = ObservedEvidenceItem(
        evidence_id="E4",
        source_specialty="radiology",
        modality="radiology_sign",
        sign_key="mosaic_attenuation",
        statement="马赛克灌注",
        supporting_fact_ids=["CT4"],
    )
    mosaic_base, _ = compute_evidence_reliability(
        mosaic_item, reading=reading, raw_ct_observations=[], pending_fact_ids=[]
    )
    mosaic_conflict_zh, _ = compute_evidence_reliability(
        mosaic_item,
        reading=reading,
        raw_ct_observations=[
            CTObservationRecord(obs_id="CT1", kind="overview", prompt="p", text="双肺可见马赛克灌注。"),
            CTObservationRecord(obs_id="CT2", kind="probe", prompt="p", text="未见明显马赛克灌注。"),
        ],
        pending_fact_ids=[],
    )
    assert mosaic_conflict_zh < mosaic_base


def test_shafer_discount_and_dempster_combine_exact() -> None:
    disc, omega = shafer_discount({"uip型": 0.85}, 0.30)
    assert abs(disc["uip型"] - 0.255) < 1e-6
    assert abs(omega - 0.745) < 1e-6

    fused, fused_omega = dempster_combine([
        shafer_discount({"uip型": 0.85}, 0.30),
        shafer_discount({"nsip型": 0.85}, 0.90),
    ])
    assert fused["nsip型"] > fused["uip型"]
    assert 0.0 < fused_omega < 1.0


def test_discounted_fusion_single_source_and_dual_axis_symmetric() -> None:
    # 选项 3A：单源独占轴（仅影像科）支点低可靠且反事实已证实退化候选 -> 依据 Shafer Ω > m(orig) 解除强支持锁死
    single_revised = evaluate_discounted_fusion(
        "imaging_pattern",
        original_top="UIP型",
        alternative_candidates=["NSIP型"],
        specialty_supports={"radiology": {"UIP型": "strong"}},
        specialty_alphas={"radiology": 0.30},
        counterfactual_alternative="NSIP型",
    )
    assert single_revised.revised is True
    assert single_revised.outcome == "revised_by_discounting"
    assert single_revised.fused_top == "NSIP型"
    assert single_revised.fused_uncertainty > single_revised.fused_beliefs["uip型"]

    # 单源高可靠（α=0.95）-> 维持原判
    single_retained = evaluate_discounted_fusion(
        "imaging_pattern",
        original_top="UIP型",
        alternative_candidates=["NSIP型"],
        specialty_supports={"radiology": {"UIP型": "strong"}},
        specialty_alphas={"radiology": 0.95},
        counterfactual_alternative="NSIP型",
    )
    assert single_retained.revised is False
    assert single_retained.outcome == "retained_confirmed"
    assert single_retained.fused_top == "UIP型"

    # 多源同轴融合（primary_etiology 轴，非 UIP/NSIP 病种）对称工作
    etiology_revised = evaluate_discounted_fusion(
        "primary_etiology",
        original_top="结节病",
        alternative_candidates=["慢性过敏性肺炎"],
        specialty_supports={
            "pulmonology": {"结节病": "strong"},
            "pathology": {"慢性过敏性肺炎": "strong"},
        },
        specialty_alphas={"pulmonology": 0.40, "pathology": 0.95},
    )
    assert etiology_revised.revised is True
    assert etiology_revised.outcome == "revised_by_discounting"
    assert etiology_revised.fused_top == "慢性过敏性肺炎"


def test_plan_and_finalize_mechanism_b_end_to_end_dual_axis() -> None:
    # 场景：单源影像低可靠粗标签（无病名->模式硬编码）+ 多源病因轴（非 UIP/NSIP 场景）
    state = SharedMDDState(
        case_id="03",
        active_specialties=["radiology", "pulmonology", "pathology"],
        has_hrct=True,
        latest_opinions={
            "radiology": SpecialistOpinion(
                case_id="03",
                specialty="radiology",
                clinical_summary="LAM模式",
                reasoning_chain=[ReasoningItem(dimension="囊性", finding="囊肿", supporting_fact_ids=["CT4"])],
                differential_diagnoses=[
                    DifferentialCandidate(
                        diagnosis="LAM模式",
                        support_strength="strong",
                        supporting_fact_ids=["CT4"],
                        rationale="囊肿",
                    )
                ],
            ),
            "pulmonology": SpecialistOpinion(
                case_id="03",
                specialty="pulmonology",
                clinical_summary="临床提示甲类病因",
                reasoning_chain=[ReasoningItem(dimension="暴露", finding="待回报关键暴露", supporting_fact_ids=["P1"])],
                differential_diagnoses=[
                    DifferentialCandidate(
                        diagnosis="结节病",
                        support_strength="strong",
                        supporting_fact_ids=["P1"],
                        rationale="初步线索",
                    )
                ],
            ),
            "pathology": SpecialistOpinion(
                case_id="03",
                specialty="pathology",
                clinical_summary="病理提示肉芽肿",
                reasoning_chain=[ReasoningItem(dimension="病理", finding="肉芽肿伴气道分布", supporting_fact_ids=["B1"])],
                differential_diagnoses=[
                    DifferentialCandidate(
                        diagnosis="过敏性肺炎",
                        support_strength="strong",
                        supporting_fact_ids=["B1"],
                        rationale="病理特征",
                    )
                ],
            ),
        },
        pending_fact_ids=["P1"],
    )

    def _plan_response() -> ModelResponse:
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="final_result",
                    args={
                        "candidates": [
                            {
                                "evidence": {
                                    "evidence_id": "E1",
                                    "source_specialty": "radiology",
                                    "modality": "radiology_sign",
                                    "sign_key": "cysts",
                                    "statement": "多发囊肿",
                                    "supporting_fact_ids": ["CT4"],
                                },
                                "cross_modal_tension": True,
                                "tension_summary": "囊性表现缺乏形态细化且与临床/病理不符",
                                "candidate_query": {
                                    "query_id": "B1",
                                    "target_specialty": "radiology",
                                    "intent": "verify_conflict",
                                    "question": "请核实囊性病变的形态、壁厚、大小及分布特征",
                                    "context_fact_ids": ["B1"],
                                    "source_specialties": ["pathology"],
                                },
                            }
                        ],
                        "disputed_axes": [
                            {
                                "axis": "imaging_pattern",
                                "original_top": "LAM模式",
                                "alternative_candidates": ["LCH模式"],
                            },
                            {
                                "axis": "primary_etiology",
                                "original_top": "结节病",
                                "alternative_candidates": ["过敏性肺炎"],
                            },
                        ],
                    },
                )
            ]
        )

    call_idx = {"n": 0}

    def respond_distinct(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del messages
        final_tool = next(t for t in info.output_tools if t.name == "final_result")
        schema_props = final_tool.parameters_json_schema.get("properties", {})
        if "equivalent" in schema_props:
            return ModelResponse(
                parts=[ToolCallPart(tool_name="final_result", args={"equivalent": False, "reason": "不同病因"})]
            )
        if "matched" in schema_props:
            return ModelResponse(
                parts=[ToolCallPart(tool_name="final_result", args={"matched": False, "reason": "未显式匹配"})]
            )
        if "disputed_axes" in schema_props:
            return _plan_response()
        call_idx["n"] += 1
        if call_idx["n"] == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="final_result",
                        args={
                            "imaging_pattern": "LAM模式",
                            "primary_etiology": "结节病",
                            "anchor_stable": True,
                            "rationale": "基线判断",
                        },
                    )
                ]
            )
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="final_result",
                    args={
                        "imaging_pattern": "LCH模式",
                        "primary_etiology": "过敏性肺炎",
                        "anchor_stable": True,
                        "rationale": "移除无细节囊肿后偏移",
                    },
                )
            ]
        )

    plan = plan_mechanism_b_falsification(
        state,
        reading=_make_reading(primary_pattern="LAM模式", cyst_status="present"),
        raw_ct_observations=[],
        model=FunctionModel(respond_distinct),
        config=LLMParams(model="test-model", max_steps=3),
    )
    assert plan.probes_used == 2
    assert len(plan.dispatched_queries) == 1
    assert plan.dispatched_queries[0].target_specialty == "radiology"
    assert plan.dispatched_queries[0].objective_context == ""

    result = finalize_mechanism_b_falsification(
        plan,
        updated_state=state,
        updated_reading=_make_reading(primary_pattern="LAM模式", cyst_status="present"),
        raw_ct_observations=[],
        responses=[
            QueryResponse(
                query_id="B1",
                target_specialty="radiology",
                status="limited_by_exam",
                answer="图像条件受限，无法细化囊壁与大小",
                supporting_fact_ids=["CT4"],
            )
        ],
        model=FunctionModel(respond_distinct),
        config=LLMParams(model="test-model", max_steps=3),
    )
    assert result.triggered is True
    by_axis = {rec.axis: rec for rec in result.fusion_records}
    # 影像单源独占轴通过 Shafer Ω + 反事实退化候选解除锁死
    assert by_axis["imaging_pattern"].revised is True
    assert by_axis["imaging_pattern"].fused_top == "LCH模式"
    # 呼吸科未在本次测试中被提取为低可靠支点，故默认 α=0.90 维持原判（验证不乱打折）
    assert by_axis["primary_etiology"].revised is False
    assert len(result.revised_directives) == 1


def test_mechanism_b_plan_dedups_evidence_id_and_clears_non_radiology_fields() -> None:
    state = SharedMDDState(
        case_id="03",
        active_specialties=["radiology", "pulmonology", "rheumatology"],
        has_hrct=True,
        latest_opinions={
            "pulmonology": SpecialistOpinion(
                case_id="03",
                specialty="pulmonology",
                clinical_summary="呼吸科评估",
                reasoning_chain=[ReasoningItem(dimension="症状", finding="干咳", supporting_fact_ids=["P1"])],
            ),
            "rheumatology": SpecialistOpinion(
                case_id="03",
                specialty="rheumatology",
                clinical_summary="风湿评估",
                reasoning_chain=[ReasoningItem(dimension="抗体", finding="抗体阳性", supporting_fact_ids=["S1"])],
            ),
        },
    )
    attempts = 0

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal attempts
        del messages
        attempts += 1
        final_tool = next(t for t in info.output_tools if t.name == "final_result")
        schema_props = final_tool.parameters_json_schema.get("properties", {})
        if "disputed_axes" in schema_props:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="final_result",
                        args={
                            "candidates": [
                                {
                                    "evidence": {
                                        "evidence_id": "E1",
                                        "source_specialty": "pulmonology",
                                        "modality": "clinical_history",
                                        "statement": "干咳",
                                        "supporting_fact_ids": ["P1"],
                                    },
                                    "candidate_query": {
                                        "query_id": "B1",
                                        "target_specialty": "rheumatology",
                                        "intent": "verify_conflict",
                                        "question": "请核实皮疹史",
                                        "context_fact_ids": ["P1"],
                                        "clinical_hypothesis": "ASS",
                                        "quantitative_only": True,
                                        "source_specialties": ["pulmonology"],
                                    },
                                },
                                {
                                    "evidence": {
                                        "evidence_id": "E1",
                                        "source_specialty": "rheumatology",
                                        "modality": "clinical_lab",
                                        "statement": "抗体阳性",
                                        "supporting_fact_ids": ["S1"],
                                    },
                                },
                            ],
                            "disputed_axes": [],
                        },
                    )
                ]
            )
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="final_result",
                    args={
                        "imaging_pattern": None,
                        "primary_etiology": "抗合成酶综合征相关ILD",
                        "anchor_stable": True,
                        "rationale": "基线与扰动均一致",
                    },
                )
            ]
        )

    plan = plan_mechanism_b_falsification(
        state,
        reading=None,
        raw_ct_observations=[],
        model=FunctionModel(respond),
        config=LLMParams(model="test-model", max_steps=3),
    )
    assert len(plan.pivots) == 2
    assert len({p.evidence.evidence_id for p in plan.pivots}) == 2
    assert attempts == 4


def test_mechanism_b_plan_rejects_overlong_disputed_axis_labels() -> None:
    state = SharedMDDState(
        case_id="03",
        active_specialties=["radiology", "pulmonology"],
        has_hrct=True,
        latest_opinions={
            "radiology": SpecialistOpinion(
                case_id="03",
                specialty="radiology",
                clinical_summary="UIP型",
                reasoning_chain=[ReasoningItem(dimension="纤维化", finding="网状影", supporting_fact_ids=["CT1"])],
            ),
        },
    )
    attempts = 0

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal attempts
        del messages
        final_tool = next(t for t in info.output_tools if t.name == "final_result")
        schema_props = final_tool.parameters_json_schema.get("properties", {})
        if "disputed_axes" in schema_props:
            attempts += 1
            if attempts == 1:
                axis_args = [
                    {
                        "axis": "imaging_pattern",
                        "original_top": "典型UIP型（下叶胸膜下优势，网状影与蜂窝样改变）",
                        "alternative_candidates": ["NSIP型"],
                    }
                ]
            else:
                axis_args = [
                    {
                        "axis": "imaging_pattern",
                        "original_top": "UIP型",
                        "alternative_candidates": ["NSIP型"],
                    }
                ]
            return ModelResponse(
                parts=[ToolCallPart(tool_name="final_result", args={"candidates": [], "disputed_axes": axis_args})]
            )
        raise AssertionError("unexpected call")

    plan = plan_mechanism_b_falsification(
        state,
        reading=_make_reading(),
        raw_ct_observations=[],
        model=FunctionModel(respond),
        config=LLMParams(model="test-model", max_steps=4, max_retries=2),
    )
    assert attempts == 2
    assert plan.disputed_axes[0].original_top == "UIP型"


def test_finalize_mechanism_b_enables_semantic_check_by_default_on_cli_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del messages
        final_tool = next(t for t in info.output_tools if t.name == "final_result")
        schema_props = final_tool.parameters_json_schema.get("properties", {})
        if "equivalent" in schema_props:
            return ModelResponse(
                parts=[ToolCallPart(tool_name="final_result", args={"equivalent": True, "reason": "等价"})]
            )
        if "matched" in schema_props:
            return ModelResponse(
                parts=[ToolCallPart(tool_name="final_result", args={"matched": True, "reason": "显式匹配"})]
            )
        raise AssertionError(f"unexpected schema: {sorted(schema_props)}")

    outer_models_seen: list[bool] = []

    @contextmanager
    def fake_outer_managed_model(
        role: str,
        model: Any,
        config: Any,
    ) -> Iterator[tuple[FunctionModel, LLMParams]]:
        assert role == "chair"
        assert model is None and config is None
        outer_models_seen.append(True)
        yield FunctionModel(respond), LLMParams(model="test-model", max_steps=2)

    @contextmanager
    def fake_inner_managed_model(
        role: str,
        model: Any,
        config: Any,
    ) -> Iterator[tuple[FunctionModel, LLMParams]]:
        assert role == "chair"
        del model, config
        yield FunctionModel(respond), LLMParams(model="test-model", max_steps=2)

    from mdd_orchestrator import boundary_probe

    monkeypatch.setattr(mechanism_b, "managed_specialist_model", fake_outer_managed_model)
    monkeypatch.setattr(boundary_probe, "managed_specialist_model", fake_inner_managed_model)

    state = SharedMDDState(
        case_id="03",
        active_specialties=["radiology", "pulmonology", "rheumatology"],
        has_hrct=True,
        latest_opinions={
            "radiology": SpecialistOpinion(
                case_id="03",
                specialty="radiology",
                clinical_summary="NSIP模式",
                differential_diagnoses=[
                    DifferentialCandidate(
                        diagnosis="抗合成酶综合征相关ILD（纤维化性NSIP伴OP重叠模式）",
                        support_strength="strong",
                        supporting_fact_ids=["CT1"],
                        rationale="影像描述",
                    )
                ],
            ),
            "pulmonology": SpecialistOpinion(
                case_id="03",
                specialty="pulmonology",
                clinical_summary="ASS",
                differential_diagnoses=[
                    DifferentialCandidate(
                        diagnosis="抗合成酶综合征（抗PL-7型）相关间质性肺病",
                        support_strength="strong",
                        supporting_fact_ids=["P1"],
                        rationale="临床",
                    )
                ],
            ),
            "rheumatology": SpecialistOpinion(
                case_id="03",
                specialty="rheumatology",
                clinical_summary="ASS",
                differential_diagnoses=[
                    DifferentialCandidate(
                        diagnosis="ASS-ILD",
                        support_strength="strong",
                        supporting_fact_ids=["R1"],
                        rationale="血清学",
                    )
                ],
            ),
        },
    )
    plan = MechanismBPlan(
        baseline_state=DiagnosticAxisState(imaging_pattern="NSIP型", primary_etiology="抗合成酶综合征相关ILD"),
        disputed_axes=[
            DisputedAxisDraft(axis="imaging_pattern", original_top="NSIP型", alternative_candidates=["UIP型"]),
            DisputedAxisDraft(axis="primary_etiology", original_top="抗合成酶综合征相关ILD", alternative_candidates=["特发性肺纤维化"]),
        ],
    )

    # CLI 路径：不传 model / config，默认必须启用语义匹配并产出非空 fused_beliefs
    result = finalize_mechanism_b_falsification(
        plan,
        updated_state=state,
        updated_reading=_make_reading(primary_pattern="NSIP型"),
        raw_ct_observations=[],
        responses=[],
    )
    by_axis = {rec.axis: rec for rec in result.fusion_records}
    assert by_axis["imaging_pattern"].fused_beliefs
    assert by_axis["primary_etiology"].fused_beliefs
    assert set(by_axis["primary_etiology"].discounted_sources.keys()) == {"radiology", "pulmonology", "rheumatology"}


def test_mechanism_b_prompt_aware_conflict_and_not_recorded_cap() -> None:
    from mdd_orchestrator.mechanism_b import _has_cross_observation_conflict

    obs = [
        CTObservationRecord(
            obs_id="CT1",
            kind="overview",
            prompt="overview",
            text="Extensive reticular densities. No honeycombing seen.",
        ),
        CTObservationRecord(
            obs_id="CT6",
            kind="probe",
            prompt="Evaluate whether honeycombing is clearly present in the lower lobes.",
            text="Bilateral; moderate.",
        ),
    ]
    assert _has_cross_observation_conflict("honeycombing", obs) is True

    # Compare prompt must not be treated as a single-sign terse positive
    compare_obs = [
        CTObservationRecord(
            obs_id="CT1",
            kind="overview",
            prompt="overview",
            text="No honeycombing seen.",
        ),
        CTObservationRecord(
            obs_id="CT7",
            kind="probe",
            prompt="Compare honeycombing versus traction bronchiectasis in the lower lobes.",
            text="Bilateral; mild.",
        ),
    ]
    assert _has_cross_observation_conflict("honeycombing", compare_obs) is False

    lab_item = ObservedEvidenceItem(
        evidence_id="EV1",
        source_specialty="rheumatology",
        modality="clinical_lab",
        statement="单项抗PL-12阳性",
        supporting_fact_ids=["R4"],
    )
    score, reasons = compute_evidence_reliability(
        lab_item,
        reading=None,
        raw_ct_observations=[],
        pending_fact_ids=[],
        recheck_responses=[
            QueryResponse(
                query_id="Q1",
                target_specialty="rheumatology",
                status="not_recorded",
                answer="无复核记录",
                supporting_fact_ids=["R4"],
            )
        ],
    )
    assert score == 0.50
    assert any("not_recorded" in r for r in reasons)


def test_mechanism_b_imaging_pattern_blocks_echo_chamber_and_unlocks_low_reliability() -> None:
    state = SharedMDDState(
        case_id="03",
        active_specialties=["radiology", "pulmonology"],
        has_hrct=True,
        latest_opinions={
            "radiology": SpecialistOpinion(
                case_id="03",
                specialty="radiology",
                clinical_summary="影像模式 NSIP型",
                differential_diagnoses=[
                    DifferentialCandidate(
                        diagnosis="NSIP型",
                        support_strength="moderate",
                        supporting_fact_ids=["CT1"],
                        rationale="初评",
                    )
                ],
            ),
            "pulmonology": SpecialistOpinion(
                case_id="03",
                specialty="pulmonology",
                clinical_summary="转述 NSIP型",
                differential_diagnoses=[
                    DifferentialCandidate(
                        diagnosis="NSIP型",
                        support_strength="strong",
                        supporting_fact_ids=["P1"],
                        rationale="照抄影像初评",
                    )
                ],
            ),
        },
    )
    plan = MechanismBPlan(
        baseline_state=DiagnosticAxisState(imaging_pattern="NSIP型", primary_etiology="抗合成酶综合征"),
        pivots=[],
        disputed_axes=[
            DisputedAxisDraft(axis="imaging_pattern", original_top="NSIP型", alternative_candidates=["UIP型"]),
        ],
    )
    # 即使呼吸科写 strong，imaging_pattern 融合不得采信呼吸科回音票
    from mdd_orchestrator.mechanism_b import _collect_direct_axis_supports

    supports = _collect_direct_axis_supports(
        state,
        axis="imaging_pattern",
        original_top="NSIP型",
        alternatives=["UIP型"],
        semantic_check=False,
    )
    assert set(supports.keys()) == {"radiology"}

    # 单源低可靠且不确定度大于原信念时，即使无 counterfactual_alternative 也须回退解除锁死
    rec = evaluate_discounted_fusion(
        "imaging_pattern",
        original_top="NSIP型",
        alternative_candidates=["UIP型"],
        specialty_supports={"radiology": {"NSIP型": "moderate"}},
        specialty_alphas={"radiology": 0.35},
        counterfactual_alternative=None,
    )
    assert rec.revised is True
    assert rec.fused_top == "UIP型"
    assert rec.outcome == "revised_by_discounting"
