"""mdd_orchestrator/workflow.py：确定性状态机、多轮仲裁、熔断与异常透传测试。"""

from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path
from typing import Any

import pytest
from pydantic_ai.messages import (
    ModelMessage,
    ModelResponse,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel

from configs.llm_config import LLMParams
from intake.project import build_case_views
from intake.run import case_from_payload
from llm.checkpoint import checkpoint_calls
from mdd_orchestrator.workflow import run_mdd_workflow
from schemas.case_views import CaseViews
from schemas.protocol import GROUPS, PROTOCOL, SHARED_CALLS
from tests.factories import make_case_input, make_ild_record_json
from tools.ct_quant import (
    CTQuantRecord,
    EsophagusMetrics,
    EsophagusSegmentMetrics,
    LungLobeMetrics,
    LungMetrics,
    VesselMetrics,
)
from tools.ct_reader.cache import CTObservationRecord
from tools.ct_reader.dicom import CTSeriesInfo
from tools.ragflow.retrieve import (
    DocumentMeta,
    RetrievalFilter,
    RetrievalResult,
    RetrievedChunk,
)


class _StubRetriever:
    def __init__(self, *, error: Exception | None = None) -> None:
        self._error = error
        meta = DocumentMeta(
            document_id="doc-01",
            document_name="001_ATS_ERS_2022.pdf",
            doc_role="临床诊疗证据",
            clinical_stages=("诊断与鉴别",),
            disease_domains=("通用ILD",),
            special_scenarios=("常规",),
            population="成人",
            region_scope="国际",
            evidence_level="循证临床指南",
            publication_year=2022,
        )
        self._result = RetrievalResult(
            query="ILD MDD",
            chunks=[
                RetrievedChunk(
                    chunk_id="chk-wf-01",
                    document_id="doc-01",
                    document_name="001_ATS_ERS_2022.pdf",
                    content="ATS/ERS ILD diagnosis guideline excerpt.",
                    similarity=0.89,
                    meta=meta,
                )
            ],
            applied_stage="strict",
            matched_document_count=1,
        )

    def retrieve(self, query: str, filt: RetrievalFilter | None = None) -> RetrievalResult:
        del query, filt
        if self._error is not None:
            raise self._error
        return self._result


class _StubCTSession:
    def __init__(self) -> None:
        self._series = CTSeriesInfo(
            label="轴位 · 肺窗",
            thickness="1.0",
            patient_key=("03", ""),
            patient_name="ANON",
            study_uid="1.2.3",
            study_date="20250929",
            kernel="LUNG",
            frames=400,
            source_path="/fake/03",
        )
        self._observations: list[CTObservationRecord] = []
        self.asked: list[str] = []

    @property
    def series_info(self) -> CTSeriesInfo:
        return self._series

    @property
    def observations(self) -> list[CTObservationRecord]:
        return list(self._observations)

    def read_overview(self, *, prompt: str | None = None) -> CTObservationRecord:
        rec = CTObservationRecord(
            obs_id=f"CT{len(self._observations) + 1}",
            kind="overview",
            prompt=prompt or "overview",
            text="Subpleural and basal reticulation with mild GGO.",
            cached=False,
        )
        self._observations.append(rec)
        return rec

    def ask(self, question: str) -> CTObservationRecord:
        self.asked.append(question)
        rec = CTObservationRecord(
            obs_id=f"CT{len(self._observations) + 1}",
            kind="probe",
            prompt=question,
            text="No centrilobular nodules; subpleural sparing absent.",
            cached=False,
        )
        self._observations.append(rec)
        return rec


def _make_views(*, has_hrct: bool = True) -> CaseViews:
    return build_case_views(
        make_case_input("03", hrct_dicom_path="/fake/03" if has_hrct else None)
    )


def _opinion_args(
    specialty: str,
    summary: str,
    *,
    fact_ids: list[str] | None = None,
    patterns: tuple[str, ...] = (),
) -> dict[str, Any]:
    chain = (
        [
            {
                "dimension": "核心依据",
                "finding": summary,
                "supporting_fact_ids": fact_ids,
                "cited_chunk_ids": [],
            }
        ]
        if fact_ids
        else []
    )
    return {
        "case_id": "03",
        "specialty": specialty,
        "clinical_summary": f"初评倾向{patterns[0]}。" if patterns else summary,
        "objective_findings": chain + [
            dict(dimension="形态", finding=f"第{i}项合成所见", supporting_fact_ids=[f"CT{i}"])
            for i in range(2, len(patterns) + 1)
        ],
        "differential_diagnoses": [],
        "pattern_candidates": [
            dict(pattern=name, supporting_fact_ids=[f"CT{i}"], rationale="合成形态依据。",
                 reconsider_if="复核改变形态判断。")
            for i, name in enumerate(patterns, 1)
        ],
        "pattern_comparisons": [
            dict(left=f"P{i}", right=f"P{j}", preferred=f"P{i}", left_ids=[f"CT{i}"],
                 right_ids=[f"CT{j}"], rationale="合成分布差异。", reconsider_if="重查分布。")
            for i, j in combinations(range(1, len(patterns) + 1), 2)
        ],
        "evidence_gaps": [],
        "cross_specialty_queries": [],
        "cited_guidelines": [],
    }


def _reading_args(
    *,
    fact_ids: list[str] | None = None,
) -> dict[str, Any]:
    refs = ["CT1"] if fact_ids is None else fact_ids
    return {
        "inspiratory_quality": "good",
        "inspiratory_quality_note": "",
        "distribution": {
            "craniocaudal": "lower_predominant",
            "craniocaudal_other": None,
            "symmetry": "symmetric",
            "axial": "subpleural_predominant",
            "axial_other": None,
            "subpleural_sparing": "no",
            "supporting_fact_ids": refs,
        },
        "fibrosis": {
            "reticulation": {
                "status": "present",
                "reticulation_type": "fine",
                "distribution": ["subpleural"],
                "supporting_fact_ids": refs,
            },
            "traction_bronchiectasis": {
                "status": "absent",
                "severity": None,
                "distribution": [],
                "supporting_fact_ids": refs,
            },
            "honeycombing": {
                "status": "absent",
                "morphology": None,
                "wall": None,
                "distribution": [],
                "size": None,
                "supporting_fact_ids": refs,
            },
            "architectural_distortion": {
                "status": "not_reported",
                "manifestations": [],
                "severity": None,
                "supporting_fact_ids": [],
            },
            "lobar_volume_loss": {
                "status": "absent",
                "laterality": None,
                "supporting_fact_ids": refs,
            },
        },
        "infiltrative_active": {
            "ggo": {
                "status": "present",
                "density": "faint",
                "margin": "ill_defined",
                "distribution": ["diffuse"],
                "with_fine_reticulation": "yes",
                "supporting_fact_ids": refs,
            },
            "consolidation": {
                "status": "absent",
                "morphology": [],
                "distribution": [],
                "air_bronchogram": None,
                "supporting_fact_ids": refs,
            },
            "nodules": {
                "status": "absent",
                "distribution": [],
                "morphology": [],
                "supporting_fact_ids": refs,
            },
        },
        "small_airway": {
            "mosaic_attenuation": {
                "status": "not_reported",
                "mosaic_type": None,
                "distribution": [],
                "supporting_fact_ids": [],
            },
            "air_trapping": {
                "status": "unassessable",
                "expiratory_confirmed": None,
                "severity": None,
                "unassessable_reason": "现有观察无法直接确认空气潴留。",
                "supporting_fact_ids": [],
            },
            "three_density_sign": {
                "status": "not_reported",
                "supporting_fact_ids": [],
            },
        },
        "cystic_emphysema": {
            "cysts": {
                "status": "absent",
                "shape": None,
                "wall": None,
                "distribution": [],
                "size": None,
                "supporting_fact_ids": refs,
            },
            "emphysema_bullae": {
                "status": "absent",
                "emphysema_types": [],
                "distribution": [],
                "supporting_fact_ids": refs,
            },
        },
        "other_findings": {
            "lymphadenopathy": {
                "status": "not_reported",
                "locations": [],
                "supporting_fact_ids": [],
            },
            "pleural_effusion": {
                "status": "absent",
                "amount": None,
                "supporting_fact_ids": refs,
            },
            "pleural_thickening": {
                "status": "absent",
                "extent": None,
                "supporting_fact_ids": refs,
            },
            "pleural_calcification": {
                "status": "absent",
                "supporting_fact_ids": refs,
            },
            "pulmonary_artery": {
                "mpa_enlarged": "unassessable",
                "mpa_measured_note": None,
                "pa_ao_ratio_enlarged": "unassessable",
                "pa_ao_measured_note": None,
                "unassessable_reason": "待定量测量或纵隔窗核实大血管径线。",
                "supporting_fact_ids": [],
            },
            "esophagus": {
                "status": "not_reported",
                "note": None,
                "supporting_fact_ids": [],
            },
        },
    }


def _role_configs() -> dict[str, LLMParams]:
    return {
        "radiology": LLMParams(max_steps=6),
        "pulmonology": LLMParams(max_steps=6),
        "rheumatology": LLMParams(max_steps=6),
        "pathology": LLMParams(max_steps=6),
        "chair": LLMParams(max_steps=6),
        "independent": LLMParams(max_steps=6),
    }


def _chair_model_for_workflow(
    *,
    dispatch_round1: list[dict[str, Any]],
    unresolved_on_stop: bool = False,
    conclusion_fact_ids: list[str] | None = None,
    pattern_selection: dict[str, Any] | None = None,
) -> FunctionModel:
    arb_calls = 0

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal arb_calls
        tool_names = {t.name for t in info.function_tools}
        # 终判 和 arbitration 挂载了 search_guidelines；evidence_merge 无工具
        if "search_guidelines" not in tool_names:
            merged_conflicts = (
                [
                    {
                        "conflict_id": "D1",
                        "is_core": True,
                        "topic": "影像气道受累征象",
                        "involved_specialties": ["radiology", "pulmonology"],
                        "summary": (
                            "影像与呼吸仍存在不同解读"
                            if unresolved_on_stop
                            else "影像复核已反馈核查结果"
                        ),
                        "resolved": not unresolved_on_stop,
                        "resolution_note": (
                            "已达讨论轮次上限保留分歧"
                            if unresolved_on_stop
                            else "已结合影像复核答复处理"
                        ),
                    }
                ]
                if dispatch_round1
                else []
            )
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="final_result",
                        args={
                            "established_phenotype": None,
                            **(pattern_selection or {}),
                            "working_diagnosis": None,
                            "resolved_false_gaps": [
                                {
                                    "original_specialty": "pulmonology",
                                    "item": "自身抗体谱",
                                    "resolved_by_specialty": "rheumatology",
                                    "evidence_summary": "抗 EJ 阳性、抗 SSA/Ro52kD 阳性",
                                }
                            ],
                            "true_gaps": [],
                            "confirmed_key_findings": ["抗 EJ 阳性", "胸膜下网格"],
                            "updated_conflicts": merged_conflicts,
                        },
                    )
                ]
            )

        # 区分 arbitration 与 终判（通过 final_result schema 中是否有 final_stage）
        final_tool = next(t for t in info.output_tools if t.name == "final_result")
        is_gating = "final_stage" in str(final_tool.parameters_json_schema)
        if is_gating:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="final_result",
                        args={
                            "final_stage": 2,
                            "stage_rationale": "肌炎抗体阳性伴肺弥散受限，尚待肌酶与肌活检/肌电图评估。",
                            "stage_cited_guidelines": [],
                            "conclusions": [
                                {
                                    "diagnosis": "抗合成酶综合征相关 ILD",
                                    "priority": "primary",
                                    "rationale": "抗 EJ 阳性与雷诺现象支持。",
                                    "supporting_fact_ids": (
                                        conclusion_fact_ids
                                        if conclusion_fact_ids is not None
                                        else ["R2"]
                                    ),
                                    "supporting_specialties": ["rheumatology", "radiology"],
                                    "limiting_points": [],
                                    "cited_guidelines": [],
                                }
                            ],
                            "recommended_workups": [
                                {
                                    "item": "肌酶谱检查",
                                    "priority": "targeted",
                                    "purpose": "评估肌炎活动度",
                                    "expected_impact": "进一步支持 CTD-ILD 分类",
                                    "feasibility_note": "评估耐受后进行",
                                    "cited_guidelines": [],
                                }
                            ],
                        },
                    )
                ]
            )

        arb_calls += 1
        if arb_calls == 1 and dispatch_round1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="final_result",
                        args={
                            "consensus_points": ["存在纤维化性肺间质病变"],
                            "identified_conflicts": ["待明确是否伴气道受累征象"],
                            "auto_resolved_queries": ["风湿抗体已由风湿科明确"],
                            "dispatched_queries": dispatch_round1,
                            "conflicts": [
                                {
                                    "conflict_id": "D1",
                                    "is_core": True,
                                    "topic": "影像气道受累征象",
                                    "involved_specialties": ["radiology", "pulmonology"],
                                    "summary": "需影像复核是否见小叶中心结节",
                                    "resolved": False,
                                    "resolution_note": "",
                                }
                            ],
                            "chair_notes": "派发首轮定向核查。",
                        },
                    )
                ]
            )

        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="final_result",
                    args={
                        "consensus_points": ["多学科核查完成"],
                        "identified_conflicts": [],
                        "auto_resolved_queries": [],
                        "dispatched_queries": [],
                        "conflicts": (
                            [
                                {
                                    "conflict_id": "D1",
                                    "is_core": True,
                                    "topic": "影像气道受累征象",
                                    "involved_specialties": ["radiology", "pulmonology"],
                                    "summary": (
                                        "影像与呼吸仍存在不同解读"
                                        if unresolved_on_stop
                                        else "影像复核已反馈核查结果"
                                    ),
                                    "resolved": not unresolved_on_stop,
                                    "resolution_note": (
                                        "已达讨论轮次上限保留分歧"
                                        if unresolved_on_stop
                                        else "已结合影像复核答复处理"
                                    ),
                                }
                            ]
                            if dispatch_round1
                            else []
                        ),
                        "chair_notes": "仲裁收敛。",
                    },
                )
            ]
        )

    return FunctionModel(respond)


def _specialist_model(specialty: str, *, has_hrct: bool = True, patterns: tuple[str, ...] = ()) -> FunctionModel:
    default_facts = {
        "radiology": ["CT1"] if has_hrct else [],
        "pulmonology": ["S1"],
        "rheumatology": ["R2"],
    }.get(specialty, [])

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        final_tool = next(t for t in info.output_tools if t.name == "final_result")
        fields = final_tool.parameters_json_schema["properties"]
        if "inspiratory_quality" in fields:
            return ModelResponse(parts=[ToolCallPart("final_result", _reading_args())])
        is_recheck = "updated_opinion" in fields
        if is_recheck:
            if specialty == "radiology":
                has_probe = any(
                    isinstance(part, ToolReturnPart)
                    and "No centrilobular nodules" in str(part.content)
                    for msg in messages
                    for part in getattr(msg, "parts", [])
                )
                if not has_probe and any(t.name == "inspect_ct" for t in info.function_tools):
                    return ModelResponse(
                        parts=[
                            ToolCallPart(
                                tool_name="inspect_ct",
                                args={"region": "both lungs", "finding": "centrilobular nodules"},
                            )
                        ]
                    )
            recheck_facts = ["CT11"] if specialty == "radiology" else default_facts
            summary = "复核未见小叶中心结节。" if specialty == "radiology" else f"{specialty} 复核更新结论"
            update = _opinion_args(specialty, summary, fact_ids=recheck_facts)
            changes = {"objective_findings": update["objective_findings"]}
            if specialty != "radiology":
                changes["clinical_summary"] = update["clinical_summary"]
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="final_result",
                        args={
                            "responses": [
                                {
                                    "query_id": "Q1",
                                    "target_specialty": specialty,
                                    "status": "excluded",
                                    "answer": "复核未见小叶中心结节。",
                                    "supporting_fact_ids": recheck_facts,
                                    "cited_chunk_ids": [],
                                }
                            ],
                            "updated_opinion": changes,
                        },
                    )
                ]
            )
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="final_result",
                    args=_opinion_args(
                        specialty,
                        "双下肺胸膜下网格影。" if specialty == "radiology" else f"{specialty} 初评结论",
                        fact_ids=default_facts, patterns=patterns,
                    ),
                )
            ]
        )

    return FunctionModel(respond)


def test_workflow_happy_path_pass2_merge_gating_and_outputs(tmp_path: Path) -> None:
    ct_session = _StubCTSession()
    views = _make_views(has_hrct=True)
    trace, out_dir = run_mdd_workflow(
        case_views=views,
        ablation_mode="usual",
        max_rounds=2,
        output_dir=tmp_path,
        save_outputs=True,
        retriever=_StubRetriever(),
        ct_session=ct_session,
        role_configs=_role_configs(),
        role_models={
            "radiology": _specialist_model("radiology", patterns=("可能UIP型", "NSIP型")),
            "pulmonology": _specialist_model("pulmonology"),
            "rheumatology": _specialist_model("rheumatology"),
            "chair": _chair_model_for_workflow(
                pattern_selection=dict(
                    pattern_choice="P2", pattern_order=["P2", "P1"], pattern_fact_ids=["CT2", "CT11"],
                    pattern_reason="复核后结合所见改排第二候选。",
                    pattern_comparisons=[dict(left="P1", right="P2", preferred="P2", left_ids=["CT1"],
                                              right_ids=["CT2", "CT11"], rationale="复核后解释更多所见。",
                                              reconsider_if="实证被推翻。")],
                ),
                dispatch_round1=[
                    {
                        "query_id": "Q1",
                        "target_specialty": "radiology",
                        "intent": "verify_conflict",
                        "question": "请核查是否存在小叶中心结节或胸膜下保留区。",
                        "context_fact_ids": ["S1"],
                        "source_specialties": ["pulmonology"],
                    }
                ]
            ),
        },
    )

    assert out_dir is not None
    assert set(trace.llm_metadata) == {"chair", "radiology", "pulmonology", "rheumatology", "pathology"}
    assert [c.label for c in trace.metrics.llm_calls[-2:]] == ["chair:meta_final", "radiology:reading_sheet"]
    assert (out_dir / "clinical.html").is_file()
    assert out_dir.name.endswith(trace.run_id)
    from mdd_orchestrator.reporter import read_published_trace
    assert read_published_trace(out_dir, views.case_id, "usual").run_id == trace.run_id
    assert json.loads((out_dir / f"{out_dir.name}_decision.json").read_text())["metrics"] == trace.metrics.model_dump()
    assert trace.case_views.radiology_view.hrct_dicom_path is None
    for path in out_dir.iterdir():
        raw = path.read_text()
        assert "/fake/03" not in raw and "ANON" not in raw and '"1.2.3"' not in raw
    query = trace.arbitration_rounds[0].dispatched_queries[0]
    assert query.context_fact_ids == ["S1"]
    assert query.objective_context == next(
        f.content for f in views.pulmonology_view.clinical_facts if f.fact_id == "S1"
    )
    assert "[S1]" not in query.objective_context
    assert "clinical_hypothesis" not in query.model_dump()
    assert ct_session.asked[-1].isascii()
    assert [rnd.conflicts[0].conflict_id for rnd in trace.arbitration_rounds] == ["D1", "D1"]
    assert not trace.arbitration_rounds[0].conflicts[0].resolved
    assert trace.metrics.conflicts_identified == trace.metrics.conflicts_resolved == 1
    assert (out_dir / f"{out_dir.name}_decision.json").is_file()
    assert (out_dir / f"{out_dir.name}.md").is_file()
    assert (out_dir / f"{out_dir.name}_trace.json").is_file()
    assert (out_dir / f"{out_dir.name}.html").is_file()
    md = (out_dir / f"{out_dir.name}.md").read_text()
    html = (out_dir / f"{out_dir.name}.html").read_text()
    assert "视觉原始输入" not in md and "视觉原始输入" in html
    assert '<body class="blind-mode">' in html and 'class="stage-banner audit-only' in html
    assert "复核未见小叶中心结节" in md and "可能UIP型" not in md
    assert md.count("NSIP型") == 1 and "初评 P1" in html and "P2 → P1" in html

    assert trace.metrics.active_specialties == ["radiology", "pulmonology", "rheumatology"]
    assert "pathology" not in trace.initial_opinions
    assert trace.metrics.arbitration_rounds_used == 2
    assert trace.metrics.recheck_calls_by_specialty == {"radiology": 1}
    assert trace.metrics.ct_probes_pass1 == 9
    assert trace.metrics.ct_probes_pass2 == 1
    assert [r.obs_id for r in trace.raw_ct_observations] == [f"CT{i}" for i in range(1, 12)]
    assert trace.raw_ct_observations[-1].query_id == "Q1"
    assert trace.decision.final_stage == 2
    assert len(trace.decision.resolved_false_gaps) == 1
    assert "radiology_reading_initial" not in trace.model_dump()
    initial = trace.initial_opinions["radiology"]
    assert [c.pattern for c in initial.pattern_candidates] == ["可能UIP型", "NSIP型"]
    assert trace.latest_opinions["radiology"].pattern_candidates == initial.pattern_candidates
    assert trace.latest_opinions["radiology"].pattern_comparisons == initial.pattern_comparisons
    assert trace.decision.pattern_choice == "P2" and trace.decision.working_pattern == "NSIP型"
    assert trace.radiology_reading_latest is not None
    assert trace.radiology_reading_latest.pattern_synthesis.primary_pattern == "NSIP型"
    assert trace.radiology_reading_latest.pattern_synthesis.supporting_fact_ids == ["CT2", "CT11"]
    # 单改末端表单也不能引入新模式或推翻团队定稿。
    tampered = trace.model_dump(mode="json")
    tampered["radiology_reading_latest"]["pattern_synthesis"]["primary_pattern"] = "BIP型"
    with pytest.raises(ValueError, match="模式"):
        type(trace).model_validate(tampered)
    assert set(trace.latest_opinions["radiology"].model_dump().keys()) == {
        "case_id",
        "specialty",
        "clinical_summary",
        "objective_findings",
        "differential_diagnoses",
        "comparisons",
        "pattern_candidates",
        "pattern_comparisons",
        "evidence_gaps",
        "cross_specialty_queries",
        "cited_guidelines",
    }


def test_workflow_max_rounds_fuse_preserves_unresolved_conflicts() -> None:
    ct_session = _StubCTSession()
    views = _make_views(has_hrct=True)
    trace, out_dir = run_mdd_workflow(
        case_views=views,
        ablation_mode="usual",
        max_rounds=1,
        save_outputs=False,
        retriever=_StubRetriever(),
        ct_session=ct_session,
        role_configs=_role_configs(),
        role_models={
            "radiology": _specialist_model("radiology"),
            "pulmonology": _specialist_model("pulmonology"),
            "rheumatology": _specialist_model("rheumatology"),
            "chair": _chair_model_for_workflow(
                dispatch_round1=[
                    {
                        "query_id": "Q1",
                        "target_specialty": "radiology",
                        "intent": "verify_conflict",
                        "question": "请核查是否存在小叶中心结节。",
                        "objective_context": "",
                        "source_specialties": ["pulmonology"],
                    }
                ],
                unresolved_on_stop=True,
            ),
        },
    )

    assert out_dir is None
    assert trace.metrics.arbitration_rounds_used == 1
    assert len(trace.decision.unresolved_conflicts) == 1
    assert trace.decision.unresolved_conflicts[0].resolved is False


def test_workflow_last_round_recheck_updates_conflicts_via_evidence_merge() -> None:
    ct_session = _StubCTSession()
    views = _make_views(has_hrct=True)
    trace, _ = run_mdd_workflow(
        case_views=views,
        ablation_mode="usual",
        max_rounds=1,
        save_outputs=False,
        retriever=_StubRetriever(),
        ct_session=ct_session,
        role_configs=_role_configs(),
        role_models={
            "radiology": _specialist_model("radiology"),
            "pulmonology": _specialist_model("pulmonology"),
            "rheumatology": _specialist_model("rheumatology"),
            "chair": _chair_model_for_workflow(
                dispatch_round1=[
                    {
                        "query_id": "Q1",
                        "target_specialty": "radiology",
                        "intent": "verify_conflict",
                        "question": "请核查是否存在小叶中心结节。",
                        "objective_context": "",
                        "source_specialties": ["pulmonology"],
                    }
                ],
                unresolved_on_stop=False,
                conclusion_fact_ids=["R2", "CT11"],
            ),
        },
    )

    assert trace.metrics.arbitration_rounds_used == 1
    assert trace.metrics.ct_probes_pass2 == 1
    assert trace.decision.resolved_conflicts
    assert trace.decision.resolved_conflicts[0].resolved is True
    assert trace.decision.unresolved_conflicts == []
    assert trace.metrics.conflicts_identified == 1
    assert trace.metrics.conflicts_resolved == 1
    assert trace.metrics.conflicts_unresolved == 0
    assert trace.decision.conclusions[0].supporting_fact_ids == ["R2", "CT11"]


@pytest.mark.parametrize("rounds", [0, 2])
def test_workflow_missing_hrct_never_triggers_pass2_and_does_not_hardcode_stage1(rounds: int) -> None:
    views = _make_views(has_hrct=False)
    trace, _ = run_mdd_workflow(
        case_views=views,
        ablation_mode="usual",
        max_rounds=rounds,
        save_outputs=False,
        retriever=_StubRetriever(),
        role_configs=_role_configs(),
        role_models={
            "radiology": _specialist_model("radiology", has_hrct=False),
            "pulmonology": _specialist_model("pulmonology"),
            "rheumatology": _specialist_model("rheumatology"),
            "chair": _chair_model_for_workflow(dispatch_round1=[]),
        },
    )
    assert trace.metrics.arbitration_rounds_used == min(rounds, 1)
    assert trace.metrics.has_hrct is False
    assert trace.raw_ct_observations == []
    assert all(call.label != "radiology:reading_sheet" for call in trace.metrics.llm_calls)
    assert trace.radiology_reading_latest is None
    assert trace.metrics.ct_probes_pass1 == 0
    assert trace.metrics.ct_probes_pass2 == 0
    assert trace.decision.final_stage == 2


def test_workflow_defaults_to_full_and_rejects_invalid_groups_or_protocols():
    from tests.meta_fixtures import models

    args = dict(case_views=_make_views(has_hrct=False), role_models=models(),
                retriever=_StubRetriever(), save_outputs=False)
    trace, _ = run_mdd_workflow(**args)
    assert trace.protocol == trace.decision.protocol == trace.metrics.protocol == PROTOCOL
    assert trace.ablation_mode == trace.decision.ablation_mode == trace.metrics.ablation_mode == "full"
    assert trace.metacognition.reviews and trace.metacognition.states
    assert trace.metrics == trace.decision.metrics
    with pytest.raises(ValueError, match="消融"):
        run_mdd_workflow(**args, ablation_mode="unknown")
    with pytest.raises(ValueError, match="协议"):
        run_mdd_workflow(**args, protocol="unknown")


def test_workflow_propagates_tool_errors_without_swallowing() -> None:
    with pytest.raises(RuntimeError, match="RAGFlow down"):
        run_mdd_workflow(
            case_views=_make_views(has_hrct=True),
            ct_session=_StubCTSession(),
            ablation_mode="usual",
            save_outputs=False,
            retriever=_StubRetriever(error=RuntimeError("RAGFlow down")),
            role_configs=_role_configs(),
            role_models={
                "radiology": FunctionModel(
                    lambda m, i: ModelResponse(
                        parts=[
                            ToolCallPart(
                                tool_name="search_guidelines",
                                args={"query": "ILD", "disease_domains": ["通用ILD"]},
                            )
                        ]
                    )
                ),
                "pulmonology": _specialist_model("pulmonology"),
                "rheumatology": _specialist_model("rheumatology"),
                "chair": _chair_model_for_workflow(dispatch_round1=[]),
            },
        )


def test_workflow_propagates_ct_quant_to_trace() -> None:
    quant = CTQuantRecord(
        obs_id="Q1",
        spacing_mm=(0.88, 0.88, 1.0),
        shape_xyz=(512, 512, 329),
        lung=LungMetrics(
            total_volume_ml=4066.0,
            right_volume_ml=2182.6,
            left_volume_ml=1883.4,
            lower_lobes_volume_ml=994.7,
            lower_lobes_ratio_pct=24.5,
            lobes=[
                LungLobeMetrics(
                    lobe="lung_upper_lobe_right",
                    lobe_zh="右上叶",
                    volume_ml=1380.9,
                    mean_hu=-811.3,
                    low_attenuation_pct=0.13,
                    high_attenuation_pct=10.99,
                    very_high_attenuation_pct=0.5,
                )
            ],
        ),
        vessels=VesselMetrics(
            mpa_diameter_3d_mm=31.8,
            mpa_diameter_2d_mm=33.0,
            aao_diameter_3d_mm=34.7,
            aao_diameter_2d_mm=34.7,
            pa_ao_ratio_3d=0.92,
            pa_ao_ratio_2d=0.95,
            slice_z=197,
            mpa_center_xy=(223.0, 238.0),
            aao_center_xy=(240.0, 290.0),
        ),
        esophagus=EsophagusMetrics(
            upper_mid=EsophagusSegmentMetrics(
                inscribed_median_mm=9.5,
                inscribed_p90_mm=12.0,
                inscribed_max_mm=15.2,
                equiv_max_mm=18.8,
                max_slice_z=210,
                max_center_xy=(250.0, 210.0),
            ),
            lower_third=EsophagusSegmentMetrics(
                inscribed_median_mm=15.2,
                inscribed_p90_mm=20.1,
                inscribed_max_mm=23.0,
                equiv_max_mm=29.0,
                max_slice_z=75,
                max_center_xy=(252.0, 205.0),
            ),
        ),
    )
    trace, _ = run_mdd_workflow(
        case_views=_make_views(has_hrct=True),
        ablation_mode="usual",
        max_rounds=1,
        save_outputs=False,
        retriever=_StubRetriever(),
        ct_session=_StubCTSession(),
        ct_quant_record=quant,
        role_configs=_role_configs(),
        role_models={
            "radiology": _specialist_model("radiology", has_hrct=True),
            "pulmonology": _specialist_model("pulmonology"),
            "rheumatology": _specialist_model("rheumatology"),
            "chair": _chair_model_for_workflow(dispatch_round1=[]),
        },
    )
    assert trace.ct_quant is quant
    assert set(trace.tool_metadata.keys()) == {"ragflow", "ct_reader", "ct_quant"}
    assert "dataset_id" in trace.tool_metadata["ragflow"]
    for role, key in (("ct_reader", "weights_path"), ("ct_quant", "totalseg_python")):
        settings = trace.tool_metadata[role]
        assert key not in settings and "cache_dir" not in settings
        assert len(settings[f"{key}_id"]) == 64
        assert settings["cache_enabled"] is True
    assert trace.radiology_reading_latest is not None
    assert trace.radiology_reading_latest.other_findings.pulmonary_artery.mpa_enlarged == "unassessable"
    assert "31.8 mm" in (trace.radiology_reading_latest.other_findings.pulmonary_artery.mpa_measured_note or "")
    assert "Q1" in trace.radiology_reading_latest.other_findings.pulmonary_artery.supporting_fact_ids


@pytest.mark.parametrize("repeat", [True, False])
def test_workflow_deduplicates_rechecks_and_runs_final_backfill_once(repeat) -> None:
    backfill_calls = 0

    def _counting_radiology_model() -> FunctionModel:
        base = _specialist_model("radiology", has_hrct=True)

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            nonlocal backfill_calls
            final_tool = next(t for t in info.output_tools if t.name == "final_result")
            if "inspiratory_quality" in final_tool.parameters_json_schema["properties"]:
                backfill_calls += 1
                assert "pattern_synthesis" not in final_tool.parameters_json_schema["properties"]
                assert "recheck_qa:" in str(messages)
                assert "未见额外记录。" in str(messages)
            return base.function(messages, info)  # type: ignore[misc]

        return FunctionModel(respond)

    def _two_round_chair() -> FunctionModel:
        round_num = 0

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            nonlocal round_num
            final_tool = next(t for t in info.output_tools if t.name == "final_result")
            schema_str = str(final_tool.parameters_json_schema)
            if "dispatched_queries" in schema_str:
                round_num += 1
                qid = f"Q{round_num}"
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="final_result",
                            args={
                                "consensus_points": ["一致"],
                                "identified_conflicts": [],
                                "auto_resolved_queries": [],
                                "dispatched_queries": [
                                    {
                                        "query_id": qid,
                                        "target_specialty": "radiology",
                                        "intent": "consult",
                                        "question": "请复核胸膜下分布。" if repeat or round_num == 1 else "请复核上叶分布。",
                                        "context_fact_ids": ["S1"],
                                        "source_specialties": ["pulmonology"],
                                    }
                                ],
                                "conflicts": [],
                                "chair_notes": f"第 {round_num} 轮",
                            },
                        )
                    ]
                )
            return _chair_model_for_workflow(dispatch_round1=[]).function(messages, info)  # type: ignore[misc]

        return FunctionModel(respond)

    def _multi_q_rad_model() -> FunctionModel:
        nonlocal backfill_calls
        base = _counting_radiology_model()

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            final_tool = next(t for t in info.output_tools if t.name == "final_result")
            schema_str = str(final_tool.parameters_json_schema)
            if "updated_opinion" in schema_str:
                prompt_text = next(p.content for msg in messages for p in msg.parts if isinstance(p, UserPromptPart))
                query, = json.loads(prompt_text.split("targeted_queries:\n", 1)[1])
                qid = query["query_id"]
                assert qid in {"Q1", "Q2"}
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="final_result",
                            args={
                                "responses": [
                                    {
                                        "query_id": qid,
                                        "target_specialty": "radiology",
                                        "status": "not_recorded",
                                        "answer": "未见额外记录。",
                                        "supporting_fact_ids": ["CT1"],
                                        "cited_chunk_ids": [],
                                    }
                                ],
                                "updated_opinion": {},
                            },
                        )
                    ]
                )
            return base.function(messages, info)  # type: ignore[misc]

        return FunctionModel(respond)

    trace, _ = run_mdd_workflow(
        case_views=_make_views(has_hrct=True),
        ablation_mode="usual",
        max_rounds=2,
        save_outputs=False,
        retriever=_StubRetriever(),
        ct_session=_StubCTSession(),
        role_configs=_role_configs(),
        role_models={
            "radiology": _multi_q_rad_model(),
            "pulmonology": _specialist_model("pulmonology"),
            "rheumatology": _specialist_model("rheumatology"),
            "chair": _two_round_chair(),
        },
    )
    assert trace.metrics.recheck_calls_by_specialty == {"radiology": 1 if repeat else 2}
    assert backfill_calls == 1
    assert trace.metrics.llm_calls[-1].label == "radiology:reading_sheet"
    assert trace.radiology_reading_latest is not None
    assert trace.decision.pattern_choice is None and trace.decision.working_pattern is None
    assert trace.radiology_reading_latest.pattern_synthesis.primary_pattern is None
    assert len(trace.metrics.llm_calls) >= 7
    assert trace.metrics.total_llm_requests >= len(trace.metrics.llm_calls)


def test_workflow_case_input_preserves_registration_number_end_to_end(tmp_path: Path) -> None:
    case_input = case_from_payload(
        make_ild_record_json(
            record_id="03",
            patient_name="测试隐私姓名",
            registration_number="10128866",
        ),
        hrct_dicom_path="/fake/03",
    )
    trace, out_dir = run_mdd_workflow(
        case_input=case_input,
        ablation_mode="usual",
        max_rounds=0,
        output_dir=tmp_path,
        save_outputs=True,
        retriever=_StubRetriever(),
        ct_session=_StubCTSession(),
        role_configs=_role_configs(),
        role_models={
            "radiology": _specialist_model("radiology"),
            "pulmonology": _specialist_model("pulmonology"),
            "rheumatology": _specialist_model("rheumatology"),
            "chair": _chair_model_for_workflow(dispatch_round1=[]),
        },
    )
    assert trace.case_id == "10128866"
    assert out_dir is not None
    assert out_dir.name == f"10128866_{trace.timestamp}_usual_{trace.run_id}"
    html_file = out_dir / f"{out_dir.name}.html"
    assert html_file.is_file()
    html_text = html_file.read_text(encoding="utf-8")
    md_text = (out_dir / f"{out_dir.name}.md").read_text(encoding="utf-8")
    dec_text = (out_dir / f"{out_dir.name}_decision.json").read_text(encoding="utf-8")
    trace_text = (out_dir / f"{out_dir.name}_trace.json").read_text(encoding="utf-8")

    assert "<title>ILD-MDD 会诊产物报告 · 10128866</title>" in html_text
    assert "<strong>病例编号：</strong>10128866" in html_text
    assert "研究标识：" not in html_text
    assert "**病例编号**：10128866" in md_text
    assert '"case_id": "10128866"' in dec_text
    assert '"case_id": "10128866"' in trace_text
    for text in (html_text, md_text, dec_text, trace_text):
        assert "测试隐私姓名" not in text


def test_resume_completed_parallel_reviews_and_ct_followup(tmp_path):
    from pydantic_ai.exceptions import ModelAPIError

    def run(*, interrupt):
        chair = _chair_model_for_workflow(dispatch_round1=[
            dict(query_id="Q1", target_specialty="radiology", intent="verify_conflict",
                 question="请核实小叶中心结节。", context_fact_ids=["S1"], source_specialties=["pulmonology"])
        ])

        def respond(messages, info):
            if interrupt and "final_stage" in info.output_tools[0].parameters_json_schema["properties"]:
                raise ModelAPIError("test", "test failure")
            return chair.function(messages, info)

        with checkpoint_calls(tmp_path, mode="usual"):
            return run_mdd_workflow(
                ablation_mode="usual",
                case_views=_make_views(has_hrct=True),
                ct_session=_StubCTSession(),
                retriever=_StubRetriever(),
                role_configs=_role_configs(),
                save_outputs=False,
                role_models={
                    "radiology": _specialist_model("radiology"),
                    "pulmonology": _specialist_model("pulmonology"),
                    "rheumatology": _specialist_model("rheumatology"),
                    "chair": FunctionModel(respond),
                },
            )[0]

    with pytest.raises(ModelAPIError, match="test failure"):
        run(interrupt=True)
    for path in tmp_path.glob("*.json"):
        assert "/fake/03" not in path.read_text()
    trace = run(interrupt=False)
    assert [c.label for c in trace.metrics.llm_calls if not c.restored] == ["chair:meta_final", "radiology:reading_sheet"]
    assert trace.metrics.ct_probes_pass2 == 1
    assert [o.obs_id for o in trace.raw_ct_observations] == [
        f"CT{i}" for i in range(1, 12)
    ]
    assert trace.latest_opinions["radiology"].clinical_summary == trace.initial_opinions["radiology"].clinical_summary
    assert trace.latest_opinions["radiology"].objective_findings[-1].supporting_fact_ids == ["CT11"]


@pytest.mark.parametrize("mode", tuple(GROUPS))
def test_confirmed_phenotype_survives_unknown_etiology(mode, tmp_path):
    from schemas.mdd_decision import MDDTrace
    from tests.meta_fixtures import models

    def respond(result, payload, messages, info):
        schema = info.output_tools[0].parameters_json_schema
        props = schema["properties"]
        evidence = {
            "established_phenotype": {
                "diagnosis": "纤维化性间质性肺疾病",
                "rationale": "网状影伴牵拉性支气管扩张。",
                "supporting_fact_ids": ["CT1"],
                "supporting_specialties": ["radiology"],
            },
            "pattern_choice": "P1",
            "pattern_order": ["P1"],
            "pattern_fact_ids": ["CT1"],
            "pattern_reason": "原观察与所选候选相容。",
            "etiology_limitation": "尚未找到能区分主要病因的资料。",
            "true_gaps": [
                {"item": name, "reason_needed": "影响鉴别。"}
                for name in ("核实既往暴露", "当前不可行的检查")
            ],
        }
        if "established_phenotype" in props:
            assert "established_phenotype" in schema["required"]
            assert "working_pattern" not in props and "pattern_choice" in props
            assert "working_diagnosis" in props and "working_diagnosis" not in schema["required"]
            result.update(evidence)
        elif "reviewed_stage" in props:
            result.update(synthesis=evidence, action_items=["核实既往暴露"])
        elif "final_stage" in props or "reopen" in props:
            assert payload["merged_evidence"]["established_phenotype"]["supporting_fact_ids"] == ["CT1"]
            result["recommended_workups"] = [
                dict(item="核实既往暴露", priority="essential", purpose="鉴别病因。",
                     expected_impact="明确病因。", feasibility_note="核对原始资料。")
            ]
        return result

    specialists = models(respond, has_hrct=True)
    specialists["radiology"] = _specialist_model("radiology", patterns=("可能UIP型",))
    trace, folder = run_mdd_workflow(
        case_views=_make_views(has_hrct=True),
        ct_session=_StubCTSession(),
        ablation_mode=mode,
        retriever=_StubRetriever(),
        role_configs=_role_configs(),
        output_dir=tmp_path,
        save_outputs=True,
        role_models=specialists,
    )
    saved = MDDTrace.model_validate_json(next(folder.glob("*_trace.json")).read_bytes())
    decision = saved.decision
    assert decision.final_stage == 1 and decision.treatment_guidance is None
    assert decision.working_pattern == "可能UIP型"
    assert decision.conclusions == [trace.merged_evidence.established_phenotype]
    assert decision.conclusions[0].priority == "phenotype"
    assert decision.conclusions[0].supporting_fact_ids == ["CT1"]
    assert [w.item for w in decision.recommended_workups] == ["核实既往暴露"]
    md = next(folder.glob("*.md")).read_text()
    assert md.count("纤维化性间质性肺疾病。影像呈可能UIP型。病因尚未明确。") == 1
    assert "当前不可行的检查" not in md and "Stage" not in md
    for role, op in trace.latest_opinions.items():
        if role == "radiology":
            assert md.count(op.objective_findings[0].finding) == 1 and op.clinical_summary not in md
        else:
            assert md.count(op.clinical_summary) == 1
    assert "已确认的肺部病变" in (folder / f"{folder.name}.html").read_text()


def test_last_round_returns_only_verified_targets_to_dependent_specialist():
    def radiology(messages, info):
        props = info.output_tools[0].parameters_json_schema["properties"]
        if "updated_opinion" in props:
            assert "Q1.2" in str(messages)
            return ModelResponse(parts=[ToolCallPart("final_result", {
                "responses": [
                    dict(query_id="Q1", target_specialty="radiology", status="excluded",
                         answer="未见该征象。", supporting_fact_ids=["CT1"]),
                    dict(query_id="Q1.2", target_specialty="radiology", status="limited_by_exam",
                         answer="呼气相无法核实。"),
                ],
            })])
        return _specialist_model("radiology").function(messages, info)

    def clinical(messages, info):
        if "updated_opinion" in info.output_tools[0].parameters_json_schema["properties"]:
            text = str(messages)
            assert "未见该征象" in text and "CT1" in text and "呼气相无法核实" not in text
            return ModelResponse(parts=[ToolCallPart("final_result", {
                "responses": [dict(query_id="Q1.rheumatology", target_specialty="rheumatology",
                                   status="confirmed", answer="撤回相关推断。", supporting_fact_ids=["R2"])],
                "updated_opinion": dict(clinical_summary="撤回依赖该征象的推断。", differential_diagnoses=[],
                                        cross_specialty_queries=[]),
            })])
        return _specialist_model("rheumatology").function(messages, info)

    trace, _ = run_mdd_workflow(
        case_views=_make_views(), ablation_mode="usual", max_rounds=1, save_outputs=False,
        retriever=_StubRetriever(), ct_session=_StubCTSession(), role_configs=_role_configs(),
        role_models={
            "radiology": FunctionModel(radiology), "rheumatology": FunctionModel(clinical),
            "pulmonology": _specialist_model("pulmonology"),
            "chair": _chair_model_for_workflow(dispatch_round1=[
                dict(query_id="Q1", target_specialty="radiology", question="原观察有无该征象？",
                     additional_questions=["呼气相是否支持？"], reassess_by=["rheumatology"])
            ]),
        },
    )
    assert trace.metrics.recheck_calls_by_specialty == {"radiology": 1, "rheumatology": 1}
    assert [r.status for r in trace.arbitration_rounds[0].responses] == [
        "excluded", "limited_by_exam", "confirmed",
    ]
    assert "撤回" in trace.latest_opinions["rheumatology"].clinical_summary
    assert "撤回" not in trace.initial_opinions["rheumatology"].clinical_summary


@pytest.mark.parametrize("include_available", [False, True])
def test_partial_ct_catalog_answers_only_missing_requests_directly(include_available, tmp_path):
    from tools.ct_input import DicomSeriesInfo, SeriesParameters

    session = _StubCTSession()
    session._series = DicomSeriesInfo(
        **session.series_info.model_dump(),
        parameters=SeriesParameters(
            uid="1.2.3.9", number="9", manufacturer="GE", model="CT", plane="轴位",
            frames=400, thickness_mm=1.0, pixel_spacing_mm=(0.7, 0.7), spacing_tag_mm=1.0,
            spacing_mm=1.0, spacing_source="位置", kernel="LUNG", kernel_type="肺核",
            window_center=-600, window_width=1500, acquisition="吸气、仰卧",
        ),
    )
    queries = [
        dict(query_id="EXP", target_specialty="radiology", question="调阅呼气相核实空气潴留。",
             required_ct_view="呼气相"),
        dict(query_id="PRONE", target_specialty="radiology", question="调阅俯卧位核实背侧影。",
             required_ct_view="俯卧位"),
    ]
    if include_available:
        queries.insert(1, dict(query_id="Q1", target_specialty="radiology", intent="verify_conflict",
                               question="核查吸气相小叶中心结节。", required_ct_view="吸气相"))

    calls = []
    def radiology(messages, info):
        props = info.output_tools[0].parameters_json_schema["properties"]
        if "updated_opinion" in props:
            assert include_available and "调阅呼气相核实" not in str(messages)
            calls.append("recheck")
        if "inspiratory_quality" in props:
            calls.append("sheet")
        return _specialist_model("radiology").function(messages, info)

    chair_model = _chair_model_for_workflow(dispatch_round1=queries)

    def chair(messages, info):
        assert "呼气相（本次未提供）" in str(messages)
        return chair_model.function(messages, info)

    trace, out_dir = run_mdd_workflow(
        case_views=_make_views(), ablation_mode="usual", max_rounds=2, save_outputs=True, output_dir=tmp_path,
        retriever=_StubRetriever(), ct_session=session, role_configs=_role_configs(),
        role_models={
            "radiology": FunctionModel(radiology), "rheumatology": _specialist_model("rheumatology"),
            "pulmonology": _specialist_model("pulmonology"),
            "chair": FunctionModel(chair),
        },
    )
    html = (out_dir / f"{out_dir.name}.html").read_text()
    assert "呼气相（本次未提供）" in html and "俯卧位（本次未提供）" in html
    answers = trace.arbitration_rounds[0].responses
    assert [a.query_id for a in answers] == [q["query_id"] for q in queries]
    for response, target in [(answers[0], "呼气相"), (answers[-1], "俯卧位")]:
        assert response.status == "limited_by_exam" and not response.supporting_fact_ids
        assert f"本次未提供{target}序列" in response.answer
    assert trace.metrics.ct_probes_pass1 == 9
    assert trace.metrics.ct_probes_pass2 == int(include_available)
    assert calls.count("sheet") == 1 and calls[-1] == "sheet"
    assert trace.metrics.recheck_calls_by_specialty.get("radiology", 0) == int(include_available)
    scan = trace.radiology_reading_latest.scan_info
    assert scan.expiratory_phase == scan.prone_scan == "not_provided"
    assert scan.inspiratory_phase == scan.supine_scan == "reviewed"
    if include_available:
        assert answers[1].supporting_fact_ids == ["CT11"]
    else:
        assert len(trace.arbitration_rounds) == 2
        assert not trace.arbitration_rounds[-1].dispatched_queries
        assert trace.latest_opinions["radiology"] == trace.initial_opinions["radiology"]


@pytest.mark.parametrize("failure", ["open_ct_session", "run_ct_quant"])
def test_ct_preparation_failure_precedes_specialist_calls(monkeypatch, failure):
    import mdd_orchestrator.workflow as workflow
    from tests.meta_fixtures import models

    started, closed = [], []
    session = _StubCTSession()
    session.close = lambda: closed.append(True)

    def fail(*args, **kwargs):
        raise ValueError("影像准备失败")

    monkeypatch.setattr(workflow, "open_ct_session", lambda *args, **kwargs: session)
    monkeypatch.setattr(workflow, failure, fail)
    for role in ("pulmonology", "rheumatology", "radiology"):
        monkeypatch.setattr(workflow, f"run_{role}_review", lambda *a, **kw: started.append(True))
    with pytest.raises(ValueError, match="影像准备失败"):
        run_mdd_workflow(
            case_views=_make_views(), retriever=_StubRetriever(), save_outputs=False,
            role_configs=_role_configs(), role_models=models(has_hrct=True),
        )
    assert not started
    assert closed == ([True] if failure == "run_ct_quant" else [])


def test_paired_workflow_rejects_changed_inputs_or_budget():
    from uuid import uuid4
    from mdd_orchestrator.workflow import PairedRun
    from tests.meta_fixtures import models

    views = _make_views(has_hrct=False)
    with PairedRun(uuid4().hex) as paired:
        kwargs = dict(
            paired=paired, case_views=views, max_rounds=1, max_ct_probes=1, save_outputs=False,
            retriever=_StubRetriever(), role_configs=_role_configs(), role_models=models(),
        )
        run_mdd_workflow(**kwargs, ablation_mode="usual")
        shared, _ = run_mdd_workflow(**kwargs, ablation_mode="feedback")
        assert any(c.shared_from == "usual" for c in shared.metrics.llm_calls)
        altered = {**kwargs["role_configs"], "independent": LLMParams(model="different")}
        for change in ({"case_views": _make_views()}, {"max_rounds": 2}, {"max_ct_probes": 2}, {"role_configs": altered}):
            with pytest.raises(ValueError, match="同一配对"):
                run_mdd_workflow(**{**kwargs, **change}, ablation_mode="full")


@pytest.mark.parametrize("order", [tuple(GROUPS), tuple(reversed(GROUPS))])
def test_paired_all_arms_share_only_equivalent_work_and_restore_without_resampling(tmp_path, order):
    from uuid import uuid4
    from mdd_orchestrator.workflow import PairedRun
    from mdd_orchestrator.reporter import read_published_trace
    from tests.meta_fixtures import models

    pair_id = uuid4().hex
    journal = tmp_path / "calls"
    inputs = dict(
        case_views=_make_views(has_hrct=False), max_rounds=1,
        retriever=_StubRetriever(), role_configs=_role_configs(), role_models=models(),
    )
    traces = {}
    for restore in (False, True):
        with PairedRun(pair_id) as paired:
            for mode in order:
                with checkpoint_calls(journal, mode=mode, shared_labels=SHARED_CALLS):
                    trace, folder = run_mdd_workflow(
                        **inputs, paired=paired, ablation_mode=mode,
                        output_dir=tmp_path / "results", save_outputs=not restore,
                    )
                if restore:
                    assert trace.metrics.new_llm_requests == 0
                    assert trace.decision.model_dump(exclude={"metrics"}) == traces[mode].decision.model_dump(exclude={"metrics"})
                    continue
                assert read_published_trace(folder, trace.case_id, mode) == trace
                assert trace.run_id == paired.run_id(mode)
                calls = trace.metrics.llm_calls
                assert all(not call.shared_from for call in calls if call.label not in SHARED_CALLS)
                assert sum(call.label == "chair:meta_final" for call in calls) == 1
                assert GROUPS[mode].feedback == any(call.label == "independent:review:1" for call in calls)
                assert GROUPS[mode].usual == any(call.label == "chair:evidence_merge" for call in calls)
                assert ("independent" in trace.llm_metadata) == GROUPS[mode].feedback
                traces[mode] = trace
    assert len({t.run_id for t in traces.values()}) == len(GROUPS)
    for t in traces.values():
        assert t.initial_opinions == traces["usual"].initial_opinions
        if t.ablation_mode != "usual":
            assert t.metacognition.states == traces["base"].metacognition.states
        assert bool(t.metacognition.reviews) == GROUPS[t.ablation_mode].feedback


def test_ct_trace_export_removes_local_paths_without_changing_runtime_config():
    from mdd_orchestrator.workflow import _trace_ct_settings

    local = {"cache_dir": None, "weights_path": "/private/demo/model", "precision": "standard"}
    public = _trace_ct_settings(local)
    assert "private" not in str(public)
    assert public["cache_enabled"] is False
    assert public["precision"] == local["precision"]
    assert local["weights_path"] == "/private/demo/model"
    assert public == _trace_ct_settings(local)
    assert public["weights_path_id"] != _trace_ct_settings({**local, "weights_path": "/other"})["weights_path_id"]
