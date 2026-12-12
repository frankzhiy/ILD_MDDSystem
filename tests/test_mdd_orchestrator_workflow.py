"""mdd_orchestrator/workflow.py：六节点确定性状态机、多轮仲裁、熔断与异常透传测试。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from pydantic_ai.messages import (
    ModelMessage,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel

from configs.llm_config import LLMParams
from intake.project import build_case_views
from mdd_orchestrator.workflow import run_mdd_workflow
from schemas.case_views import CaseInput, CaseViews
from schemas.mdd_state import AblationMode
from tests.factories import make_intake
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
    intake = make_intake("03")
    return build_case_views(
        CaseInput(
            case_id="03",
            raw_text="大病历原文",
            hrct_dicom_path="/fake/03" if has_hrct else None,
        ),
        intake,
    )


def _opinion_args(
    specialty: str,
    summary: str,
    *,
    fact_ids: list[str] | None = None,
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
        "clinical_summary": summary,
        "reasoning_chain": chain,
        "differential_diagnoses": [],
        "evidence_gaps": [],
        "cross_specialty_queries": [],
        "cited_guidelines": [],
    }


def _role_configs() -> dict[str, LLMParams]:
    return {
        "radiology": LLMParams(max_steps=6),
        "pulmonology": LLMParams(max_steps=6),
        "rheumatology": LLMParams(max_steps=6),
        "pathology": LLMParams(max_steps=6),
        "chair": LLMParams(max_steps=6),
        "reporter": LLMParams(temperature=0.2),
    }


def _chair_model_for_workflow(
    *,
    dispatch_round1: list[dict[str, Any]],
    unresolved_on_stop: bool = False,
    conclusion_fact_ids: list[str] | None = None,
) -> FunctionModel:
    arb_calls = 0

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal arb_calls
        tool_names = {t.name for t in info.function_tools}
        # baseline_gating 和 arbitration 挂载了 search_guidelines；evidence_merge 无工具
        if "search_guidelines" not in tool_names:
            merged_conflicts = (
                [
                    {
                        "topic": "影像气道受累征象",
                        "involved_specialties": ["radiology", "pulmonology"],
                        "summary": (
                            "影像与呼吸仍存在不同解读"
                            if unresolved_on_stop
                            else "影像 Pass 2 已排除小叶中心结节"
                        ),
                        "resolved": not unresolved_on_stop,
                        "resolution_note": (
                            "已达讨论轮次上限保留分歧"
                            if unresolved_on_stop
                            else "已由 CT2 核实排除"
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
                            "resolved_false_gaps": [
                                {
                                    "original_specialty": "pulmonology",
                                    "item": "自身抗体谱",
                                    "resolved_by_specialty": "rheumatology",
                                    "evidence_summary": "抗 EJ 阳性、抗 SSA/Ro52kD 阳性",
                                }
                            ],
                            "pending_gaps": [],
                            "true_gaps": [],
                            "confirmed_key_findings": ["抗 EJ 阳性", "胸膜下网格"],
                            "updated_conflicts": merged_conflicts,
                        },
                    )
                ]
            )

        # 区分 arbitration 与 baseline_gating（通过 final_result schema 中是否有 final_stage）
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
                                    "support_strength": "strong",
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
                                    "topic": "影像气道受累征象",
                                    "involved_specialties": ["radiology", "pulmonology"],
                                    "summary": (
                                        "影像与呼吸仍存在不同解读"
                                        if unresolved_on_stop
                                        else "影像 Pass 2 已排除小叶中心结节"
                                    ),
                                    "resolved": not unresolved_on_stop,
                                    "resolution_note": (
                                        "已达讨论轮次上限保留分歧"
                                        if unresolved_on_stop
                                        else "已由 CT2 核实排除"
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


def _specialist_model(specialty: str, *, has_hrct: bool = True) -> FunctionModel:
    default_facts = {
        "radiology": ["CT1"] if has_hrct else [],
        "pulmonology": ["P1"],
        "rheumatology": ["R2"],
    }.get(specialty, [])

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        final_tool = next(t for t in info.output_tools if t.name == "final_result")
        is_recheck = "updated_opinion" in str(final_tool.parameters_json_schema)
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
                                args={"question": "Any centrilobular nodules or subpleural sparing?"},
                            )
                        ]
                    )
            recheck_facts = ["CT2"] if specialty == "radiology" else default_facts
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
                            "updated_opinion": _opinion_args(
                                specialty,
                                f"{specialty} 复核更新结论",
                                fact_ids=recheck_facts,
                            ),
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
                        f"{specialty} 初评结论",
                        fact_ids=default_facts,
                    ),
                )
            ]
        )

    return FunctionModel(respond)


def _reporter_model() -> FunctionModel:
    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del messages, info
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="final_result",
                    args={
                        "opening_overview": "本次多学科会诊结合临床与影像资料完成系统评估。",
                        "synthesis_lead": "会诊综合意见明确初步方向并制定针对性检查建议。",
                        "conclusion_narratives": ["抗 EJ 阳性与雷诺现象支持抗合成酶综合征相关 ILD。"],
                        "specialty_narratives": {
                            "radiology": "影像科结合肺实质分布给出评估。",
                            "pulmonology": "呼吸科结合肺功能弥散受限给出评估。",
                            "rheumatology": "风湿免疫科结合自身抗体结果给出评估。",
                        },
                        "workup_narratives": ["完善肌酶谱检查以评估肌炎活动度并辅助分类。"],
                        "guideline_summaries": [],
                    },
                )
            ]
        )

    return FunctionModel(respond)


def test_workflow_happy_path_pass2_merge_gating_and_outputs(tmp_path: Path) -> None:
    ct_session = _StubCTSession()
    views = _make_views(has_hrct=True)
    trace, out_dir = run_mdd_workflow(
        case_views=views,
        ablation_mode="A",
        max_rounds=2,
        output_dir=tmp_path,
        save_outputs=True,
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
                        "question": "请核查是否存在小叶中心结节或胸膜下保留区。",
                        "objective_context": "弥散显著减低。",
                        "source_specialties": ["pulmonology"],
                    }
                ]
            ),
            "reporter": _reporter_model(),
        },
    )

    assert out_dir is not None
    assert (out_dir / "decision.json").is_file()
    assert (out_dir / "report.md").is_file()
    assert (out_dir / "trace.json").is_file()
    assert (out_dir / "report.html").is_file()
    for filename in ("report.md", "report.html"):
        assert "视觉原始输入" in (out_dir / filename).read_text(encoding="utf-8")

    assert trace.metrics.active_specialties == ["radiology", "pulmonology", "rheumatology"]
    assert "pathology" not in trace.initial_opinions
    assert trace.metrics.arbitration_rounds_used == 2
    assert trace.metrics.recheck_calls_by_specialty == {"radiology": 1}
    assert trace.metrics.ct_probes_pass1 == 0
    assert trace.metrics.ct_probes_pass2 == 1
    assert [r.obs_id for r in trace.raw_ct_observations] == ["CT1", "CT2"]
    assert trace.decision.final_stage == 2
    assert len(trace.decision.resolved_false_gaps) == 1


def test_workflow_max_rounds_fuse_preserves_unresolved_conflicts() -> None:
    ct_session = _StubCTSession()
    views = _make_views(has_hrct=True)
    trace, out_dir = run_mdd_workflow(
        case_views=views,
        ablation_mode="A",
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
                        "question": "请核查是否存在小叶中心结节。",
                        "objective_context": "",
                        "source_specialties": ["pulmonology"],
                    }
                ],
                unresolved_on_stop=True,
            ),
            "reporter": _reporter_model(),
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
        ablation_mode="A",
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
                        "question": "请核查是否存在小叶中心结节。",
                        "objective_context": "",
                        "source_specialties": ["pulmonology"],
                    }
                ],
                unresolved_on_stop=False,
                conclusion_fact_ids=["R2", "CT2"],
            ),
            "reporter": _reporter_model(),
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
    assert trace.decision.conclusions[0].supporting_fact_ids == ["R2", "CT2"]


def test_workflow_missing_hrct_never_triggers_pass2_and_does_not_hardcode_stage1() -> None:
    views = _make_views(has_hrct=False)
    trace, _ = run_mdd_workflow(
        case_views=views,
        ablation_mode="A",
        max_rounds=2,
        save_outputs=False,
        retriever=_StubRetriever(),
        role_configs=_role_configs(),
        role_models={
            "radiology": _specialist_model("radiology", has_hrct=False),
            "pulmonology": _specialist_model("pulmonology"),
            "rheumatology": _specialist_model("rheumatology"),
            "chair": _chair_model_for_workflow(dispatch_round1=[]),
            "reporter": _reporter_model(),
        },
    )
    assert trace.metrics.has_hrct is False
    assert trace.raw_ct_observations == []
    assert trace.metrics.ct_probes_pass2 == 0
    assert trace.decision.final_stage == 2


@pytest.mark.parametrize("mode", ["A+B", "A+C", "A+B+C"])
def test_unimplemented_ablation_modes_raise_not_implemented(mode: AblationMode) -> None:
    with pytest.raises(NotImplementedError, match="尚未实现"):
        run_mdd_workflow(
            case_views=_make_views(has_hrct=False),
            ablation_mode=mode,
            save_outputs=False,
            retriever=_StubRetriever(),
        )


def test_workflow_propagates_tool_errors_without_swallowing() -> None:
    with pytest.raises(RuntimeError, match="RAGFlow down"):
        run_mdd_workflow(
            case_views=_make_views(has_hrct=False),
            ablation_mode="A",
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
                "reporter": _reporter_model(),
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
                    emphysema_pct=0.13,
                    high_attenuation_pct=10.99,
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
        ablation_mode="A",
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
            "reporter": _reporter_model(),
        },
    )
    assert trace.ct_quant is quant
