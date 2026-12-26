"""分歧的历史题目保留在科研记录中，临床交班采用已核实的更正。"""
import pytest

from mdd_orchestrator.chair import _align_and_validate_conflicts
from mdd_orchestrator.html_renderer import render_clinical_html, render_mdd_html
from schemas.mdd_decision import MDDDecision, MDDTrace
from schemas.mdd_state import ConflictRecord
from tests.admission_fixtures import assessment
from tests.test_mdd_orchestrator_workflow import _StubCTSession
from tests.test_meta_final import _therapy
from tests.test_metacognition import run


ORIGINAL = "双上肺网格影的病因"
CORRECTED = "双下肺网格影的病因"


@pytest.mark.parametrize("mode", ["usual", "full"])
def test_corrected_conflict_survives_next_synthesis_and_readback(mode):
    initial = dict(conflict_id="C1", topic=ORIGINAL, is_core=True, resolved=False,
                   summary="网格影的病因存在分歧。", current_impact="双上肺病变病因待定。")
    later = initial | dict(is_core=False, summary="影像署名明确为双下肺，病因仍有分歧。",
                           current_impact="尚不能明确双下肺病变的病因。")
    corrected = later | dict(current_topic=CORRECTED)

    def hook(result, data, messages, info):
        if "dispatched_queries" in result:
            first = data["next_round"] == 1
            result["conflicts"] = [initial if first else corrected]
            if first:
                result["dispatched_queries"] = [dict(
                    query_id="Q1", target_specialty="radiology", question="有无小叶中心结节？")]
        elif "established_phenotype" in result:
            result["updated_conflicts"] = [later]
        elif "reviewed_stage" in result:
            version = data["version"]
            conflict = (initial, corrected, later)[version - 1]
            result["synthesis"]["updated_conflicts"] = [conflict]
            if version == 3:
                result["limits"].append("病变分布仍不足以判断病因。")
        elif "selected" in result and data["state"]["version"] < 3:
            reason = "据署名更正病变部位" if data["state"]["version"] == 1 else "说明分布对归因的限制"
            result.update(revision=reason, stop_reason="")
        return result

    trace = run(mode, hook, ct=_StubCTSession())
    saved = MDDTrace.model_validate_json(trace.model_dump_json())
    if mode == "usual":
        history = [r.conflicts[0] for r in saved.arbitration_rounds] + saved.conflicts
    else:
        history = [s.synthesis.updated_conflicts[0] for s in saved.metacognition.states]
    assert all((c.conflict_id, c.topic, c.is_core) == ("C1", ORIGINAL, True) for c in history)
    assert [c.clinical_topic for c in history] == [ORIGINAL, CORRECTED, CORRECTED]
    assert saved.decision.unresolved_conflicts == [history[-1]]
    for text in (saved.decision.narrative_report_md, render_clinical_html(saved)):
        assert CORRECTED in text and later["current_impact"] in text and "双上肺" not in text
    research = render_mdd_html(saved)
    assert ORIGINAL in research and CORRECTED in research

    # 更正部位并未消解核心分歧，即使提交了完整的主要诊断证明也不能进入第三阶段。
    primary = dict(diagnosis="合成病因", priority="primary", rationale="合成依据。",
                   supporting_fact_ids=["S1"], supporting_specialties=["pulmonology"])
    therapy = _therapy() | dict(medications=[], withholding_reason="核实安全条件后再评估。")
    draft = saved.decision.model_dump()
    draft.update(final_stage=3, admission=assessment("合成病因", "S1"),
                 conclusions=[primary], treatment_guidance=therapy)
    with pytest.raises(ValueError, match="未解核心分歧"):
        MDDDecision.model_validate(draft)


def test_explicit_correction_back_to_original_topic():
    old = ConflictRecord(conflict_id="C1", topic=ORIGINAL, current_topic=CORRECTED,
                         summary="部位待复核。", current_impact="双下肺病变归因未明。", is_core=True, resolved=False)
    update = old.model_copy(update={"current_topic": ORIGINAL, "summary": "复核原图后确认原部位。", "current_impact": ""})
    restored, = _align_and_validate_conflicts([old], [update], set())
    assert restored.clinical_topic == ORIGINAL and not restored.current_impact
    assert old.clinical_topic == CORRECTED and old.current_impact
