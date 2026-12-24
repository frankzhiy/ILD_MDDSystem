"""同稿复审只在一个研究分支内生效。"""

import json
from uuid import uuid4

import pytest
from pydantic import ValidationError
from pydantic_ai import ModelRetry
from pydantic_ai.messages import ModelResponse, ToolCallPart
from pydantic_ai.models.function import FunctionModel

from llm.checkpoint import checkpoint_calls
from mdd_orchestrator.decision_review import (
    audit_review, draft_items, for_chair, source_items, verify_check,
)
from mdd_orchestrator.html_renderer import _render_deliberation
from mdd_orchestrator.workflow import PairedRun, REVIEW_PRIVATE_CALLS, run_mdd_workflow
from schemas.decision_review import Answer, AttributionCheck, ReviewInput, UpdateCheck
from schemas.mdd_decision import MDDTrace
from schemas.mdd_state import GatingDecision
from schemas.specialist_opinion import ObjectiveFinding
from tests.test_mdd_orchestrator_workflow import (
    _ablation_models, _make_views, _role_configs, _StubRetriever,
)
from tests.test_team_deliberation import board


def point(key, ref):
    return dict(target=key, sources=[ref], status="supported", proposition="本次推断对象",
                appraisal="被引用的是支持方向", test="还需要核实另一项依据")


def initial():
    return GatingDecision(
        final_stage=2, stage_rationale="尚有竞争解释。",
        conclusions=[dict(diagnosis="甲病", support_strength="moderate", rationale="当前可作初步判断",
                          supporting_fact_ids=["F1"], supporting_specialties=["pulmonology"], priority="primary")],
        recommended_workups=[dict(item="核实记录", purpose="区分", priority="essential",
                                   expected_impact="仍有可能修订", feasibility_note="及时完成")],
    )


def test_distinguishes_candidates_from_authorized_views_and_preserves_pending():
    s = board()
    s.latest_opinions["pulmonology"].objective_findings = [
        ObjectiveFinding(dimension="一次结果", finding="不应出现", supporting_fact_ids=["L3"]),
        ObjectiveFinding(dimension="已回报项目", finding="确实存在", supporting_fact_ids=["F1"]),
    ]
    data = source_items(s, "B")
    assert "不应出现" not in str(data) and "确实存在" in str(data)
    assert "是否可见该征象" not in str(data)
    assert "limited_by_exam" in data["answer1.radiology.1"]
    assert "latest.pulmonology.d1" in data
    d = draft_items(initial())
    for target, src in [("W1", "latest.pulmonology"), ("J", "initial.pulmonology"),
                        ("D1", "latest.pathology.d1"), ("D1", "W1")]:
        with pytest.raises(ModelRetry):
            verify_check(AttributionCheck(points=[point(target, src)], limits="仅核对"), d, data)
    for target, src in [("W2", "J"), ("W1", "W1"), ("J", "D2")]:
        with pytest.raises(ModelRetry):
            verify_check(UpdateCheck(points=[point(target, src)], limits="仅核对"), d, data)


def test_review_cannot_mix_disabled_advice_or_skip_challenges():
    s = board()
    s.ablation_mode = "A+C"
    review = ReviewInput(draft=initial(), update=UpdateCheck(
        points=[point("W1", "D1")], limits="仅检查原有计划"))
    assert for_chair(s, review)["review_sources"]["D1"] == draft_items(review.draft)["D1"]
    answer = Answer(point="C1", outcome="retain", reason="原计划可保留")
    for wrong in ([], [answer, answer], [answer.model_copy(update={"point": "B1"})]):
        with pytest.raises(ModelRetry):
            audit_review(s, review, wrong)
    s.ablation_mode = "A"
    with pytest.raises(ValueError):
        for_chair(s, review)


@pytest.mark.parametrize("order", [("A+B+C", "A", "A+C", "A+B"), ("A", "A+B", "A+C", "A+B+C")])
def test_same_draft_and_isolated_checks_across_branch_order(order, tmp_path):
    models = _ablation_models()
    original = models["chair"].function
    checks, seen = [], []

    def respond(messages, info):
        payload = json.loads(next(p.content for m in messages for p in m.parts if p.part_kind == "user-prompt"))
        if "draft" in payload:
            assert not any(k in payload for k in ("review_points", "answers", "review_sources"))
            role = "C" if "UpdatePoint" in info.output_tools[0].parameters_json_schema["$defs"] else "B"
            checks.append(role)
            return ModelResponse(parts=[ToolCallPart("final_result", {
                "points": [point("J", "latest.pulmonology")], "limits": "没有更多材料",
            })])
        base = original(messages, info)
        if "preliminary" in payload:
            seen.append(sorted(payload["review_points"]))
            data = base.parts[0].args_as_dict()
            data["answers"] = [dict(point=k, outcome="revise", reason="依据已重新核实") for k in seen[-1]]
            data["stage_rationale"] = "终判内容。"
            return ModelResponse(parts=[ToolCallPart("final_result", data)])
        return base

    models["chair"] = models["independent"] = FunctionModel(respond)
    inputs = dict(case_views=_make_views(has_hrct=False), max_rounds=1, save_outputs=False,
                  retriever=_StubRetriever(), role_configs=_role_configs(), role_models=models)
    traces = {}
    with PairedRun(uuid4().hex) as pair:
        for arm in order:
            with checkpoint_calls(tmp_path, mode=arm, private_labels=REVIEW_PRIVATE_CALLS):
                t, _ = run_mdd_workflow(**inputs, paired=pair, ablation_mode=arm, review_draft=True)
            traces[arm] = t
            assert t.protocol == "deliberation-8" and not t.integration and not t.revision
            assert seen[-1] == [key+"1" for key in "BC" if key in arm]
            assert "终判内容" in t.decision.stage_rationale
            assert "终判内容" not in t.decision_review.draft.stage_rationale
            assert "共同初稿" in _render_deliberation(t)
            assert MDDTrace.model_validate_json(t.model_dump_json()).decision_review == t.decision_review
            assert all(not c.shared_from for c in t.metrics.llm_calls if c.label in REVIEW_PRIVATE_CALLS)
        with pytest.raises(ValueError):
            run_mdd_workflow(**inputs, paired=pair, ablation_mode="A", review_draft=False)
    assert sorted(checks) == ["B", "C"]
    assert all(t.decision_review.draft == traces["A"].decision_review.draft for t in traces.values())
    joint = traces["A+B+C"].decision_review
    assert joint.attribution == traces["A+B"].decision_review.attribution
    assert joint.update == traces["A+C"].decision_review.update
    invalid = traces["A"].model_dump()
    invalid["decision_review"] = joint.model_dump()
    with pytest.raises(ValidationError):
        MDDTrace.model_validate(invalid)
