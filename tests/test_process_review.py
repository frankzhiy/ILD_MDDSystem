"""用相反方向的变化约束引文、时点、接收科与四组边界。"""

import pytest
from pydantic_ai import ModelRetry

from mdd_orchestrator.process_review import bind, review_sources
from mdd_orchestrator.workflow import run_mdd_workflow
from schemas.process_review import (
    ChangeReview,
    Disagreement,
    DissentReview,
    Passage,
    Reconsideration,
    ReviewResponse,
    change_sources,
    current_sources,
)
from tests.test_team_deliberation import board


def change(**overrides):
    row = dict(
        role="pulmonology", target="甲相对乙", before="prior", event="forwarded", after="later",
        prior_relation="ahead", later_relation="equal", strength="stable", bearing="shared",
        reasoning="单项强度未变，原时间依据未撤销，改为并列缺乏解释。",
    )
    return Reconsideration(**(row | overrides))


def example():
    return {
        "prior": Passage(role="pulmonology", phase="before", text="首选甲"),
        "forwarded": Passage(role="pulmonology", phase="event", text="共同表现"),
        "later": Passage(role="pulmonology", phase="after", text="甲乙并列"),
    }


def test_c_records_change_of_order_independently_of_strength():
    result = bind(ChangeReview(changes=[change()], limits="仅核查次序"), example())
    row = result.points()["C1"]
    assert row.prior_relation != row.later_relation and row.strength == "stable"
    answer = ReviewResponse(point="C1", basis="新材料取消原时间优势", consequence="不同意核查意见")
    result.check_responses([answer])
    for answers in ([], [answer, answer], [answer.model_copy(update={"point": "B1"})]):
        with pytest.raises(ValueError, match="各项须分别核实"):
            result.check_responses(answers)


@pytest.mark.parametrize("changes", [
    [], [change(), change()], [change(before="later")], [change(event="unknown")],
    [change(role="rheumatology")], [change(after="prior")],
])
def test_c_needs_one_real_comparison_per_recipient(changes):
    with pytest.raises(ModelRetry):
        bind(ChangeReview(changes=changes, limits="核查范围"), example())


def test_c_rejects_someone_elses_post_review_stance():
    evidence = example()
    evidence["later"].role = "rheumatology"
    with pytest.raises(ModelRetry, match="同一接收科"):
        bind(ChangeReview(changes=[change()], limits="核查范围"), evidence)


def test_b_must_compare_two_actual_speakers_from_its_own_branch():
    records = current_sources(board())
    assert all(row.phase == "current" for row in records.values())
    assert "待回报" not in str(records) and "病因大类" in str(records)
    row = Disagreement(
        question="时间依据", left="current.pulmonology", right="current.rheumatology",
        left_basis="先于发病", right_basis="晚于发病",
    )
    result = bind(DissentReview(disagreement=row, limits="回忆有偏差"), records)
    assert set(result.passages) == {row.left, row.right}
    for right in ("current.pulmonology.d1", "current.unknown", "prior"):
        with pytest.raises(ModelRetry):
            bind(DissentReview(disagreement=row.model_copy(update={"right": right}), limits="未确认"),
                 records | example())


def test_no_receipt_or_no_comparable_speakers_does_not_fabricate_intervention():
    state = board()
    assert not change_sources(state, state.latest_opinions)
    assert review_sources({}, "C").reconsideration.changes == []
    assert review_sources({}, "B").dissent.disagreement is None
    with pytest.raises(ValueError, match="分别运行"):
        run_mdd_workflow(review_draft=True, process_review=True)
