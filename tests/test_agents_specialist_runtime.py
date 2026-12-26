"""专科共用的证据来源、状态和人群限制。"""

import pytest
from pydantic_ai import ModelRetry

from agents.pathology_agent import run_pathology_review
from agents.pulmonology_agent import run_pulmonology_review
from agents.rheumatology_agent import run_rheumatology_review
from agents.specialist_runtime import (
    SpecialistRagDeps,
    execute_guideline_search,
    infer_population_group,
    validate_pending_status,
    validate_recheck_output,
)
from schemas.case_views import BaseAnchors, ClinicalFact, PathologyView, PulmonologyView
from schemas.mdd_state import QueryResponse, RecheckDraft, TargetedQuery
from schemas.specialist_opinion import SpecialistOpinion


def test_shared_review_keeps_clinical_and_pathology_views_separate(monkeypatch):
    def forbidden(*args):
        pytest.fail("视图不符时不得创建模型")

    monkeypatch.setattr("agents.specialist_runtime.managed_specialist_model", forbidden)
    anchors = BaseAnchors(age="50岁")
    report = ClinicalFact(fact_id="H1", content="病理所见。", polarity="positive", source_field="histology")
    pathology = PathologyView(base_anchors=anchors, pathology_facts=[report])
    for review in (run_pulmonology_review, run_rheumatology_review):
        with pytest.raises(ValueError, match="视图"):
            review("P", pathology)
    with pytest.raises(ValueError, match="视图"):
        run_pathology_review("P", PulmonologyView(base_anchors=anchors))


@pytest.mark.parametrize("age", [None, "", "年龄未知", "16岁或20岁", "-4岁"])
def test_no_population_means_no_guideline_lookup(age):
    class Forbidden:
        def retrieve(self, *args):
            pytest.fail("年龄未知不应访问任意人群的指南库")

    deps = SpecialistRagDeps(retriever=Forbidden(), population_group=infer_population_group(age))
    reply = execute_guideline_search(
        deps, query="诊断标准", disease_domains=["通用ILD"], allowed_domains=["通用ILD"],
        empty_domains_hint="请指定领域",
    )
    assert "未执行" in reply and not deps.retrieval_trace


def test_pending_claim_requires_corresponding_source():
    waiting = {"L1": "病原学培养已送检", "L2": "特殊染色已送检"}
    op = SpecialistOpinion(case_id="P", specialty="pulmonology", clinical_summary="自身抗体已送检。")
    with pytest.raises(ModelRetry):
        validate_pending_status(op, waiting)
    op.clinical_summary = "病原学培养已送检。"
    validate_pending_status(op, waiting)
    answer = QueryResponse(query_id="Q", target_specialty="pulmonology", status="not_recorded",
                           answer="特殊染色已送检。", supporting_fact_ids=["L1"])
    with pytest.raises(ModelRetry):
        validate_pending_status(op, waiting, [answer])
    answer.supporting_fact_ids = ["L2"]
    validate_pending_status(op, waiting, [answer])


@pytest.mark.parametrize("status", ["confirmed", "excluded"])
def test_recheck_cannot_confirm_or_exclude_without_evidence(status):
    query = TargetedQuery(query_id="Q", target_specialty="pathology", question="有无该征象？")
    response = QueryResponse(query_id="Q", target_specialty="pathology", status=status, answer="已核实。")
    prior = SpecialistOpinion(case_id="P", specialty="pathology", clinical_summary="初评。")
    with pytest.raises(ModelRetry, match="引用"):
        validate_recheck_output(RecheckDraft(responses=[response]), prior_opinion=prior,
                                expected_queries=[query], retrieval_traces=[])


@pytest.mark.parametrize(("age", "expected"), [
    ("10个月", "pediatric"), ("18岁", "adult"), ("936周", "pediatric"),
    ("6572天", None), ("6600天", "adult"), ("18 years", "adult"),
])
def test_age_units_around_adult_boundary(age, expected):
    assert infer_population_group(age) == expected
