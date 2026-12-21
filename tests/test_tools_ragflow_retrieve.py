"""tools/ragflow/retrieve.py：护栏过滤、两级放宽、标牌格式化与异常透传。"""

from __future__ import annotations

import json
from typing import Any

import httpx
from pydantic import ValidationError
import pytest

from configs.ragflow_config import RagFlowConfig
from tools.ragflow.retrieve import (
    DocumentMeta,
    RagFlowRetriever,
    RetrievalFilter,
    select_documents,
    select_fallback_documents,
)


def _make_config(**overrides: Any) -> RagFlowConfig:
    defaults: dict[str, Any] = {
        "api_key": "ragflow-test-key",
        "base_url": "http://localhost:8090",
        "dataset_id": "ds-ild-test",
        "page_size": 5,
        "top_k": 1024,
        "similarity_threshold": 0.2,
        "vector_similarity_weight": 0.3,
        "min_hits_for_fallback": 2,
        "timeout": 10.0,
    }
    defaults.update(overrides)
    return RagFlowConfig(**defaults)


def _api_doc(
    doc_id: str,
    name: str,
    *,
    doc_role: str = "临床诊疗证据",
    clinical_stages: str = "|诊断与鉴别|",
    disease_domains: str = "|通用ILD|",
    special_scenarios: str = "|常规|",
    population: str = "成人",
    region_scope: str = "国际",
    evidence_level: str = "循证临床指南",
    publication_year: int = 2024,
    chunk_count: int = 12,
) -> dict[str, Any]:
    return {
        "id": doc_id,
        "name": name,
        "chunk_count": chunk_count,
        "meta_fields": {
            "doc_role": doc_role,
            "clinical_stages": clinical_stages,
            "disease_domains": disease_domains,
            "special_scenarios": special_scenarios,
            "population": population,
            "region_scope": region_scope,
            "evidence_level": evidence_level,
            "publication_year": publication_year,
        },
    }


def _sample_catalog_docs() -> list[dict[str, Any]]:
    return [
        # 纯治疗 / 康复 / 药学监护类：诊断阶段不可见
        _api_doc(
            "doc-tx-030",
            "030_2023 ACR／CHEST指南：系统性自身免疫性风湿病合并ILD的治疗.pdf",
            clinical_stages="|治疗与干预|监测与随访|",
            disease_domains="|风湿免疫相关ILD|",
        ),
        _api_doc(
            "doc-tx-060",
            "060_结节病治疗临床实践指南.pdf",
            clinical_stages="|治疗与干预|",
            disease_domains="|结节病|",
        ),
        _api_doc(
            "doc-tx-114",
            "114_成人慢性呼吸疾病肺康复：ATS临床实践指南.pdf",
            clinical_stages="|支持照护与转诊|",
            disease_domains="|通用ILD|",
        ),
        _api_doc(
            "doc-tx-125",
            "125_间质性肺疾病患者药学监护清单（CheckEPID）：Delphi共识.pdf",
            clinical_stages="|监测与随访|治疗与干预|",
            disease_domains="|通用ILD|",
        ),
        # 诊断 / 检查 / 规范类：应保留
        _api_doc(
            "doc-std-001",
            "001_间质性肺炎国际多学科分类更新（2025）.pdf",
            doc_role="基础规范与标准",
            clinical_stages="|诊断与鉴别|",
            disease_domains="|通用ILD|",
            population="全人群/未限定",
            evidence_level="学会声明与诊疗规范",
            publication_year=2025,
        ),
        _api_doc(
            "doc-dx-014",
            "014_成人特发性肺纤维化（更新）与进展性肺纤维化临床实践指南.pdf",
            clinical_stages="|检查与判读|诊断与鉴别|治疗与干预|监测与随访|",
            disease_domains="|纤维化性ILD与IPF/PPF|",
            publication_year=2022,
        ),
        _api_doc(
            "doc-dx-056",
            "056_1-s2.0-S0012369221006863-main.pdf",
            clinical_stages="|筛查与基线评估|检查与判读|诊断与鉴别|",
            disease_domains="|过敏性肺炎|",
            publication_year=2021,
        ),
        _api_doc(
            "doc-dx-008",
            "008_间质性肺疾病相关呼吸生理测定与评估专家共识（2026版）.pdf",
            clinical_stages="|筛查与基线评估|检查与判读|监测与随访|",
            disease_domains="|通用ILD|",
            population="全人群/未限定",
            region_scope="中国",
            evidence_level="专家共识与建议",
            publication_year=2026,
        ),
        # 未解析文档（chunk_count=0）：不应进入目录
        _api_doc(
            "doc-unparsed",
            "999_unparsed.pdf",
            chunk_count=0,
        ),
    ]


def _make_mock_client(
    docs: list[dict[str, Any]],
    retrieval_handler: Any,
    recorded_requests: list[tuple[str, str, dict[str, Any] | None]],
) -> httpx.Client:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8")) if request.content else None
        recorded_requests.append((request.method, str(request.url), body))
        if request.method == "GET" and "/documents" in request.url.path:
            return httpx.Response(200, json={"code": 0, "data": {"docs": docs}})
        if request.method == "POST" and request.url.path == "/api/v1/retrieval":
            return retrieval_handler(body)
        raise AssertionError(f"Unexpected HTTP request: {request.method} {request.url}")

    return httpx.Client(
        base_url="http://localhost:8090",
        transport=httpx.MockTransport(handler),
    )


def test_diagnostic_guard_excludes_treatment_only_docs() -> None:
    catalog = [
        DocumentMeta.from_api_doc(d)
        for d in _sample_catalog_docs()
        if d["chunk_count"] > 0
    ]
    selected = select_documents(catalog, RetrievalFilter())
    selected_ids = {d.document_id for d in selected}

    assert "doc-tx-030" not in selected_ids
    assert "doc-tx-060" not in selected_ids
    assert "doc-tx-114" not in selected_ids
    assert "doc-tx-125" not in selected_ids
    assert selected_ids == {"doc-std-001", "doc-dx-014", "doc-dx-056", "doc-dx-008"}


def test_treatment_stage_unlocks_treatment_and_monitoring_docs() -> None:
    catalog = [
        DocumentMeta.from_api_doc(d)
        for d in _sample_catalog_docs()
        if d["chunk_count"] > 0
    ]
    with pytest.raises(ValidationError, match="未开放治疗阶段检索"):
        RetrievalFilter(clinical_stages=["治疗与干预"], allow_treatment_stages=False)

    selected = select_documents(
        catalog,
        RetrievalFilter(clinical_stages=["治疗与干预"], allow_treatment_stages=True),
    )
    selected_ids = {d.document_id for d in selected}
    assert {"doc-tx-030", "doc-tx-060", "doc-tx-125", "doc-dx-014"} == selected_ids


def test_pediatric_guard_returns_empty_catalog_without_retrieval_call() -> None:
    requests: list[tuple[str, str, dict[str, Any] | None]] = []

    def fail_if_called(_: dict[str, Any] | None) -> httpx.Response:
        raise AssertionError("Retrieval endpoint must not be called for uncovered pediatric cases")

    client = _make_mock_client(_sample_catalog_docs(), fail_if_called, requests)
    retriever = RagFlowRetriever(_make_config(), http_client=client)

    result = retriever.retrieve(
        "儿童间质性肺疾病 HRCT 诊断",
        RetrievalFilter(population_group="pediatric"),
    )

    assert result.applied_stage == "empty_catalog"
    assert result.chunks == []
    assert result.matched_document_count == 0
    assert "儿科" in (result.note or "")
    assert [method for method, _, _ in requests] == ["GET"]


def test_strict_retrieval_attaches_metadata_and_formats_badge() -> None:
    requests: list[tuple[str, str, dict[str, Any] | None]] = []

    def respond_strict(body: dict[str, Any] | None) -> httpx.Response:
        assert body is not None
        assert body["document_ids"] == ["doc-dx-056"]
        assert body["page_size"] == 5
        assert body["top_k"] == 1024
        assert body["similarity_threshold"] == 0.2
        assert body["vector_similarity_weight"] == 0.3
        return httpx.Response(
            200,
            json={
                "code": 0,
                "data": {
                    "chunks": [
                        {
                            "id": "chk-hp-1",
                            "document_id": "doc-dx-056",
                            "content": "Exposure assessment and BAL lymphocytosis...",
                            "similarity": 0.78,
                            "term_similarity": 0.61,
                            "vector_similarity": 0.85,
                        },
                        {
                            "id": "chk-hp-2",
                            "document_id": "doc-dx-056",
                            "content": "Fibrotic HP may lack marked BAL lymphocytosis.",
                            "similarity": 0.71,
                        },
                    ]
                },
            },
        )

    client = _make_mock_client(_sample_catalog_docs(), respond_strict, requests)
    retriever = RagFlowRetriever(_make_config(), http_client=client)

    result = retriever.retrieve(
        "hypersensitivity pneumonitis BAL lymphocytosis",
        RetrievalFilter(disease_domains=["过敏性肺炎"], clinical_stages=["诊断与鉴别"]),
    )

    assert result.applied_stage == "strict"
    assert result.matched_document_count == 1
    assert result.note is None
    assert len(result.chunks) == 2
    assert result.chunks[0].document_name == "056_1-s2.0-S0012369221006863-main.pdf"
    assert result.chunks[0].meta.evidence_level == "循证临床指南"

    rendered = result.format_for_agent()
    assert "[chunk_id: chk-hp-1]" in rendered
    assert "循证临床指南 | 国际 | 2021年 | 领域: 过敏性肺炎 | 相关性: 0.780" in rendered
    assert [method for method, _, _ in requests] == ["GET", "POST"]


def test_fallback_triggers_when_strict_hits_below_threshold_and_deduplicates() -> None:
    requests: list[tuple[str, str, dict[str, Any] | None]] = []

    def respond_two_step(body: dict[str, Any] | None) -> httpx.Response:
        assert body is not None
        doc_ids = set(body["document_ids"])
        if doc_ids == {"doc-dx-056"}:
            return httpx.Response(
                200,
                json={
                    "code": 0,
                    "data": {
                        "chunks": [
                            {
                                "id": "chk-strict-1",
                                "document_id": "doc-dx-056",
                                "content": "Strict HP hit",
                                "similarity": 0.65,
                            }
                        ]
                    },
                },
            )
        assert doc_ids == {"doc-std-001", "doc-dx-056", "doc-dx-008"}
        return httpx.Response(
            200,
            json={
                "code": 0,
                "data": {
                    "chunks": [
                        {
                            "id": "chk-strict-1",
                            "document_id": "doc-dx-056",
                            "content": "Strict HP hit",
                            "similarity": 0.90,
                        },
                        {
                            "id": "chk-fb-001",
                            "document_id": "doc-std-001",
                            "content": "2025 BIP classification update",
                            "similarity": 0.82,
                        },
                    ]
                },
            },
        )

    client = _make_mock_client(_sample_catalog_docs(), respond_two_step, requests)
    retriever = RagFlowRetriever(_make_config(), http_client=client)

    result = retriever.retrieve(
        "气道中心性纤维化 BALF",
        RetrievalFilter(disease_domains=["过敏性肺炎"], clinical_stages=["诊断与鉴别"]),
    )

    assert result.applied_stage == "fallback"
    assert result.matched_document_count == 3
    assert [c.chunk_id for c in result.chunks] == ["chk-strict-1", "chk-fb-001"]
    # 严格命中优先保留，不被放宽批次的重复 chunk 覆盖
    assert result.chunks[0].similarity == 0.65
    assert "已放宽" in (result.note or "")
    assert [method for method, _, _ in requests] == ["GET", "POST", "POST"]


def test_empty_domain_falls_back_or_reports_uncovered() -> None:
    requests: list[tuple[str, str, dict[str, Any] | None]] = []

    def respond_empty(body: dict[str, Any] | None) -> httpx.Response:
        assert body is not None
        # 感染相关ILD在目录中为0篇，应直接走fallback查通用ILD与基础规范
        assert set(body["document_ids"]) == {"doc-std-001", "doc-dx-008"}
        return httpx.Response(200, json={"code": 0, "data": {"chunks": []}})

    client = _make_mock_client(_sample_catalog_docs(), respond_empty, requests)
    retriever = RagFlowRetriever(_make_config(), http_client=client)

    result = retriever.retrieve(
        "免疫抑制宿主肺孢子菌肺炎合并纤维化",
        RetrievalFilter(disease_domains=["感染相关ILD"]),
    )

    assert result.applied_stage == "fallback"
    assert result.chunks == []
    assert "未覆盖" in result.format_for_agent()
    assert [method for method, _, _ in requests] == ["GET", "POST"]


def test_api_error_and_http_error_are_raised_not_swallowed() -> None:
    def respond_api_error(_: dict[str, Any] | None) -> httpx.Response:
        return httpx.Response(200, json={"code": 102, "message": "Invalid dataset"})

    client_api_err = _make_mock_client(_sample_catalog_docs(), respond_api_error, [])
    retriever_api_err = RagFlowRetriever(_make_config(), http_client=client_api_err)
    with pytest.raises(RuntimeError, match="RAGFlow API error"):
        retriever_api_err.retrieve("IPF diagnosis")

    def http_500(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": "server error"})

    client_http_err = httpx.Client(
        base_url="http://localhost:8090",
        transport=httpx.MockTransport(http_500),
    )
    retriever_http_err = RagFlowRetriever(_make_config(), http_client=client_http_err)
    with pytest.raises(httpx.HTTPStatusError):
        retriever_http_err.retrieve("IPF diagnosis")


def test_allowed_domains_hard_guard_blocks_rheumatology_in_strict_and_fallback() -> None:
    docs = [
        *_sample_catalog_docs(),
        _api_doc(
            "doc-dx-rheum-029",
            "029_结缔组织病相关间质性肺疾病临床实践指南.pdf",
            clinical_stages="|筛查与基线评估|诊断与鉴别|",
            disease_domains="|风湿免疫相关ILD|",
            publication_year=2025,
        ),
    ]
    catalog = [DocumentMeta.from_api_doc(d) for d in docs if d["chunk_count"] > 0]
    pulm_allowed = [
        "通用ILD",
        "间质性肺异常(ILA)",
        "纤维化性ILD与IPF/PPF",
        "过敏性肺炎",
        "结节病",
        "其他特发性间质性肺炎",
        "罕见与遗传性ILD",
        "职业与粉尘相关ILD",
        "药物与放疗相关肺损伤",
        "感染相关ILD",
    ]

    strict_selected = select_documents(
        catalog,
        RetrievalFilter(allowed_domains=pulm_allowed),
    )
    assert "doc-dx-rheum-029" not in {d.document_id for d in strict_selected}

    fallback_selected = select_fallback_documents(
        catalog,
        RetrievalFilter(disease_domains=["过敏性肺炎"], allowed_domains=pulm_allowed),
    )
    assert "doc-dx-rheum-029" not in {d.document_id for d in fallback_selected}
    assert {"doc-std-001", "doc-dx-056", "doc-dx-008"}.issubset(
        {d.document_id for d in fallback_selected}
    )


def test_allowed_domains_rejects_empty_or_out_of_pool_request() -> None:
    with pytest.raises(ValidationError, match="allowed_domains 不能为空列表"):
        RetrievalFilter(allowed_domains=[])

    with pytest.raises(ValidationError, match="超出 allowed_domains 范围"):
        RetrievalFilter(
            disease_domains=["风湿免疫相关ILD"],
            allowed_domains=["通用ILD", "过敏性肺炎"],
        )


@pytest.mark.parametrize("fallback", [False, True])
def test_reject_catalog_hit_outside_requested_documents(fallback: bool) -> None:
    calls = []

    def respond(body: dict[str, Any] | None) -> httpx.Response:
        assert body and "doc-tx-030" not in body["document_ids"]
        calls.append(body)
        chunks = [] if fallback and len(calls) == 1 else [
            dict(id="bad", document_id="doc-tx-030", content="越界返回", similarity=0.99)
        ]
        return httpx.Response(200, json={"code": 0, "data": {"chunks": chunks}})

    client = _make_mock_client(_sample_catalog_docs(), respond, [])
    retriever = RagFlowRetriever(_make_config(), http_client=client)
    with pytest.raises(RuntimeError, match="筛选范围外"):
        retriever.retrieve("test", RetrievalFilter(disease_domains=["过敏性肺炎"]))
    assert len(calls) == 1 + int(fallback)


def test_ragflow_cli_allow_treatment_flag(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tools.ragflow import cli as ragflow_cli

    captured: list[RetrievalFilter] = []

    class _FakeRetriever:
        def __init__(self, cfg: object) -> None:
            del cfg

        def __enter__(self) -> _FakeRetriever:
            return self

        def __exit__(self, *_: object) -> None:
            return None

        def retrieve(self, query: str, filt: RetrievalFilter) -> object:
            del query
            captured.append(filt)
            return type("R", (), {"format_for_agent": lambda self: "ok"})()

    monkeypatch.setattr(ragflow_cli, "load_ragflow_config", lambda **_: _make_config())
    monkeypatch.setattr(ragflow_cli, "RagFlowRetriever", _FakeRetriever)

    monkeypatch.setattr(
        "sys.argv",
        ["cli.py", "nintedanib", "--clinical-stage", "治疗与干预", "--allow-treatment"],
    )
    ragflow_cli.main()
    assert captured[0].allow_treatment_stages is True
    assert captured[0].clinical_stages == ["治疗与干预"]

    monkeypatch.setattr(
        "sys.argv",
        ["cli.py", "nintedanib", "--clinical-stage", "治疗与干预"],
    )
    with pytest.raises(ValidationError, match="未开放治疗阶段检索"):
        ragflow_cli.main()
