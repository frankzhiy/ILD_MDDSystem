"""四科共用的 RAGFlow 只读检索客户端（带元数据护栏与两级受控放宽）。"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field, model_validator

from configs.ragflow_config import RagFlowConfig, load_ragflow_config

DocRole = Literal["基础规范与标准", "临床诊疗证据", "研究与背景参考"]
ClinicalStage = Literal[
    "筛查与基线评估",
    "检查与判读",
    "诊断与鉴别",
    "治疗与干预",
    "监测与随访",
    "支持照护与转诊",
    "不限/横断",
]
DiagnosticClinicalStage = Literal[
    "筛查与基线评估",
    "检查与判读",
    "诊断与鉴别",
    "不限/横断",
]
DiseaseDomain = Literal[
    "通用ILD",
    "间质性肺异常(ILA)",
    "纤维化性ILD与IPF/PPF",
    "风湿免疫相关ILD",
    "过敏性肺炎",
    "结节病",
    "其他特发性间质性肺炎",
    "罕见与遗传性ILD",
    "职业与粉尘相关ILD",
    "药物与放疗相关肺损伤",
    "感染相关ILD",
]
SpecialScenario = Literal[
    "常规",
    "急性加重/快速进展",
    "合并肺高血压",
    "合并肺癌",
    "合并其他共病/症状",
]
Population = Literal["成人", "儿科", "儿科向成人过渡", "全人群/未限定"]
PopulationGroup = Literal["adult", "pediatric"]
RegionScope = Literal["国际", "中国", "海外国家或地区"]
EvidenceLevel = Literal[
    "循证临床指南",
    "学会声明与诊疗规范",
    "专家共识与建议",
    "研究声明",
    "摘要或备查版本",
]

DIAGNOSTIC_CLINICAL_STAGES: frozenset[str] = frozenset(
    {"筛查与基线评估", "检查与判读", "诊断与鉴别", "不限/横断"}
)
ALL_CLINICAL_STAGES: frozenset[str] = frozenset(
    {
        "筛查与基线评估",
        "检查与判读",
        "诊断与鉴别",
        "治疗与干预",
        "监测与随访",
        "支持照护与转诊",
        "不限/横断",
    }
)


def parse_pipe_values(raw: str) -> tuple[str, ...]:
    """解析竖线分隔的多值元数据字符串（如 `|A|B|` -> `('A', 'B')`）。"""
    if not isinstance(raw, str):
        raise ValueError(f"Expected pipe-delimited string, got {type(raw).__name__}")
    values = tuple(part.strip() for part in raw.split("|") if part.strip())
    if not values:
        raise ValueError(f"Empty pipe-delimited metadata value: {raw!r}")
    return values


class DocumentMeta(BaseModel):
    """RAGFlow 数据集中单篇文献的 8 字段受控元数据。"""

    document_id: str
    document_name: str
    doc_role: DocRole
    clinical_stages: tuple[ClinicalStage, ...]
    disease_domains: tuple[DiseaseDomain, ...]
    special_scenarios: tuple[SpecialScenario, ...]
    population: Population
    region_scope: RegionScope
    evidence_level: EvidenceLevel
    publication_year: int

    @classmethod
    def from_api_doc(cls, doc: dict[str, Any]) -> DocumentMeta:
        """从 RAGFlow 文档列表接口的单条记录解析并强校验元数据。"""
        doc_id = doc.get("id")
        doc_name = doc.get("name")
        meta = doc.get("meta_fields")
        if not isinstance(doc_id, str) or not doc_id:
            raise RuntimeError(f"RAGFlow document missing valid id: {doc!r}")
        if not isinstance(doc_name, str) or not doc_name:
            raise RuntimeError(f"RAGFlow document {doc_id} missing valid name")
        if not isinstance(meta, dict):
            raise RuntimeError(f"RAGFlow document {doc_name} ({doc_id}) missing meta_fields")

        return cls.model_validate(
            {
                "document_id": doc_id,
                "document_name": doc_name,
                "doc_role": meta.get("doc_role"),
                "clinical_stages": parse_pipe_values(meta.get("clinical_stages", "")),
                "disease_domains": parse_pipe_values(meta.get("disease_domains", "")),
                "special_scenarios": parse_pipe_values(meta.get("special_scenarios", "")),
                "population": meta.get("population"),
                "region_scope": meta.get("region_scope"),
                "evidence_level": meta.get("evidence_level"),
                "publication_year": meta.get("publication_year"),
            }
        )


class RetrievalFilter(BaseModel):
    """受控元数据检索条件（默认锁定诊断相关阶段；主持人终判可显式放开治疗与监护阶段）。"""

    model_config = ConfigDict(extra="forbid")

    disease_domains: list[DiseaseDomain] | None = None
    special_scenarios: list[SpecialScenario] | None = None
    clinical_stages: list[ClinicalStage] | None = None
    allow_treatment_stages: bool = False
    population_group: PopulationGroup = "adult"
    allowed_domains: list[DiseaseDomain] | None = None

    @model_validator(mode="after")
    def _validate_guards(self) -> RetrievalFilter:
        if not self.allow_treatment_stages and self.clinical_stages:
            disallowed_stages = [
                s for s in self.clinical_stages if s not in DIAGNOSTIC_CLINICAL_STAGES
            ]
            if disallowed_stages:
                raise ValueError(
                    f"未开放治疗阶段检索时，clinical_stages 不能包含: {disallowed_stages}"
                )
        if self.allowed_domains is not None:
            if not self.allowed_domains:
                raise ValueError("allowed_domains 不能为空列表")
            if self.disease_domains:
                allowed = set(self.allowed_domains)
                disallowed = [d for d in self.disease_domains if d not in allowed]
                if disallowed:
                    raise ValueError(
                        f"disease_domains 包含超出 allowed_domains 范围的领域: {disallowed}"
                    )
        return self


class RetrievedChunk(BaseModel):
    """单条带权威证据属性的指南检索片段。"""

    chunk_id: str
    document_id: str
    document_name: str
    content: str
    similarity: float
    term_similarity: float | None = None
    vector_similarity: float | None = None
    meta: DocumentMeta

    def format_for_agent(self) -> str:
        """格式化为供专科 Agent 阅读的带证据标牌片段。"""
        domains = ", ".join(self.meta.disease_domains)
        return (
            f"[chunk_id: {self.chunk_id}]\n"
            f"文档: {self.document_name}\n"
            f"证据属性: {self.meta.evidence_level} | {self.meta.region_scope} | "
            f"{self.meta.publication_year}年 | 领域: {domains} | 相关性: {self.similarity:.3f}\n"
            f"片段正文:\n{self.content}"
        )


class RetrievalResult(BaseModel):
    """一次指南检索的完整结构化结果。"""

    query: str
    chunks: list[RetrievedChunk] = Field(default_factory=list)
    applied_stage: Literal["strict", "fallback", "empty_catalog"]
    matched_document_count: int
    note: str | None = None

    def format_for_agent(self) -> str:
        """格式化为供专科 Agent 消费的检索文本块。"""
        if not self.chunks:
            return self.note or "当前知识库未检出相关指南片段。"

        parts: list[str] = []
        if self.note:
            parts.append(f"[检索说明] {self.note}")
        parts.extend(chunk.format_for_agent() for chunk in self.chunks)
        return "\n\n---\n\n".join(parts)


def _matches_hard_guards(doc: DocumentMeta, filt: RetrievalFilter) -> bool:
    """分级护栏：默认拦截纯治疗文献；放开治疗阶段后仍执行人群隔离与专科可见池护栏。"""
    allowed_stages = ALL_CLINICAL_STAGES if filt.allow_treatment_stages else DIAGNOSTIC_CLINICAL_STAGES
    has_allowed_stage = any(stage in allowed_stages for stage in doc.clinical_stages)
    if not has_allowed_stage:
        return False

    if filt.population_group == "adult":
        if doc.population == "儿科":
            return False
    elif doc.population not in {"儿科", "儿科向成人过渡"}:
        return False

    if filt.allowed_domains is not None and not any(
        domain in filt.allowed_domains for domain in doc.disease_domains
    ):
        return False

    return True


def select_documents(
    catalog: Sequence[DocumentMeta],
    filt: RetrievalFilter,
) -> list[DocumentMeta]:
    """按严格条件筛选候选文献（硬护栏 + 指定领域/情境/诊疗环节）。"""
    selected: list[DocumentMeta] = []
    for doc in catalog:
        if not _matches_hard_guards(doc, filt):
            continue
        if filt.disease_domains and not any(
            domain in doc.disease_domains for domain in filt.disease_domains
        ):
            continue
        if filt.special_scenarios and not any(
            scenario in doc.special_scenarios for scenario in filt.special_scenarios
        ):
            continue
        if filt.clinical_stages and not any(
            stage in doc.clinical_stages for stage in filt.clinical_stages
        ):
            continue
        selected.append(doc)
    return selected


def select_fallback_documents(
    catalog: Sequence[DocumentMeta],
    filt: RetrievalFilter,
) -> list[DocumentMeta]:
    """受控放宽筛选（保留硬护栏，去掉环节/情境限制并并入通用ILD与基础规范）。"""
    selected: list[DocumentMeta] = []
    for doc in catalog:
        if not _matches_hard_guards(doc, filt):
            continue
        if filt.disease_domains:
            matches_domain = any(
                domain in doc.disease_domains for domain in filt.disease_domains
            )
            matches_general = "通用ILD" in doc.disease_domains or doc.doc_role == "基础规范与标准"
            if not (matches_domain or matches_general):
                continue
        selected.append(doc)
    return selected


class RagFlowRetriever:
    """面向四个专科共享的 RAGFlow 只读检索器。"""

    def __init__(
        self,
        config: RagFlowConfig | None = None,
        *,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.config = config if config is not None else load_ragflow_config()
        self._owns_client = http_client is None
        self._client = (
            http_client
            if http_client is not None
            else httpx.Client(
                base_url=self.config.base_url.rstrip("/"),
                headers={"Authorization": f"Bearer {self.config.api_key}"},
                timeout=self.config.timeout,
            )
        )
        self._catalog: list[DocumentMeta] | None = None

    def __enter__(self) -> RagFlowRetriever:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def close(self) -> None:
        """仅关闭由本实例创建的 HTTP 客户端。"""
        if self._owns_client:
            self._client.close()

    def _request_json(
        self,
        method: str,
        path: str,
        *,
        json_body: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        resp = self._client.request(method, path, json=json_body)
        resp.raise_for_status()
        payload = resp.json()
        if not isinstance(payload, dict):
            raise RuntimeError(f"Unexpected RAGFlow response type on {method} {path}: {payload!r}")
        if payload.get("code") != 0:
            raise RuntimeError(f"RAGFlow API error on {method} {path}: {payload}")
        return payload

    def load_catalog(self, *, force_refresh: bool = False) -> list[DocumentMeta]:
        """拉取并缓存数据集内已解析文献的 8 字段元数据目录。"""
        if self._catalog is not None and not force_refresh:
            return list(self._catalog)

        docs: list[DocumentMeta] = []
        page = 1
        page_size = 100
        while True:
            payload = self._request_json(
                "GET",
                f"/api/v1/datasets/{self.config.dataset_id}/documents?page={page}&page_size={page_size}",
            )
            data = payload.get("data")
            batch = data.get("docs") if isinstance(data, dict) else None
            if not isinstance(batch, list):
                raise RuntimeError(f"Malformed document list payload from RAGFlow: {payload!r}")

            for raw_doc in batch:
                if int(raw_doc.get("chunk_count") or 0) <= 0:
                    continue
                docs.append(DocumentMeta.from_api_doc(raw_doc))

            if len(batch) < page_size:
                break
            page += 1

        self._catalog = docs
        return list(docs)

    def _retrieve_chunks(
        self,
        query: str,
        doc_ids: list[str],
        catalog_by_id: dict[str, DocumentMeta],
    ) -> list[RetrievedChunk]:
        payload = self._request_json(
            "POST",
            "/api/v1/retrieval",
            json_body={
                "question": query,
                "dataset_ids": [self.config.dataset_id],
                "document_ids": doc_ids,
                "page": 1,
                "page_size": self.config.page_size,
                "top_k": self.config.top_k,
                "similarity_threshold": self.config.similarity_threshold,
                "vector_similarity_weight": self.config.vector_similarity_weight,
            },
        )
        data = payload.get("data")
        raw_chunks = data.get("chunks") if isinstance(data, dict) else None
        if not isinstance(raw_chunks, list):
            raise RuntimeError(f"Malformed retrieval payload from RAGFlow: {payload!r}")

        chunks: list[RetrievedChunk] = []
        requested = set(doc_ids)
        for raw in raw_chunks:
            if not isinstance(raw, dict):
                raise RuntimeError(f"Unexpected chunk entry in RAGFlow response: {raw!r}")
            chunk_id = raw.get("id")
            document_id = raw.get("document_id")
            content = raw.get("content")
            similarity = raw.get("similarity")
            if not isinstance(chunk_id, str) or not chunk_id:
                raise RuntimeError(f"RAGFlow chunk missing id: {raw!r}")
            if not isinstance(document_id, str) or document_id not in catalog_by_id:
                raise RuntimeError(f"RAGFlow chunk {chunk_id} references unknown document_id {document_id!r}")
            if document_id not in requested:
                raise RuntimeError(f"RAGFlow 返回本次筛选范围外的文献: {document_id!r}")
            if not isinstance(content, str):
                raise RuntimeError(f"RAGFlow chunk {chunk_id} missing content")
            if similarity is None:
                raise RuntimeError(f"RAGFlow chunk {chunk_id} missing similarity")

            meta = catalog_by_id[document_id]
            doc_name = (
                meta.document_name
                or str(raw.get("document_keyword") or raw.get("document_name") or "")
            )
            term_sim = raw.get("term_similarity")
            vec_sim = raw.get("vector_similarity")
            chunks.append(
                RetrievedChunk(
                    chunk_id=chunk_id,
                    document_id=document_id,
                    document_name=doc_name,
                    content=content,
                    similarity=float(similarity),
                    term_similarity=float(term_sim) if term_sim is not None else None,
                    vector_similarity=float(vec_sim) if vec_sim is not None else None,
                    meta=meta,
                )
            )
        return chunks

    def retrieve(
        self,
        query: str,
        filt: RetrievalFilter | None = None,
    ) -> RetrievalResult:
        """执行带元数据硬护栏与 Strict→Fallback 两级策略的指南检索。"""
        clean_query = query.strip()
        if not clean_query:
            raise ValueError("检索 query 不能为空")

        active_filter = filt or RetrievalFilter()
        catalog = self.load_catalog()
        catalog_by_id = {doc.document_id: doc for doc in catalog}

        strict_docs = select_documents(catalog, active_filter)
        if active_filter.population_group == "pediatric" and not strict_docs:
            return RetrievalResult(
                query=clean_query,
                chunks=[],
                applied_stage="empty_catalog",
                matched_document_count=0,
                note="当前知识库未覆盖儿科指南证据，无法判断；严禁拿成人指南兜底。",
            )

        strict_chunks: list[RetrievedChunk] = []
        if strict_docs:
            strict_ids = [doc.document_id for doc in strict_docs]
            strict_chunks = self._retrieve_chunks(clean_query, strict_ids, catalog_by_id)
            if len(strict_chunks) >= self.config.min_hits_for_fallback:
                ordered = sorted(
                    strict_chunks, key=lambda c: c.similarity, reverse=True
                )[: self.config.page_size]
                return RetrievalResult(
                    query=clean_query,
                    chunks=ordered,
                    applied_stage="strict",
                    matched_document_count=len(strict_docs),
                    note=None,
                )

        fallback_docs = select_fallback_documents(catalog, active_filter)
        if not fallback_docs:
            return RetrievalResult(
                query=clean_query,
                chunks=[],
                applied_stage="empty_catalog",
                matched_document_count=0,
                note="当前知识库没有满足诊断与人群护栏的可用文献。",
            )

        strict_id_set = {doc.document_id for doc in strict_docs}
        fallback_ids = [doc.document_id for doc in fallback_docs]
        if set(fallback_ids) == strict_id_set:
            ordered = sorted(
                strict_chunks, key=lambda c: c.similarity, reverse=True
            )[: self.config.page_size]
            note = (
                f"严格筛选仅命中 {len(ordered)} 条片段，且放宽后无新增候选文献。"
                if ordered
                else "当前知识库未检出满足阈值要求的相关指南片段。"
            )
            return RetrievalResult(
                query=clean_query,
                chunks=ordered,
                applied_stage="strict",
                matched_document_count=len(strict_docs),
                note=note,
            )

        fallback_chunks = self._retrieve_chunks(clean_query, fallback_ids, catalog_by_id)
        strict_sorted = sorted(strict_chunks, key=lambda c: c.similarity, reverse=True)
        seen_ids = {chunk.chunk_id for chunk in strict_sorted}
        extra_sorted = sorted(
            (chunk for chunk in fallback_chunks if chunk.chunk_id not in seen_ids),
            key=lambda c: c.similarity,
            reverse=True,
        )
        merged = (strict_sorted + extra_sorted)[: self.config.page_size]

        if not merged:
            note = "已放宽至通用ILD与基础规范文献仍未检出相关指南片段，当前知识库可能未覆盖该问题。"
        else:
            note = (
                f"严格筛选命中 {len(strict_chunks)} 条（不足 {self.config.min_hits_for_fallback} 条），"
                "已放宽至通用ILD与基础规范文献补充检索。"
            )
        return RetrievalResult(
            query=clean_query,
            chunks=merged,
            applied_stage="fallback",
            matched_document_count=len(fallback_docs),
            note=note,
        )
