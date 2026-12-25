"""测试共用的 ild-record/3.1 病例 JSON 与 StructuredCaseRecord 构造工厂。"""

from __future__ import annotations

from copy import deepcopy
import json
from typing import Any

from intake.parse import parse_ild_record
from schemas.case_views import CaseInput, StructuredCaseRecord
from tools.ragflow.retrieve import DocumentMeta, RetrievalResult, RetrievedChunk


def decode_clinical_record(text: str) -> dict:
    """按模型收到的表头还原记录，供测试逐字段核对专科投影。"""
    record = json.loads(text)
    for field in ("clinical_facts", "pathology_facts"):
        table = record.get(field)
        if isinstance(table, dict):
            assert set(table) == {"columns", "rows"}
            record[field] = [dict(zip(table["columns"], row, strict=True)) for row in table["rows"]]
    return record


def make_ild_record_json(
    *,
    record_id: str = "ILD-3041663F52E4",
    patient_name: str | None = "白元占",
    registration_number: str | None = "05440934",
    biopsy_done: bool = False,
    biopsy_result: str | None = None,
    esr_raw: str = "2413.5",
    esr_value: float = 2413.5,
) -> dict[str, Any]:
    """构造贴近真实导出的 ild-record/3.1 JSON 字典。"""
    inactive = [
        "symptoms.ctd_signs",
        "symptoms.ctd_other",
        "symptoms.additional_types",
        "symptoms.additional_other",
        "history.pack_years",
        "history.quit",
        "history.quit_years",
        "history.dust_material",
        "history.dust_years",
        "history.allergy_details",
        "history.drug_names",
        "history.family_details",
        "signs.velcro_site",
        "lab.allergen_details",
        "lab.ena_details",
        "lab.myositis_details",
    ]
    if not biopsy_done:
        inactive.append("biopsy.biopsy_result")

    return {
        "schema": "ild-record/3.1",
        "record_id": record_id,
        "created_at": "2026-12-16T06:23:25.182Z",
        "exported_at": "2026-12-16T06:44:31.852Z",
        "status": "draft",
        "data": {
            "registration": {
                "patient_name": patient_name,
                "registration_number": registration_number,
            },
            "demographics": {"sex": "male", "age": 64},
            "complaint": {"chief_complaint": "胸闷气短伴发烧1周"},
            "symptoms": {
                "dyspnea": True,
                "dyspnea_months": 0.25,
                "mmrc": 1,
                "cough": True,
                "cough_months": 0.25,
                "sputum": False,
                "cough_severity": "mild",
                "ctd": False,
                "ctd_signs": None,
                "ctd_other": None,
                "additional_symptoms": False,
                "additional_types": None,
                "additional_other": None,
            },
            "past_history": {"medical_history": "既往高血压病8年"},
            "history": {
                "smoking": False,
                "pack_years": None,
                "quit": None,
                "quit_years": None,
                "dust": False,
                "dust_material": None,
                "dust_years": None,
                "allergy": False,
                "allergy_details": None,
                "drug_use": False,
                "drug_names": None,
                "similar_family": False,
                "family_details": None,
            },
            "signs": {
                "rest_spo2": 93,
                "resp_rate": 21,
                "heart_rate": 70,
                "systolic_bp": 117,
                "diastolic_bp": 63,
                "cyanosis": False,
                "velcro": False,
                "velcro_site": None,
                "p2": False,
                "clubbing": False,
                "signs_other": None,
            },
            "lung_function": {
                "pft_date": None,
                "fvc_value": None,
                "fvc_predicted_pct": None,
                "dlco_value": None,
                "dlco_predicted_pct": None,
                "tlc_value": None,
                "tlc_predicted_pct": None,
            },
            "echo": {
                "echo_ph": False,
                "right_heart_enlargement": False,
                "echo_other": None,
            },
            "lab": {
                "cbc": True,
                "wbc": {"raw": "7.81 ", "operator": "=", "value": 7.81},
                "neut_pct": {"raw": "76.5", "operator": "=", "value": 76.5},
                "eos_pct": {"raw": "0.8", "operator": "=", "value": 0.8},
                "lym_pct": {"raw": "15.5", "operator": "=", "value": 15.5},
                "hgb": {"raw": "112", "operator": "=", "value": 112},
                "plt": {"raw": "314", "operator": "=", "value": 314},
                "esr": {"raw": esr_raw, "operator": "=", "value": esr_value},
                "crp": {"raw": "7.33", "operator": "=", "value": 7.33},
                "il6": {"raw": "62.6", "operator": "=", "value": 62.6},
                "pct": {"raw": "0.83", "operator": "=", "value": 0.83},
                "pathogen": None,
                "total_ige": None,
                "allergen_test": None,
                "allergen_details": None,
                "ast": {"raw": "13.5", "operator": "=", "value": 13.5},
                "alt": {"raw": "19.7", "operator": "=", "value": 19.7},
                "urea": {"raw": "3.88", "operator": "=", "value": 3.88},
                "creatinine": {"raw": "58", "operator": "=", "value": 58},
                "albumin": {"raw": "30.35", "operator": "=", "value": 30.35},
                "chemistry_other": None,
                "cea": {"raw": "3.33", "operator": "=", "value": 3.33},
                "cyfra21_1": {"raw": "4.61", "operator": "=", "value": 4.61},
                "nse": {"raw": "16.3", "operator": "=", "value": 16.3},
                "scc_ag": None,
                "progrp": {"raw": "22.8", "operator": "=", "value": 22.8},
                "ca125": None,
                "ca19_9": {"raw": "82.5", "operator": "=", "value": 82.5},
                "ca15_3": None,
                "tumor_other": None,
                "ana": True,
                "ana_details": "HEp2-ANA 1:320 ，胞浆颗粒型",
                "ena": False,
                "ena_details": None,
                "anca": True,
                "anca_details": "PANCA 1:100，MPO阳性",
                "myositis": False,
                "myositis_details": None,
                "rheum_other": "类风湿因子250IU/ml",
                "lab_other": None,
            },
            "biopsy": {
                "biopsy_done": biopsy_done,
                "biopsy_result": biopsy_result,
            },
        },
        "units": {
            "demographics.age": "岁",
            "symptoms.dyspnea_months": "月",
            "symptoms.mmrc": "级",
            "symptoms.cough_months": "月",
            "history.pack_years": "包年",
            "history.quit_years": "年",
            "history.dust_years": "年",
            "signs.rest_spo2": "%",
            "signs.resp_rate": "次/分",
            "signs.heart_rate": "次/分",
            "signs.systolic_bp": "mmHg",
            "signs.diastolic_bp": "mmHg",
            "lung_function.fvc_value": "L",
            "lung_function.fvc_predicted_pct": "%",
            "lung_function.dlco_value": "mmol/min/kPa",
            "lung_function.dlco_predicted_pct": "%",
            "lung_function.tlc_value": "L",
            "lung_function.tlc_predicted_pct": "%",
            "lab.wbc": "10⁹/L",
            "lab.neut_pct": "%",
            "lab.eos_pct": "%",
            "lab.lym_pct": "%",
            "lab.hgb": "g/L",
            "lab.plt": "10⁹/L",
            "lab.esr": "mm/h",
            "lab.crp": "mg/L",
            "lab.il6": "pg/mL",
            "lab.pct": "ng/mL",
            "lab.total_ige": "IU/mL",
            "lab.ast": "U/L",
            "lab.alt": "U/L",
            "lab.urea": "mmol/L",
            "lab.creatinine": "μmol/L",
            "lab.albumin": "g/L",
            "lab.cea": "ng/mL",
            "lab.cyfra21_1": "ng/mL",
            "lab.nse": "ng/mL",
            "lab.scc_ag": "ng/mL",
            "lab.progrp": "pg/mL",
            "lab.ca125": "U/mL",
            "lab.ca19_9": "U/mL",
            "lab.ca15_3": "U/mL",
        },
        "inactive": inactive,
        "missing": [
            "lung_function.pft_date",
            "lung_function.fvc_value",
            "lung_function.fvc_predicted_pct",
            "lung_function.dlco_value",
            "lung_function.dlco_predicted_pct",
            "lung_function.tlc_value",
            "lung_function.tlc_predicted_pct",
            "lab.pathogen",
        ],
        "invalid_inputs": {},
    }


def make_case_input(
    case_id: str = "case_16",
    *,
    hrct_dicom_path: str | None = None,
    biopsy_done: bool = False,
    biopsy_result: str | None = None,
) -> CaseInput:
    return CaseInput(
        case_id=case_id,
        record_json=deepcopy(
            make_ild_record_json(
                record_id=case_id,
                biopsy_done=biopsy_done,
                biopsy_result=biopsy_result,
            )
        ),
        hrct_dicom_path=hrct_dicom_path,
    )


def make_sample_intake(
    case_id: str = "case_16",
    *,
    include_pathology: bool = False,
    pathology_result: str = "冷冻肺活检示纤维化性间质性肺炎，未见肉芽肿及恶性肿瘤。",
) -> StructuredCaseRecord:
    """构造一份结构完整的 StructuredCaseRecord，用于投影与下游测试。"""
    case_input = make_case_input(
        case_id,
        biopsy_done=include_pathology,
        biopsy_result=pathology_result if include_pathology else None,
    )
    return parse_ild_record(case_input)


def make_guideline_result(chunk_id: str = "chk-chair-01") -> RetrievalResult:
    meta = DocumentMeta(
        document_id="doc-001",
        document_name="001_ATS_ERS_ILD_2022.pdf",
        doc_role="临床诊疗证据",
        clinical_stages=("诊断与鉴别",),
        disease_domains=("通用ILD",),
        special_scenarios=("常规",),
        population="成人",
        region_scope="国际",
        evidence_level="循证临床指南",
        publication_year=2022,
    )
    chunk = RetrievedChunk(
        chunk_id=chunk_id,
        document_id="doc-001",
        document_name="001_ATS_ERS_ILD_2022.pdf",
        content="Multidisciplinary discussion improves diagnostic confidence in fibrotic ILD.",
        similarity=0.88,
        meta=meta,
    )
    return RetrievalResult(
        query="MDD fibrotic ILD diagnostic criteria",
        chunks=[chunk],
        applied_stage="strict",
        matched_document_count=1,
        note=None,
    )
