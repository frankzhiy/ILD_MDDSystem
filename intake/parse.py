"""ild-record/3.1 结构化病例 JSON 确定性解析器（零 LLM 抽取、自动脱敏）。"""

from __future__ import annotations

import re
from typing import Any

from schemas.case_views import (
    BaseAnchors,
    CaseInput,
    ClinicalFact,
    Measurement,
    Polarity,
    StructuredCaseRecord,
)

SUPPORTED_SCHEMA = "ild-record/3.1"

_SEX_LABELS: dict[str, str] = {
    "male": "男",
    "female": "女",
}

_COUGH_SEVERITY_LABELS: dict[str, str] = {
    "mild": "轻度",
    "moderate": "中度",
    "severe": "重度",
}

_LAB_GENERAL_LABELS: tuple[tuple[str, str], ...] = (
    ("wbc", "白细胞计数(WBC)"),
    ("neut_pct", "中性粒细胞百分比"),
    ("eos_pct", "嗜酸性粒细胞百分比"),
    ("lym_pct", "淋巴细胞百分比"),
    ("hgb", "血红蛋白(HGB)"),
    ("plt", "血小板计数(PLT)"),
    ("esr", "血沉(ESR)"),
    ("crp", "C反应蛋白(CRP)"),
    ("il6", "白介素-6(IL-6)"),
    ("pct", "降钙素原(PCT)"),
    ("total_ige", "总IgE"),
    ("ast", "天门冬氨酸氨基转移酶(AST)"),
    ("alt", "丙氨酸氨基转移酶(ALT)"),
    ("urea", "尿素"),
    ("creatinine", "肌酐"),
    ("albumin", "白蛋白"),
    ("cea", "癌胚抗原(CEA)"),
    ("cyfra21_1", "细胞角蛋白19片段(CYFRA21-1)"),
    ("nse", "神经元特异性烯醇化酶(NSE)"),
    ("scc_ag", "鳞状细胞癌相关抗原(SCC-Ag)"),
    ("progrp", "胃泌素释放肽前体(ProGRP)"),
    ("ca125", "CA125"),
    ("ca19_9", "CA19-9"),
    ("ca15_3", "CA15-3"),
)

_RHEUM_BOOL_SPECS: tuple[tuple[str, str, str], ...] = (
    ("ana", "ana_details", "抗核抗体(ANA)"),
    ("ena", "ena_details", "可提取核抗原谱(ENA)"),
    ("anca", "anca_details", "抗中性粒细胞胞浆抗体(ANCA)"),
    ("myositis", "myositis_details", "肌炎抗体谱"),
)

_MISSING_FIELD_LABELS: dict[str, str] = {
    "demographics.sex": "性别（demographics.sex）",
    "demographics.age": "年龄（demographics.age）",
    "complaint.chief_complaint": "主诉（complaint.chief_complaint）",
    "symptoms.dyspnea": "呼吸困难病史（symptoms.dyspnea）",
    "symptoms.cough": "咳嗽病史（symptoms.cough）",
    "symptoms.ctd": "结缔组织病相关症状（symptoms.ctd）",
    "symptoms.additional_symptoms": "其他伴随症状（symptoms.additional_symptoms）",
    "past_history.medical_history": "既往史（past_history.medical_history）",
    "history.smoking": "吸烟史（history.smoking）",
    "history.dust": "粉尘/职业环境暴露史（history.dust）",
    "history.allergy": "过敏史（history.allergy）",
    "history.drug_use": "相关用药史（history.drug_use）",
    "history.similar_family": "相似家族史（history.similar_family）",
    "signs.rest_spo2": "静息指脉氧（signs.rest_spo2）",
    "signs.resp_rate": "呼吸频率（signs.resp_rate）",
    "signs.heart_rate": "心率（signs.heart_rate）",
    "signs.systolic_bp": "收缩压（signs.systolic_bp）",
    "signs.diastolic_bp": "舒张压（signs.diastolic_bp）",
    "signs.cyanosis": "发绀体征（signs.cyanosis）",
    "signs.velcro": "Velcro 啰音（signs.velcro）",
    "signs.p2": "肺动脉瓣第二心音亢进(P2)（signs.p2）",
    "signs.clubbing": "杵状指（signs.clubbing）",
    "echo.echo_ph": "心脏超声肺动脉高压提示（echo.echo_ph）",
    "echo.right_heart_enlargement": "心脏超声右心扩大提示（echo.right_heart_enlargement）",
    "lab.cbc": "血常规（lab.cbc）",
    "lab.esr": "血沉(ESR)（lab.esr）",
    "lab.crp": "C反应蛋白(CRP)（lab.crp）",
    "lab.il6": "白介素-6(IL-6)（lab.il6）",
    "lab.pct": "降钙素原(PCT)（lab.pct）",
    "lab.pathogen": "病原学检测（lab.pathogen）",
    "lab.ast": "AST（lab.ast）",
    "lab.alt": "ALT（lab.alt）",
    "lab.urea": "尿素（lab.urea）",
    "lab.creatinine": "肌酐（lab.creatinine）",
    "lab.albumin": "白蛋白（lab.albumin）",
    "lab.ana": "抗核抗体(ANA)（lab.ana）",
    "lab.ena": "ENA抗体谱（lab.ena）",
    "lab.anca": "ANCA抗体（lab.anca）",
    "lab.myositis": "肌炎抗体谱（lab.myositis）",
    "biopsy.biopsy_result": "未提供可用的组织活检报告（biopsy.biopsy_result）",
    "biopsy.biopsy_done": "组织活检执行状态（biopsy.biopsy_done）",
}

_LUNG_FUNCTION_MISSING_SUBKEYS: tuple[str, ...] = (
    "pft_date",
    "fvc_value",
    "fvc_predicted_pct",
    "dlco_value",
    "dlco_predicted_pct",
    "tlc_value",
    "tlc_predicted_pct",
)


_BOOLEAN_FIELDS = {
    "symptoms": ("dyspnea", "cough", "sputum", "ctd", "additional_symptoms"),
    "history": ("smoking", "quit", "dust", "allergy", "drug_use", "similar_family"),
    "signs": ("cyanosis", "velcro", "p2", "clubbing"),
    "echo": ("echo_ph", "right_heart_enlargement"),
    "lab": ("cbc", "allergen_test", *(key for key, _, _ in _RHEUM_BOOL_SPECS)),
    "biopsy": ("biopsy_done",),
}


_PENDING_RESULT = re.compile(
    r"(?:待回报|待报告|待出|未回报|未出(?:具)?|待查结果|待回|回报中|处理中|pending|已送检)(?:结果|报告)?$", re.I,
)


def _text_polarity(text: str) -> Polarity:
    # 只识别整个字段明确表达的结果；混合描述保留原文。
    value = text.strip(" 。.，,；;").lower()
    if value in {"阴性", "未检出", "未检出病原体", "negative", "(-)", "-"}:
        return "negative"
    if value in {"阳性", "检出", "positive", "(+)", "+"}:
        return "positive"
    clauses = [part.strip() for part in re.split(r"[，,；;。\n]", value) if part.strip()]
    if clauses and all(_PENDING_RESULT.search(part) and not re.search(
        r"是否|计划|建议|阳性|阴性|未检出|若|如已", part,
    ) for part in clauses):
        return "pending"
    return "neutral"


def _format_unit(units: dict[str, Any], path: str) -> str:
    raw = units.get(path)
    return raw.strip() if isinstance(raw, str) and raw.strip() else ""


def _format_number(value: Any, unit: str) -> str:
    if isinstance(value, float) and value.is_integer():
        text = str(int(value))
    else:
        text = str(value).strip()
    return f"{text}{unit}" if unit else text


def _format_measurement(raw_val: Any, unit: str) -> str | None:
    """无损格式化 {raw, operator, value} 测量对象或纯数值/文本。"""
    if raw_val is None:
        return None
    if isinstance(raw_val, dict):
        raw_str = raw_val.get("raw")
        op = raw_val.get("operator")
        val = raw_val.get("value")
        if raw_str is not None and str(raw_str).strip() != "":
            base = str(raw_str).strip()
        elif val is not None:
            base = str(val).strip()
        else:
            return None
        prefix = str(op).strip() if isinstance(op, str) and op.strip() and op.strip() != "=" else ""
        if base.startswith(("<", ">", "≤", "≥", "=")):
            prefix = ""
        return f"{prefix}{base} {unit}".strip() if unit else f"{prefix}{base}"
    if isinstance(raw_val, bool):
        return None
    text = str(raw_val).strip()
    if not text:
        return None
    return f"{text} {unit}".strip() if unit else text


def _nonempty_str(value: Any) -> str | None:
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def _is_inactive(inactive: set[str], path: str) -> bool:
    return path in inactive or path.partition(".")[0] in inactive


def _format_missing_fields(
    missing_list: list[str],
    inactive: set[str],
) -> list[str]:
    """将 JSON missing 数组归并为面向临床的缺失项清单（排除 registration 与 inactive）。"""
    filtered = [
        path
        for path in missing_list
        if isinstance(path, str)
        and path.strip()
        and path.partition(".")[0] not in {"registration", "hrct"}
        and not _is_inactive(inactive, path)
    ]
    missing_set = set(filtered)
    items: list[str] = []

    pft_paths = {f"lung_function.{k}" for k in _LUNG_FUNCTION_MISSING_SUBKEYS}
    present_pft_missing = sorted(pft_paths & missing_set)
    consumed: set[str] = set()
    if pft_paths == set(present_pft_missing):
        items.append("肺功能（FVC、DLCO、TLC 及检测日期，lung_function.*）")
        consumed.update(present_pft_missing)

    for path in filtered:
        if path in consumed:
            continue
        if path in _MISSING_FIELD_LABELS:
            items.append(_MISSING_FIELD_LABELS[path])
        else:
            items.append(path)
        consumed.add(path)
    return items


class _FactBuilder:
    def __init__(self) -> None:
        self._counters: dict[str, int] = {}
        self.facts: list[ClinicalFact] = []

    def add(
        self, prefix: str, content: str, polarity: Polarity, source_field: str,
        measurement: Measurement | None = None,
        *, destination: list[ClinicalFact] | None = None,
    ) -> None:
        idx = self._counters.get(prefix, 0) + 1
        self._counters[prefix] = idx
        target = self.facts if destination is None else destination
        target.append(
            ClinicalFact(
                fact_id=f"{prefix}{idx}",
                content=content,
                polarity=polarity,
                source_field=source_field,
                measurement=measurement,
            )
        )


def _parse_demographics(data: dict[str, Any], units: dict[str, Any]) -> BaseAnchors:
    demo = data.get("demographics") or {}
    if not isinstance(demo, dict):
        return BaseAnchors()
    raw_sex = demo.get("sex")
    sex: str | None = None
    if isinstance(raw_sex, str) and raw_sex.strip():
        sex = _SEX_LABELS.get(raw_sex.strip().lower(), raw_sex.strip())
    raw_age = demo.get("age")
    age: str | None = None
    if raw_age is not None and not isinstance(raw_age, bool) and str(raw_age).strip():
        age_unit = _format_unit(units, "demographics.age") or "岁"
        age = str(raw_age).strip()
        if re.fullmatch(r"\d+(?:\.\d+)?", age):
            age = _format_number(raw_age, age_unit)
    return BaseAnchors(age=age, sex=sex)


def _parse_symptoms(
    builder: _FactBuilder,
    data: dict[str, Any],
    units: dict[str, Any],
    inactive: set[str],
) -> str:
    complaint_block = data.get("complaint") or {}
    chief_complaint = _nonempty_str(
        complaint_block.get("chief_complaint") if isinstance(complaint_block, dict) else None
    ) or ""
    if chief_complaint:
        builder.add("S", f"主诉：{chief_complaint}", _text_polarity(chief_complaint), "complaint.chief_complaint")

    sym = data.get("symptoms") or {}
    if not isinstance(sym, dict):
        return chief_complaint

    if not _is_inactive(inactive, "symptoms.dyspnea"):
        dyspnea = sym.get("dyspnea")
        if dyspnea is True:
            parts = ["存在呼吸困难"]
            if not _is_inactive(inactive, "symptoms.dyspnea_months") and sym.get("dyspnea_months") is not None:
                unit = _format_unit(units, "symptoms.dyspnea_months") or "月"
                parts.append(f"病程 {_format_number(sym['dyspnea_months'], unit)}")
            if not _is_inactive(inactive, "symptoms.mmrc") and sym.get("mmrc") is not None:
                unit = _format_unit(units, "symptoms.mmrc") or "级"
                parts.append(f"mMRC {_format_number(sym['mmrc'], unit)}")
            builder.add("S", "，".join(parts), "positive", "symptoms.dyspnea")
        elif dyspnea is False:
            builder.add("S", "无呼吸困难", "negative", "symptoms.dyspnea")

    if not _is_inactive(inactive, "symptoms.cough"):
        cough = sym.get("cough")
        if cough is True:
            parts = ["存在咳嗽"]
            if not _is_inactive(inactive, "symptoms.cough_months") and sym.get("cough_months") is not None:
                unit = _format_unit(units, "symptoms.cough_months") or "月"
                parts.append(f"病程 {_format_number(sym['cough_months'], unit)}")
            if not _is_inactive(inactive, "symptoms.cough_severity"):
                sev = _nonempty_str(sym.get("cough_severity"))
                if sev:
                    parts.append(f"程度{_COUGH_SEVERITY_LABELS.get(sev.lower(), sev)}")
            if not _is_inactive(inactive, "symptoms.sputum"):
                sputum = sym.get("sputum")
                if sputum is True:
                    parts.append("伴咳痰")
                elif sputum is False:
                    parts.append("无咳痰（干咳）")
            builder.add("S", "，".join(parts), "positive", "symptoms.cough")
        elif cough is False:
            builder.add("S", "无咳嗽", "negative", "symptoms.cough")

    if not _is_inactive(inactive, "symptoms.ctd"):
        ctd = sym.get("ctd")
        if ctd is True:
            detail_parts: list[str] = []
            if not _is_inactive(inactive, "symptoms.ctd_signs") and sym.get("ctd_signs"):
                signs_val = sym["ctd_signs"]
                detail_parts.append(
                    "、".join(str(x) for x in signs_val) if isinstance(signs_val, list) else str(signs_val)
                )
            if not _is_inactive(inactive, "symptoms.ctd_other"):
                other = _nonempty_str(sym.get("ctd_other"))
                if other:
                    detail_parts.append(other)
            text = "存在结缔组织病相关症状"
            if detail_parts:
                text += f"：{'；'.join(detail_parts)}"
            builder.add("S", text, "positive", "symptoms.ctd")
        elif ctd is False:
            builder.add("S", "无结缔组织病相关肺外症状", "negative", "symptoms.ctd")

    if not _is_inactive(inactive, "symptoms.additional_symptoms"):
        add_sym = sym.get("additional_symptoms")
        if add_sym is True:
            detail_parts = []
            if not _is_inactive(inactive, "symptoms.additional_types") and sym.get("additional_types"):
                val = sym["additional_types"]
                detail_parts.append(
                    "、".join(str(x) for x in val) if isinstance(val, list) else str(val)
                )
            if not _is_inactive(inactive, "symptoms.additional_other"):
                other = _nonempty_str(sym.get("additional_other"))
                if other:
                    detail_parts.append(other)
            text = "存在其他伴随症状"
            if detail_parts:
                text += f"：{'；'.join(detail_parts)}"
            builder.add("S", text, "positive", "symptoms.additional_symptoms")
        elif add_sym is False:
            builder.add("S", "无其他伴随症状", "negative", "symptoms.additional_symptoms")

    return chief_complaint


def _parse_history(
    builder: _FactBuilder,
    data: dict[str, Any],
    units: dict[str, Any],
    inactive: set[str],
) -> None:
    past = data.get("past_history") or {}
    if isinstance(past, dict) and not _is_inactive(inactive, "past_history.medical_history"):
        med_hist = _nonempty_str(past.get("medical_history"))
        if med_hist:
            builder.add("H", f"既往史：{med_hist}", _text_polarity(med_hist), "past_history.medical_history")

    hist = data.get("history") or {}
    if not isinstance(hist, dict):
        return

    if not _is_inactive(inactive, "history.smoking"):
        smoking = hist.get("smoking")
        if smoking is True:
            parts = ["有吸烟史"]
            if not _is_inactive(inactive, "history.pack_years") and hist.get("pack_years") is not None:
                unit = _format_unit(units, "history.pack_years") or "包年"
                parts.append(_format_number(hist["pack_years"], unit))
            if not _is_inactive(inactive, "history.quit"):
                if hist.get("quit") is True:
                    quit_text = "已戒烟"
                    if not _is_inactive(inactive, "history.quit_years") and hist.get("quit_years") is not None:
                        q_unit = _format_unit(units, "history.quit_years") or "年"
                        quit_text += f" {_format_number(hist['quit_years'], q_unit)}"
                    parts.append(quit_text)
                elif hist.get("quit") is False:
                    parts.append("未戒烟")
            builder.add("H", "，".join(parts), "positive", "history.smoking")
        elif smoking is False:
            builder.add("H", "无吸烟史", "negative", "history.smoking")

    if not _is_inactive(inactive, "history.dust"):
        dust = hist.get("dust")
        if dust is True:
            parts = ["有粉尘/职业环境暴露史"]
            if not _is_inactive(inactive, "history.dust_material"):
                mat = _nonempty_str(hist.get("dust_material"))
                if mat:
                    parts.append(f"物质：{mat}")
            if not _is_inactive(inactive, "history.dust_years") and hist.get("dust_years") is not None:
                unit = _format_unit(units, "history.dust_years") or "年"
                parts.append(f"年限：{_format_number(hist['dust_years'], unit)}")
            builder.add("H", "，".join(parts), "positive", "history.dust")
        elif dust is False:
            builder.add("H", "无粉尘/职业环境暴露史", "negative", "history.dust")

    if not _is_inactive(inactive, "history.allergy"):
        allergy = hist.get("allergy")
        if allergy is True:
            detail = (
                _nonempty_str(hist.get("allergy_details"))
                if not _is_inactive(inactive, "history.allergy_details")
                else None
            )
            text = f"有过敏史：{detail}" if detail else "有过敏史"
            builder.add("H", text, "positive", "history.allergy")
        elif allergy is False:
            builder.add("H", "无过敏史", "negative", "history.allergy")

    if not _is_inactive(inactive, "history.drug_use"):
        drug_use = hist.get("drug_use")
        if drug_use is True:
            detail = (
                _nonempty_str(hist.get("drug_names"))
                if not _is_inactive(inactive, "history.drug_names")
                else None
            )
            text = f"有相关用药史：{detail}" if detail else "有相关用药史"
            builder.add("H", text, "positive", "history.drug_use")
        elif drug_use is False:
            builder.add("H", "无相关致肺损伤或特殊用药史", "negative", "history.drug_use")

    if not _is_inactive(inactive, "history.similar_family"):
        fam = hist.get("similar_family")
        if fam is True:
            detail = (
                _nonempty_str(hist.get("family_details"))
                if not _is_inactive(inactive, "history.family_details")
                else None
            )
            text = f"有相似疾病家族史：{detail}" if detail else "有相似疾病家族史"
            builder.add("H", text, "positive", "history.similar_family")
        elif fam is False:
            builder.add("H", "无相似疾病家族史", "negative", "history.similar_family")


def _parse_signs(
    builder: _FactBuilder,
    data: dict[str, Any],
    units: dict[str, Any],
    inactive: set[str],
) -> None:
    signs = data.get("signs") or {}
    if not isinstance(signs, dict):
        return

    vital_specs = (
        ("rest_spo2", "静息指脉氧(SpO2)"),
        ("resp_rate", "呼吸频率"),
        ("heart_rate", "心率"),
    )
    for key, label in vital_specs:
        path = f"signs.{key}"
        if _is_inactive(inactive, path) or signs.get(key) is None:
            continue
        unit = _format_unit(units, path)
        builder.add("V", f"{label}：{_format_number(signs[key], unit)}", "neutral", path)

    sys_bp = None if _is_inactive(inactive, "signs.systolic_bp") else signs.get("systolic_bp")
    dia_bp = None if _is_inactive(inactive, "signs.diastolic_bp") else signs.get("diastolic_bp")
    if sys_bp is not None or dia_bp is not None:
        bp_unit = _format_unit(units, "signs.systolic_bp") or _format_unit(units, "signs.diastolic_bp") or "mmHg"
        sys_txt = _format_number(sys_bp, "") if sys_bp is not None else "未测"
        dia_txt = _format_number(dia_bp, "") if dia_bp is not None else "未测"
        builder.add("V", f"血压：{sys_txt}/{dia_txt} {bp_unit}".strip(), "neutral", "signs.systolic_bp")

    if not _is_inactive(inactive, "signs.cyanosis") and signs.get("cyanosis") is not None:
        flag = bool(signs["cyanosis"])
        builder.add("V", "存在发绀" if flag else "无发绀", "positive" if flag else "negative", "signs.cyanosis")

    if not _is_inactive(inactive, "signs.velcro") and signs.get("velcro") is not None:
        flag = bool(signs["velcro"])
        if flag:
            site = (
                _nonempty_str(signs.get("velcro_site"))
                if not _is_inactive(inactive, "signs.velcro_site")
                else None
            )
            text = f"闻及 Velcro 啰音（部位：{site}）" if site else "闻及 Velcro 啰音"
            builder.add("V", text, "positive", "signs.velcro")
        else:
            builder.add("V", "未闻及 Velcro 啰音", "negative", "signs.velcro")

    if not _is_inactive(inactive, "signs.p2") and signs.get("p2") is not None:
        flag = bool(signs["p2"])
        builder.add("V", "P2亢进" if flag else "无 P2 亢进", "positive" if flag else "negative", "signs.p2")

    if not _is_inactive(inactive, "signs.clubbing") and signs.get("clubbing") is not None:
        flag = bool(signs["clubbing"])
        builder.add("V", "存在杵状指" if flag else "无杵状指", "positive" if flag else "negative", "signs.clubbing")

    if not _is_inactive(inactive, "signs.signs_other"):
        other = _nonempty_str(signs.get("signs_other"))
        if other:
            builder.add("V", f"其他体征：{other}", _text_polarity(other), "signs.signs_other")


def _parse_lung_function(
    builder: _FactBuilder,
    data: dict[str, Any],
    units: dict[str, Any],
    inactive: set[str],
) -> None:
    pft = data.get("lung_function") or {}
    if not isinstance(pft, dict):
        return

    specs = (
        ("pft_date", "肺功能检测日期"),
        ("fvc_value", "FVC"),
        ("fvc_predicted_pct", "FVC占预计值"),
        ("dlco_value", "DLCO"),
        ("dlco_predicted_pct", "DLCO占预计值"),
        ("tlc_value", "TLC"),
        ("tlc_predicted_pct", "TLC占预计值"),
    )
    parts: list[str] = []
    for key, label in specs:
        path = f"lung_function.{key}"
        if _is_inactive(inactive, path) or pft.get(key) is None:
            continue
        formatted = _format_measurement(pft[key], _format_unit(units, path))
        if formatted:
            parts.append(f"{label} {formatted}")
    if parts:
        builder.add("P", "肺功能：" + "，".join(parts), "neutral", "lung_function")


def _parse_echo(
    builder: _FactBuilder,
    data: dict[str, Any],
    inactive: set[str],
) -> None:
    echo = data.get("echo") or {}
    if not isinstance(echo, dict):
        return

    if not _is_inactive(inactive, "echo.echo_ph") and echo.get("echo_ph") is not None:
        flag = bool(echo["echo_ph"])
        builder.add(
            "E",
            "心脏超声提示肺动脉高压" if flag else "心脏超声未提示肺动脉高压",
            "positive" if flag else "negative",
            "echo.echo_ph",
        )
    if not _is_inactive(inactive, "echo.right_heart_enlargement") and echo.get("right_heart_enlargement") is not None:
        flag = bool(echo["right_heart_enlargement"])
        builder.add(
            "E",
            "心脏超声提示右心扩大" if flag else "心脏超声未提示右心扩大",
            "positive" if flag else "negative",
            "echo.right_heart_enlargement",
        )
    if not _is_inactive(inactive, "echo.echo_other"):
        other = _nonempty_str(echo.get("echo_other"))
        if other:
            builder.add("E", f"心脏超声其他所见：{other}", _text_polarity(other), "echo.echo_other")


def _parse_labs(
    builder: _FactBuilder,
    data: dict[str, Any],
    units: dict[str, Any],
    inactive: set[str],
) -> None:
    lab = data.get("lab") or {}
    if not isinstance(lab, dict):
        return

    for key, label in _LAB_GENERAL_LABELS:
        path = f"lab.{key}"
        if _is_inactive(inactive, path) or lab.get(key) is None:
            continue
        formatted = _format_measurement(lab[key], _format_unit(units, path))
        if formatted:
            measurement = Measurement.model_validate(lab[key]) if isinstance(lab[key], dict) else None
            builder.add("L", f"{label}：{formatted}", "neutral", path, measurement)

    if not _is_inactive(inactive, "lab.pathogen"):
        pathogen = _nonempty_str(lab.get("pathogen"))
        if pathogen:
            builder.add("L", f"病原学检测：{pathogen}", _text_polarity(pathogen), "lab.pathogen")

    if not _is_inactive(inactive, "lab.allergen_test") and lab.get("allergen_test") is not None:
        flag = bool(lab["allergen_test"])
        if flag:
            detail = (
                _nonempty_str(lab.get("allergen_details"))
                if not _is_inactive(inactive, "lab.allergen_details")
                else None
            )
            text = f"过敏原检测阳性：{detail}" if detail else "过敏原检测阳性"
            builder.add("L", text, "positive", "lab.allergen_test")
        else:
            builder.add("L", "过敏原检测阴性", "negative", "lab.allergen_test")

    for extra_key, extra_label in (
        ("chemistry_other", "其他生化检测"),
        ("tumor_other", "其他肿瘤标志物"),
        ("lab_other", "其他实验室检查"),
    ):
        path = f"lab.{extra_key}"
        if not _is_inactive(inactive, path):
            text = _nonempty_str(lab.get(extra_key))
            if text:
                builder.add("L", f"{extra_label}：{text}", _text_polarity(text), path)

    for bool_key, detail_key, label in _RHEUM_BOOL_SPECS:
        path = f"lab.{bool_key}"
        if _is_inactive(inactive, path) or lab.get(bool_key) is None:
            continue
        flag = bool(lab[bool_key])
        if flag:
            detail = (
                _nonempty_str(lab.get(detail_key))
                if not _is_inactive(inactive, f"lab.{detail_key}")
                else None
            )
            text = f"{label}阳性：{detail}" if detail else f"{label}阳性"
            builder.add("R", text, "positive", path)
        else:
            builder.add("R", f"{label}阴性", "negative", path)

    if not _is_inactive(inactive, "lab.rheum_other"):
        rheum_other = _nonempty_str(lab.get("rheum_other"))
        if rheum_other:
            builder.add("R", f"其他风湿免疫指标：{rheum_other}", _text_polarity(rheum_other), "lab.rheum_other")


_THORACIC_SITE = re.compile(
    r"肺(?:组织|泡|间质|实质|活检|叶|段|穿刺|切除)|[左右]肺|纵隔|经支气管|"
    r"(?<![a-z])(?:TBLC|TBLB|EBUS|SLB|lung|mediastin[a-z]*)(?![a-z])", re.I,
)
_NO_REPORT = re.compile(
    r"(?:未做|未查|未送检|未行活检|无报告|不详|未提供|未知|无结果|未取材|暂未行|暂缺|未获取|"
    r"未收到|待定|未取得)(?:病理)?(?:结果|报告)?$"
)
_SAMPLE_ONLY = re.compile(
    r"(?:活检|穿刺|取材|已送检|已回报|已完成|已做|已行|肺组织|[左右]肺(?:[上中下]叶)?|"
    r"纵隔(?:淋巴结)?|TBLC|TBLB|EBUS|SLB)[:：]?$", re.I,
)


def _parse_pathology(builder: _FactBuilder, data: dict[str, Any]) -> list[ClinicalFact]:
    """标记送检状态与已回报正文。体现在两个去向的事实共享同一编号空间。"""
    biopsy = data.get("biopsy", {})
    if biopsy.get("biopsy_done") is False:
        builder.add("B", "记录未行组织活检", "negative", "biopsy.biopsy_done")
    if biopsy.get("biopsy_done") is not True:
        return []
    result = _nonempty_str(biopsy.get("biopsy_result"))
    if not result:
        return []
    path = "biopsy.biopsy_result"
    # 只拆出括号里的状态，保留部位和所见本身的括注。
    def split_status(match: re.Match[str]) -> str:
        note = match[1].strip()
        if _text_polarity(note) == "pending" or _NO_REPORT.search(note):
            return f"，{note}，"
        return match[0]

    text = re.sub(r"[（(]([^（）()]+)[）)]", split_status, result)
    parts = [part.strip() for part in re.split(r"[，,；;。\n]+", text) if part.strip()]
    waiting = [part for part in parts if _text_polarity(part) == "pending"]
    body = [part for part in parts if part not in waiting and not _NO_REPORT.search(part)
            and part not in {"无", "-", "已回报", "已取材"}]
    # 仅写部位、操作或送检过程，不构成可独立阅片的报告。
    if all(_SAMPLE_ONLY.search(part) for part in body):
        body = []
    reports = []
    if body:
        # 取材部位可能仅出现在紧邻正文的送检说明里，不能因此把报告投向临床初评。
        for part in parts[:parts.index(body[0])]:
            if part in waiting and part.endswith("已送检") and _THORACIC_SITE.search(part):
                waiting.remove(part)
                body.insert(0, part.removesuffix("已送检"))
        text = "，".join(body)
        builder.add(
            "B", f"组织活检病理结果：{text}", _text_polarity(text), path,
            destination=reports if _THORACIC_SITE.search(text) else None,
        )
    # 单独的“已送检”可以描述已回报正文的取材经过。具名追加项目仍须追踪。
    pending = [x for x in waiting if not body or x != "已送检"]
    if pending:
        details = "，".join(pending) if body else result
        builder.add("B", f"组织活检待回报：{details}", "pending", path)
    return reports


def parse_ild_record(case_input: CaseInput) -> StructuredCaseRecord:
    """将 ild-record/3.1 JSON 确定性解析为脱敏结构化中间记录。"""
    payload = case_input.record_json
    if not isinstance(payload, dict):
        raise ValueError("CaseInput.record_json 必须是字典对象")

    schema_version = payload.get("schema")
    if schema_version != SUPPORTED_SCHEMA:
        raise ValueError(
            f"不支持的病例 JSON schema: {schema_version!r}（仅支持 {SUPPORTED_SCHEMA!r}）"
        )

    data = payload.get("data")
    if not isinstance(data, dict):
        raise ValueError("ild-record/3.1 JSON 缺少有效的 data 字典")

    if payload.get("invalid_inputs"):
        raise ValueError("病例存在未修正的 invalid_inputs")
    units = payload.get("units", {})
    if not isinstance(units, dict):
        raise ValueError("units 必须为字典")
    for key in ("inactive", "missing"):
        paths = payload.get(key, [])
        if not isinstance(paths, list) or any(not isinstance(x, str) for x in paths):
            raise ValueError(f"{key} 必须是字段路径列表")
    inactive = set(payload.get("inactive", []))
    missing_list = payload.get("missing", [])
    # 在读取任何事实之前去除不适用的值，包括主诉和人口学字段。
    active = {}
    for section in (*_BOOLEAN_FIELDS, "demographics", "complaint", "past_history", "lung_function"):
        block = data.get(section)
        if block is None or section in inactive:
            continue
        if not isinstance(block, dict):
            raise ValueError(f"{section} 必须为对象")
        active[section] = {k: v for k, v in block.items() if f"{section}.{k}" not in inactive}
        for key in _BOOLEAN_FIELDS.get(section, ()):
            v = active[section].get(key)
            if v is not None and not isinstance(v, bool):
                raise ValueError(f"{section}.{key} 必须为布尔值或 null")
    data = active
    base_anchors = _parse_demographics(data, units)
    builder = _FactBuilder()
    chief_complaint = _parse_symptoms(builder, data, units, inactive)
    _parse_history(builder, data, units, inactive)
    _parse_signs(builder, data, units, inactive)
    _parse_lung_function(builder, data, units, inactive)
    _parse_echo(builder, data, inactive)
    _parse_labs(builder, data, units, inactive)
    pathology_facts = _parse_pathology(builder, data)
    # 只核销已经进入视图的来源。组合肺功能仍按具体指标核对。
    present = {f.source_field for f in (*builder.facts, *pathology_facts)}
    for key in _LUNG_FUNCTION_MISSING_SUBKEYS:
        value = data.get("lung_function", {}).get(key)
        if _format_measurement(value, ""):
            present.add(f"lung_function.{key}")
    if base_anchors.age:
        present.add("demographics.age")
    if base_anchors.sex:
        present.add("demographics.sex")
    biopsy_done = data.get("biopsy", {}).get("biopsy_done")
    if biopsy_done is True:
        present.add("biopsy.biopsy_done")
        missing_list = [*missing_list, "biopsy.biopsy_result"]
    elif biopsy_done is False:
        missing_list = [x for x in missing_list if x != "biopsy.biopsy_result"]
    missing_list = [x for x in missing_list if x not in present]
    missing_fields = _format_missing_fields(missing_list, inactive)

    record = StructuredCaseRecord(
        case_id=case_input.case_id,
        schema_version=schema_version,
        base_anchors=base_anchors,
        chief_complaint=chief_complaint,
        clinical_facts=builder.facts,
        missing_fields=missing_fields,
        pathology_facts=pathology_facts,
    )

    registration = payload["data"].get("registration") or {}
    if not isinstance(registration, dict):
        raise ValueError("registration 必须为对象")
    # 只检查将要呈现的内容，避免把编号哈希、字段名与数值片段误判为登记号。
    serialized = "\n".join([
        record.base_anchors.age or "", record.base_anchors.sex or "", record.chief_complaint,
        *record.missing_fields, *(f.content for f in (*record.clinical_facts, *record.pathology_facts)),
    ])
    for key in ("patient_name", "registration_number"):
        identifier = str(registration.get(key) or "").strip()
        pattern = re.escape(identifier)
        if identifier.isdigit():
            pattern = rf"(?<!\d){pattern}(?!\d)"
        if identifier and re.search(pattern, serialized, re.IGNORECASE):
            raise ValueError("脱敏后仍检测到登记身份信息，请核对输入")
    return record
