"""临床纪要的文字边界。原始病史与事实不经此过滤。"""

import re


# 限于可明确识别的研究字段及给药格式。剂量正确性和语义仍需临床复核。
_INTERNAL = re.compile(
    r"metacognition-\d+|ablation_mode|元认知|独立监控|行动后果比较|消融组|监控反馈|"
    r"(?<![A-Za-z])Stage\s*[123](?!\d)", re.I,
)
_DOSE = re.compile(
    r"\d(?:\.\d+)?\s*(?:m[gL]|[μu]g|毫克|微克|片|粒)\s*"
    r"(?:/(?:d\b|天|日|次|kg)|[，,、 ]*?(?:口服|静滴|静脉|每日|每晚|bid\b|qd\b|tid\b))", re.I,
)


def check_clinical_text(text: str, *, medication: bool = False) -> None:
    if _INTERNAL.search(text):
        raise ValueError("临床正文包含研究流程或内部决策分级")
    if not medication and _DOSE.search(text):
        raise ValueError("不得在结构化逐药方案外提供给药安排")
