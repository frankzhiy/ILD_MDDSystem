"""同一组候选的鉴别证据。医学解释由模型给出，程序只验证来源、覆盖和排序一致性。"""
from __future__ import annotations

import re
from itertools import combinations
from typing import Annotated, get_args

from pydantic import BaseModel, Field, StringConstraints, model_validator

from schemas.radiology_reading import HRCTPattern

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class PairComparison(BaseModel, extra="forbid"):
    left: Text = Field(description="候选原名，影像模式只填 P1/P2/P3。")
    right: Text
    common_ids: list[Text] = Field(default_factory=list, description="双方均相容的已核实事实，不能单独决定排序。")
    left_ids: list[Text] = Field(default_factory=list, description="让左项优先的鉴别依据，含右项的实际反证。")
    right_ids: list[Text] = Field(default_factory=list, description="让右项优先的鉴别依据，含左项的实际反证。")
    unexplained_ids: list[Text] = Field(default_factory=list, description="均未解释的已知事实。")
    unresolved: list[Text] = Field(default_factory=list, description="待核实条件或仍无法判断的部分。")
    preferred: Text | None = Field(description="优先者原名或编号，无法区分或可并存则空。")
    coexisting: bool = Field(default=False, description="两项为有事实依据的独立并存诊断，不用于拼接影像模式。")
    rationale: Text = Field(description="结合相反证据、成立条件、额外假设和解释范围逐对说明取舍。")
    reconsider_if: Text = Field(description="什么条件变化需要重新比较。")

    @property
    def fact_ids(self) -> list[str]:
        return self.common_ids + self.left_ids + self.right_ids + self.unexplained_ids

    @property
    def decisive(self) -> list[str]:
        if not self.preferred:
            return []
        return self.left_ids if self.preferred == self.left else self.right_ids

    @model_validator(mode="after")
    def consistent(self):
        if self.left == self.right or self.preferred not in (self.left, self.right, None):
            raise ValueError("只能在两个不同候选之间比较")
        if len(self.fact_ids) != len(set(self.fact_ids)):
            raise ValueError("同一事实不可重复计入共同、区分或未解释依据")
        if self.preferred and (not self.decisive or self.coexisting):
            raise ValueError("改排或优先必须有区分依据，并存不能作为优先理由")
        if self.preferred is None and not self.coexisting and not self.unresolved:
            raise ValueError("未分出优先时须说明未决条件")
        return self


def check_pairs(names, pairs, available=None):
    """完整覆盖无序对；已有顺序须与每条有向优先关系一致，因此不允许循环。"""
    order = {name: i for i, name in enumerate(names)}
    if len(order) != len(names):
        raise ValueError("候选名称不能重复")
    expected = {frozenset(pair) for pair in combinations(names, 2)}
    for pair in pairs:
        key = frozenset((pair.left, pair.right))
        if key not in expected:
            raise ValueError("候选对重复或超出候选范围")
        expected.remove(key)
        if available is not None and not set(pair.fact_ids) <= set(available):
            raise ValueError("比较证据须来自当前可用的真实事实，不能引用待回报或不可见资料")
        if pair.preferred and order[pair.preferred] != min(order[n] for n in key):
            raise ValueError("候选排序与逐对比较矛盾，须回查鉴别证据、循环关系与反证")
    if expected:
        raise ValueError("缺少候选间的两两比较，逐对填写比较理由与反转条件")


# 模式词表从唯一的结构化契约派生。自由文本只核对明确提名，最终选择始终按编号验证。
_ALIASES = {
    "普通型间质性肺炎": "UIP", "寻常型间质性肺炎": "UIP", "非特异性间质性肺炎": "NSIP",
    "支气管中心性间质性肺炎": "BIP", "机化性肺炎模式": "OP", "弥漫性肺泡损伤模式": "DAD",
    "淋巴细胞性间质性肺炎模式": "LIP", "RB-ILD": "RB-ILD/AMP", "PROBABLEUIP": "可能UIP",
}
for _label in get_args(HRCTPattern):
    if _label != "混合型":
        _short = _label.removesuffix("型")
        if _short.endswith("模式") and _short[:-2].isascii():
            _short = _short[:-2]
        _ALIASES[_short] = _short
_PATTERN = re.compile(
    r"(?<![a-z])(?:" + "|".join(re.escape(k) for k in sorted(_ALIASES, key=len, reverse=True))
    + r")(?![a-z])", re.I,
)
_PATTERN_ID = re.compile(r"(?<![a-z])P(\d+)(?![a-z0-9])", re.I)


def _terms(text: str):
    text = re.sub(r"(可能|probable)\s+(?=UIP)", r"\1", text, flags=re.I)
    return [_ALIASES[match.upper()] for match in _PATTERN.findall(text)]


def pattern_mentions(text: str) -> set[str]:
    return set(_terms(text))


def check_pattern_question(text: str, candidates) -> None:
    """允许问征象和原有候选，不借自由文本塞入新模式或拆拼混合型。"""
    labels = [pattern_mentions(candidate.label) for candidate in candidates]
    ids = _PATTERN_ID.findall(text)
    if any(n not in {str(i) for i in range(1, len(labels) + 1)} for n in ids):
        raise ValueError("只能引用已提名的影像候选编号")
    if len(set(ids)) > 1 and re.search(r"混合型|混合模式", text) and not pattern_mentions(text):
        raise ValueError("不可将独立候选拼接为新的混合模式")
    if re.search(r"(?<![a-z])P\d+\s*[+＋]\s*P\d+", text, re.I):
        raise ValueError("不可将独立候选拼接为新的混合模式")
    mentions = pattern_mentions(text)
    if not mentions:
        return
    # 整项混合候选可以与另一项比较。先匹配整项，再检查单独出现的名称。
    if mentions in labels and (len(mentions) == 1 or re.search(r"[+＋]|混合", text)):
        return
    if re.search(r"[+＋]|混合型|混合模式", text):
        parts = re.split(r"与|相比|还是|相较|和|、|，|,|；|或|\bvs\.?\b", text, flags=re.I)
        if any(pattern_mentions(part) and pattern_mentions(part) not in labels for part in parts):
            raise ValueError("不可将独立候选拼接为新的混合模式")
    elif any({term} not in labels for term in mentions):
        raise ValueError("影像模式限于初评完整候选，可中立询问新增客观征象")


def validate_diagnoses(stage, conclusions, pairs, opposing, admission, *, facts=None, **context):
    """同时校验相对排序及绝对准入。相对领先不自动升级，阴性和缺失不能互换。"""
    from schemas.admission import validate_admission

    names = [c.diagnosis for c in conclusions if c.priority != "phenotype"]
    check_pairs(names, pairs, facts)
    if set(opposing) - set(names):
        raise ValueError("反证须绑定当前病因候选原名")
    if facts is not None and any(set(ids) - set(facts) for ids in opposing.values()):
        raise ValueError("反证须来自当前可见事实")
    support = {c.diagnosis: set(c.supporting_fact_ids) for c in conclusions if c.priority != "phenotype"}
    winners = {}
    coexistence = []
    objections = {k: set(v) for k, v in opposing.items()}
    for pair in pairs:
        if pair.coexisting:
            if stage == 3 and not (support[pair.left].intersection(pair.left_ids)
                                   and support[pair.right].intersection(pair.right_ids)):
                raise ValueError("并存病因须逐方指出该诊断独有的患者依据，不能只靠共同相容事实")
            coexistence.append((pair.left, pair.right))
        elif pair.preferred:
            other = pair.right if pair.preferred == pair.left else pair.left
            winners[pair.preferred, other] = pair.decisive
    validate_admission(stage, admission, conclusions, facts=facts, opposing=objections,
                       comparisons=winners, coexisting=coexistence, **context)
