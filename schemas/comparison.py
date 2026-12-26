"""同一组候选的鉴别证据。医学解释由模型给出，程序只验证来源、覆盖和排序一致性。"""
from __future__ import annotations

import re
from collections import Counter
from itertools import combinations
from typing import Annotated, get_args

from pydantic import BaseModel, Field, StringConstraints, model_validator

from schemas.radiology_reading import HRCTPattern

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class PairComparison(BaseModel, extra="forbid"):
    """所有候选两两比较一次，包括次要候选之间的比较。三项三对，四项六对。纠错时提交完整结果。同一编号在本对的 common_ids、left_ids、right_ids、unexplained_ids 中只能出现一次。先挑鉴别事实，再列其余共同相容和未解释的事实。"""
    left: Text = Field(description="照抄第一项完整名称，不添加解释。影像模式只填 P1/P2/P3。")
    right: Text = Field(description="照抄另一项完整名称或影像编号，沿用原标点。")
    common_ids: list[Text] = Field(default_factory=list, description="双方均相容的已核实事实，不能单独决定排序。")
    left_ids: list[Text] = Field(default_factory=list, description="让左项优先的鉴别依据，含右项的实际反证。")
    right_ids: list[Text] = Field(default_factory=list, description="让右项优先的鉴别依据，含左项的实际反证。")
    unexplained_ids: list[Text] = Field(default_factory=list, description="均未解释的已知事实。")
    unresolved: list[Text] = Field(default_factory=list, description="待核实条件或仍无法判断的部分。")
    preferred: str | None = Field(description="优先者须与排序一致，照抄 left 或 right 的完整名称。无法区分或可并存则填 null。")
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
        self.preferred = (self.preferred or "").strip() or None
        if self.left == self.right or self.preferred not in (self.left, self.right, None):
            raise ValueError(f"只能在两个不同候选之间比较，核对 {self.left}、{self.right} 和 preferred={self.preferred}")
        duplicates = [fid for fid, n in Counter(self.fact_ids).items() if n > 1]
        if duplicates:
            raise ValueError(f"{self.left} 与 {self.right} 重复引用 {duplicates}。每个编号只归入一类，保留其他候选对")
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
    expected = {frozenset(pair): pair for pair in combinations(names, 2)}
    for pair in pairs:
        key = frozenset((pair.left, pair.right))
        if key not in expected:
            raise ValueError(f"候选对重复或超出候选范围：{pair.left}、{pair.right}。请沿用原名 {list(order)}")
        del expected[key]
        if available is not None and not set(pair.fact_ids) <= set(available):
            raise ValueError("比较证据须来自当前可用的真实事实，不能引用待回报或不可见资料")
        if pair.preferred and order[pair.preferred] != min(order[n] for n in key):
            raise ValueError(f"{pair.left} 与 {pair.right} 的候选排序与逐对比较矛盾，优先项 {pair.preferred} 排在后面。须回查鉴别证据、循环关系与反证")
    if expected:
        raise ValueError(f"缺少候选间的两两比较 {list(expected.values())}。保留已有比较，补全后提交完整结果")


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
# 影像定量的百分位径与模式代号共用字母 P。仅把带实测口径的写法当测量。
_PERCENTILE_DIAMETER = re.compile(r"(?<![a-z])P[1-9]\d(?=\s*(?:分别)?[约为:：=\s]*\d[\d./、\s]*(?:mm|毫米))", re.I)


def _groups(text: str, token: re.Pattern):
    """只合并相邻且明确组合的提名。其他部位出现的“混合型”可能描述不同征象。"""
    parts = []
    end = 0
    for match in token.finditer(text):
        between = text[end:match.start()].strip()
        joined = re.fullmatch(r"(?:型|模式)?\s*(?:[+＋]|合并)", between) or (
            re.fullmatch(r"(?:型|模式)?\s*[和与、]", between)
            and re.match(r"\s*(?:型|模式)?\s*的混合(?:型|模式)", text[match.end():])
        )
        if parts and not joined:
            yield parts
            parts = []
        parts.append(match[0].upper())
        end = match.end()
    if parts:
        yield parts


def _patterns(text: str):
    text = re.sub(r"(可能|probable)\s+(?=UIP)", r"\1", text, flags=re.I)
    for group in _groups(text, _PATTERN):
        yield {_ALIASES[name] for name in group}


def pattern_mentions(text: str) -> set[str]:
    return set().union(*_patterns(text))


def check_pattern_question(text: str, candidates) -> None:
    """允许问征象和原有候选，不借自由文本塞入新模式或拆拼混合型。"""
    labels = [pattern_mentions(candidate.label) for candidate in candidates]
    ids = list(_groups(_PERCENTILE_DIAMETER.sub("", text), _PATTERN_ID))
    named = list(_patterns(text))
    if not labels:
        if ids or named:
            raise ValueError("当前无可引用的初评完整候选。只问或描述具体征象，省略模式名称与影像候选编号。")
        return
    valid_ids = {f"P{i}" for i in range(1, len(labels) + 1)}
    for group in ids:
        if len(group) > 1:
            raise ValueError("不可将独立候选拼接为新的混合模式")
        if group[0] not in valid_ids:
            raise ValueError(f"只能引用已提名的影像候选编号，本次有 {len(labels)} 项，收到 {group[0]}。测量请写明单位和统计量全称")
    for item in named:
        if item not in labels:
            raise ValueError(f"影像模式限于初评完整候选。{' + '.join(sorted(item))} 不是单独候选，请用原编号指代整项，或只写客观征象")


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
