"""会诊协议与分组定义。"""
from dataclasses import dataclass
from typing import Literal, get_args

ProtocolId = Literal["metacognition-2"]
PROTOCOL, = get_args(ProtocolId)
AblationMode = Literal["usual", "base", "feedback", "compare", "full"]


@dataclass(frozen=True)
class Group:
    title: str
    feedback: bool = False
    compare: bool = False
    usual: bool = False


GROUPS: dict[AblationMode, Group] = {
    "usual": Group("常规", usual=True),
    "base": Group("基础"),
    "feedback": Group("反馈", feedback=True),
    "compare": Group("行动比较", compare=True),
    "full": Group("完整", feedback=True, compare=True),
}
assert tuple(GROUPS) == get_args(AblationMode)

# journal 还须同时处于工作流显式开启的 shared_calls() 上下文。
SHARED_CALLS = frozenset({
    "radiology", "pulmonology", "rheumatology", "pathology",
    "chair:synthesis:1", "independent:review:1",
})
