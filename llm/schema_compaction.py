"""只在已使用本地引用的出站工具契约内合并相同的字符串约束。"""

from collections import defaultdict
from copy import deepcopy
from dataclasses import replace
import json

from pydantic_ai.models import ModelRequestParameters


def _children(node):
    """只遍历子契约。default、examples 等携带的数据即使形似契约也不能改写。"""
    for name in ("properties", "$defs"):
        mapping = node.get(name, {})
        for key in mapping:
            yield mapping, key
    for name in ("items", "additionalProperties"):
        if name in node:
            yield node, name
    for name in ("anyOf", "oneOf", "allOf"):
        options = node.get(name, [])
        for index in range(len(options)):
            yield options, index


def _encode(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _shareable(node):
    # 阅片表中多个所见有完全相同的可空说明。只合并无嵌套引用的完整字段。
    if "anyOf" in node:
        return (node.keys() <= {"anyOf", "description", "default"}
                and node["anyOf"] == [{"type": "string"}, {"type": "null"}])
    return (node.get("type") == "string" and node.get("enum")
            and node.keys() <= {"type", "enum", "minLength", "maxLength", "description"}
            and all(isinstance(value, str) for value in node["enum"]))


def compact_schema(schema: dict) -> dict:
    """共享整个叶节点，保留值序、长度约束和说明。不引入新的引用方言。"""
    if not schema.get("$defs") or "$id" in schema or "$ref" in schema:
        return schema
    result = deepcopy(schema)
    definitions = result["$defs"]
    groups = defaultdict(list)
    uses_refs = False
    stack = list(_children(result))
    while stack:
        parent, key = stack.pop()
        node = parent[key]
        if not isinstance(node, dict):
            continue
        if "$id" in node or "$defs" in node:
            return schema  # 嵌套命名空间不在本项目的扁平引用范围内。
        if "$ref" in node:
            ref = node["$ref"]
            if not ref.startswith("#/$defs/") or ref.removeprefix("#/$defs/") not in definitions:
                return schema
            uses_refs = True
        if parent is not definitions and _shareable(node):
            groups[_encode(node)].append((parent, key))
        else:
            stack.extend(_children(node))

    if not uses_refs:
        return schema
    for index, (encoded, slots) in enumerate(groups.items()):
        if len(slots) < 2:
            continue
        name = f"Text{index}"
        ref = {"$ref": f"#/$defs/{name}"}
        # 新定义（含键和分隔符）与所有引用的总长度必须小于原有的内联内容。
        saving = len(slots) * (len(encoded) - len(_encode(ref)))
        if name in definitions or saving <= len(encoded) + len(_encode(name)) + 2:
            continue
        first, key = slots[0]
        definitions[name] = first[key]
        for parent, key in slots:
            parent[key] = ref
    return result if len(definitions) > len(schema["$defs"]) else schema


def compact_output_tools(params: ModelRequestParameters) -> ModelRequestParameters:
    """保留 SDK 已判定的 strict 值、可用工具及本地校验契约。"""
    return replace(params, output_tools=[
        replace(tool, parameters_json_schema=compact_schema(tool.parameters_json_schema))
        for tool in params.output_tools
    ])
