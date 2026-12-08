"""共享 LLM 调用层：pydantic-ai 模型构建的唯一入口。"""

from llm.client import create_model

__all__ = ["create_model"]
