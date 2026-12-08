"""pydantic-ai 模型客户端的唯一构建入口。"""

from __future__ import annotations

from openai import AsyncOpenAI
from pydantic_ai.models.openai import OpenAIChatModel, OpenAIResponsesModel
from pydantic_ai.providers.openai import OpenAIProvider

from configs.llm_config import LLMConfig, load_llm_config


def create_model(
    config: LLMConfig | None = None,
    *,
    role: str | None = None,
) -> tuple[OpenAIChatModel | OpenAIResponsesModel, LLMConfig]:
    """按已解析配置或角色名构建 pydantic-ai 模型，并返回 (model, 生效配置)。"""
    if config is not None:
        cfg = config
    elif role:
        cfg = load_llm_config(role)
    else:
        raise ValueError("必须提供 config 或 role 之一")

    openai_client = AsyncOpenAI(
        api_key=cfg.api_key,
        base_url=cfg.base_url,
        timeout=cfg.timeout,
        max_retries=cfg.max_retries,
    )
    provider = OpenAIProvider(openai_client=openai_client)
    profile = provider.model_profile(cfg.model)
    if profile and profile.get("openai_chat_function_tools_require_reasoning_off", False):
        model: OpenAIChatModel | OpenAIResponsesModel = OpenAIResponsesModel(
            cfg.model, provider=provider
        )
    else:
        model = OpenAIChatModel(cfg.model, provider=provider)
    return model, cfg
