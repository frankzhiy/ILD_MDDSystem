"""通过 pydantic-ai 从大病历文本抽取 IntakeRecord。"""

from __future__ import annotations

from pathlib import Path

from pydantic_ai import Agent
from pydantic_ai.models import Model

from configs.llm_config import LLMConfig, LLMParams, load_llm_config, load_llm_params
from intake.cache import read_cached, write_cached
from llm.client import create_model
from schemas.case_views import CaseInput, IntakeRecord

_PROMPT_PATH = Path(__file__).resolve().parent / "prompt.md"


def _load_system_prompt() -> str:
    """读取病历抽取系统提示词；输出 Schema 由 pydantic-ai 自动注入。"""
    return _PROMPT_PATH.read_text(encoding="utf-8").strip()


def extract_intake_record(
    case_input: CaseInput,
    *,
    model: Model | None = None,
    config: LLMConfig | LLMParams | None = None,
    cache_dir: Path | None = None,
    force_refresh: bool = False,
) -> IntakeRecord:
    """调用 pydantic-ai Agent 抽取 IntakeRecord（可选逐病例缓存）。"""
    if cache_dir is not None and not force_refresh:
        cached = read_cached(cache_dir, case_input.case_id)
        if cached is not None:
            return cached

    if model is None:
        if isinstance(config, LLMConfig):
            model, params = create_model(config)
        else:
            overrides = config.model_dump() if config is not None else {}
            model, params = create_model(load_llm_config("intake", **overrides))
    else:
        params = config if config is not None else load_llm_params("intake")

    agent = Agent(
        model=model,
        output_type=IntakeRecord,
        system_prompt=_load_system_prompt(),
    )
    result = agent.run_sync(
        f"case_id: {case_input.case_id}\n\n{case_input.raw_text}",
        model_settings=params.model_settings(),
    )
    intake = result.output.model_copy(update={"case_id": case_input.case_id})

    if cache_dir is not None:
        write_cached(cache_dir, intake)

    return intake
