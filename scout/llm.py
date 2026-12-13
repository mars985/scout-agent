"""Creates the chat models from LLM_MODEL and, optionally, LLM_FALLBACK_MODEL."""

from collections.abc import Callable
from functools import cache

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool
from pydantic import BaseModel

from scout.config import load_settings

ATTEMPTS_PER_MODEL = 3


@cache
def get_llm() -> BaseChatModel:
    return init_chat_model(load_settings().llm_model)


@cache
def get_fallback_llm() -> BaseChatModel | None:
    name = load_settings().llm_fallback_model
    return init_chat_model(name) if name else None


def structured_llm(schema: type[BaseModel]) -> Runnable:
    """A model that returns an instance of `schema`."""
    return _with_fallback(lambda model: model.with_structured_output(schema, method="json_schema"))


def tool_llm(tools: list[BaseTool]) -> Runnable:
    """A model that can ask for the given tools to be called."""
    return _with_fallback(lambda model: model.bind_tools(tools))


def _with_fallback(setup: Callable[[BaseChatModel], Runnable]) -> Runnable:
    """Retry the main model, and if it still fails (e.g. out of quota), try the fallback model the same way.

    `setup` is applied to each model separately, because structured output and tool binding
    work differently from one provider to another.
    """
    runnable = setup(get_llm()).with_retry(stop_after_attempt=ATTEMPTS_PER_MODEL)
    fallback = get_fallback_llm()
    if fallback is None:
        return runnable
    return runnable.with_fallbacks([setup(fallback).with_retry(stop_after_attempt=ATTEMPTS_PER_MODEL)])
