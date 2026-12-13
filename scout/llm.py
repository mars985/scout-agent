"""Creates the chat model from LLM_MODEL, e.g. "google_genai:gemini-3.8-flash"."""

from functools import cache

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import Runnable
from pydantic import BaseModel

from scout.config import load_settings


@cache
def get_llm() -> BaseChatModel:
    return init_chat_model(load_settings().llm_model)


def structured_llm(schema: type[BaseModel]) -> Runnable:
    """A model that returns an instance of `schema`, retried if the call or the output fails."""
    return (
        get_llm()
        .with_structured_output(schema, method="json_schema")
        .with_retry(stop_after_attempt=3)
    )
