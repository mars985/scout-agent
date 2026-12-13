import pytest
from langchain_core.runnables import RunnableLambda

from scout import llm


def out_of_quota(_):
    raise RuntimeError("429 RESOURCE_EXHAUSTED")


@pytest.fixture
def models(monkeypatch):
    """Replace both models with plain functions; `setup` in these tests passes them through unchanged."""
    chosen = {}
    monkeypatch.setattr(llm, "ATTEMPTS_PER_MODEL", 1)  # no retry delays in tests
    monkeypatch.setattr(llm, "get_llm", lambda: chosen["main"])
    monkeypatch.setattr(llm, "get_fallback_llm", lambda: chosen.get("fallback"))
    return chosen


def test_fallback_answers_when_the_main_model_fails(models):
    models["main"] = RunnableLambda(out_of_quota)
    models["fallback"] = RunnableLambda(lambda _: "from fallback")
    assert llm._with_fallback(lambda model: model).invoke("hi") == "from fallback"


def test_fallback_is_not_used_when_the_main_model_works(models):
    models["main"] = RunnableLambda(lambda _: "from main")
    models["fallback"] = RunnableLambda(out_of_quota)
    assert llm._with_fallback(lambda model: model).invoke("hi") == "from main"


def test_without_a_fallback_the_error_is_raised(models):
    models["main"] = RunnableLambda(out_of_quota)
    with pytest.raises(RuntimeError, match="RESOURCE_EXHAUSTED"):
        llm._with_fallback(lambda model: model).invoke("hi")
