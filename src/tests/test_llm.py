"""Unit tests for llm (LiteLLM and LangChain are mocked; no model calls)."""

import logging
from collections.abc import Iterator
from unittest.mock import MagicMock

import litellm
import pytest

import llm
from app import config


@pytest.fixture(autouse=True)
def configured(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Give every test known model settings and a fresh router cache."""
    for name, value in {
        "LLM_MODEL_NAME": "gemini-test",
        "FALLBACK_MODEL_NAME": "fallback-test",
        "PROJECT_ID": "test-project",
        "LOCATION": "test-location",
        "GROQ_API_KEY": "groq-test-key",
    }.items():
        monkeypatch.setattr(config, name, value, raising=False)
    llm._get_router.cache_clear()
    yield
    llm._get_router.cache_clear()


@pytest.fixture
def router_class(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """Replace litellm's Router."""
    mock = MagicMock()
    monkeypatch.setattr(llm, "Router", mock)
    return mock


def test_router_serves_vertex_primary_and_groq_fallback(
    router_class: MagicMock,
) -> None:
    """The model list wires Gemini on Vertex first and Groq second."""
    llm._get_router()

    kwargs = router_class.call_args.kwargs
    primary, fallback = kwargs["model_list"]
    assert primary == {
        "model_name": "hr-llm",
        "litellm_params": {
            "model": "vertex_ai/gemini-test",
            "vertex_project": "test-project",
            "vertex_location": "test-location",
        },
    }
    assert fallback == {
        "model_name": "hr-llm-fallback",
        "litellm_params": {"model": "groq/fallback-test", "api_key": "groq-test-key"},
    }


def test_router_retries_primary_then_fails_over(router_class: MagicMock) -> None:
    """Two retries on the primary, then cross over to the fallback group."""
    llm._get_router()

    kwargs = router_class.call_args.kwargs
    assert kwargs["num_retries"] == 2
    assert kwargs["fallbacks"] == [{"hr-llm": ["hr-llm-fallback"]}]


def test_router_is_created_once_per_process(router_class: MagicMock) -> None:
    """The Router holds cooldown state, so it must be shared."""
    first = llm._get_router()
    second = llm._get_router()

    assert first is second
    router_class.assert_called_once()


def test_get_llm_binds_the_shared_router_at_temperature_zero(
    monkeypatch: pytest.MonkeyPatch, router_class: MagicMock
) -> None:
    """get_llm() asks for the logical 'hr-llm' model, deterministically."""
    chat_class = MagicMock()
    monkeypatch.setattr(llm, "ChatLiteLLMRouter", chat_class)

    result = llm.get_llm()

    chat_class.assert_called_once_with(
        router=router_class.return_value, model_name="hr-llm", temperature=0
    )
    assert result is chat_class.return_value


def test_unsupported_params_are_dropped_for_the_fallback() -> None:
    """Gemini-only params must not 400 the Groq fallback."""
    assert litellm.drop_params is True


def test_warns_when_the_primary_model_drops_temperature(
    monkeypatch: pytest.MonkeyPatch,
    router_class: MagicMock,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A model that rejects temperature is called out, not silently degraded."""
    monkeypatch.setattr(
        litellm, "get_supported_openai_params", lambda **_: ["tools", "max_tokens"]
    )

    with caplog.at_level(logging.WARNING):
        llm._get_router()

    assert "gemini-test" in caplog.text
    assert "not be deterministic" in caplog.text


@pytest.mark.parametrize("supported", [["temperature", "tools"], None])
def test_no_warning_when_temperature_is_supported_or_model_unknown(
    monkeypatch: pytest.MonkeyPatch,
    router_class: MagicMock,
    caplog: pytest.LogCaptureFixture,
    supported: list[str] | None,
) -> None:
    """Supported models and unknown models (no metadata) stay quiet."""
    monkeypatch.setattr(litellm, "get_supported_openai_params", lambda **_: supported)

    with caplog.at_level(logging.WARNING):
        llm._get_router()

    assert caplog.text == ""
