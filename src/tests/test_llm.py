"""Unit tests for llm (LiteLLM and LangChain are mocked; no model calls)."""

import logging
from collections.abc import Iterator
from unittest.mock import MagicMock

import litellm
import pytest

import llm
from app import config

SETTINGS = {
    "LLM_PROVIDER": "groq",
    "LLM_MODEL_NAME": "openai/gpt-oss-120b",
    "FALLBACK_MODEL_NAME": "openai/gpt-oss-20b",
    "LLM_REASONING_EFFORT": "low",
    "GROQ_API_KEY": "groq-test-key",
    "PROJECT_ID": "test-project",
    "LOCATION": "global",
}


@pytest.fixture(autouse=True)
def configured(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Give every test known settings and a fresh router cache."""
    for name, value in SETTINGS.items():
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


def test_groq_primary_params_include_reasoning_effort() -> None:
    """The default primary is Groq gpt-oss with low reasoning effort."""
    assert llm.primary_litellm_params() == {
        "model": "groq/openai/gpt-oss-120b",
        "api_key": "groq-test-key",
        "reasoning_effort": "low",
    }


def test_reasoning_effort_is_omitted_when_empty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An empty setting sends no reasoning_effort at all."""
    monkeypatch.setattr(config, "LLM_REASONING_EFFORT", "")

    assert "reasoning_effort" not in llm.primary_litellm_params()


def test_reasoning_effort_is_only_sent_to_gpt_oss_models(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Other Groq models do not take the parameter."""
    monkeypatch.setattr(config, "LLM_MODEL_NAME", "qwen/qwen3-32b")

    params = llm.primary_litellm_params()

    assert params["model"] == "groq/qwen/qwen3-32b"
    assert "reasoning_effort" not in params


def test_vertex_primary_params(monkeypatch: pytest.MonkeyPatch) -> None:
    """The Vertex provider keeps project and location, with no Groq key."""
    monkeypatch.setattr(config, "LLM_PROVIDER", "vertex_ai")
    monkeypatch.setattr(config, "LLM_MODEL_NAME", "gemini-test")

    assert llm.primary_litellm_params() == {
        "model": "vertex_ai/gemini-test",
        "vertex_project": "test-project",
        "vertex_location": "global",
    }


def test_unsupported_provider_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    """A typo in LLM_PROVIDER fails clearly."""
    monkeypatch.setattr(config, "LLM_PROVIDER", "openai")

    with pytest.raises(ValueError, match="LLM_PROVIDER"):
        llm.primary_litellm_params()


def test_router_has_a_second_groq_model_as_fallback(router_class: MagicMock) -> None:
    """Separate per-model quotas make the smaller model a useful fallback."""
    llm._get_router()

    kwargs = router_class.call_args.kwargs
    primary, fallback = kwargs["model_list"]
    assert primary["model_name"] == "hr-llm"
    assert primary["litellm_params"]["model"] == "groq/openai/gpt-oss-120b"
    assert fallback == {
        "model_name": "hr-llm-fallback",
        "litellm_params": {
            "model": "groq/openai/gpt-oss-20b",
            "api_key": "groq-test-key",
            "reasoning_effort": "low",
        },
    }
    assert kwargs["num_retries"] == 2
    assert kwargs["fallbacks"] == [{"hr-llm": ["hr-llm-fallback"]}]


def test_empty_fallback_disables_failover(
    monkeypatch: pytest.MonkeyPatch, router_class: MagicMock
) -> None:
    """With no fallback model there is a single deployment and no mapping."""
    monkeypatch.setattr(config, "FALLBACK_MODEL_NAME", "")

    llm._get_router()

    kwargs = router_class.call_args.kwargs
    assert len(kwargs["model_list"]) == 1
    assert kwargs["fallbacks"] == []


def test_fallback_identical_to_primary_is_skipped(
    monkeypatch: pytest.MonkeyPatch, router_class: MagicMock
) -> None:
    """Falling back to the very same model would only repeat the failure."""
    monkeypatch.setattr(config, "FALLBACK_MODEL_NAME", config.LLM_MODEL_NAME)

    llm._get_router()

    kwargs = router_class.call_args.kwargs
    assert len(kwargs["model_list"]) == 1
    assert kwargs["fallbacks"] == []


def test_vertex_primary_with_groq_fallback(
    monkeypatch: pytest.MonkeyPatch, router_class: MagicMock
) -> None:
    """The original Gemini-then-Groq setup is still available."""
    monkeypatch.setattr(config, "LLM_PROVIDER", "vertex_ai")
    monkeypatch.setattr(config, "LLM_MODEL_NAME", "gemini-test")

    llm._get_router()

    primary, fallback = router_class.call_args.kwargs["model_list"]
    assert primary["litellm_params"]["model"] == "vertex_ai/gemini-test"
    assert fallback["litellm_params"]["model"] == "groq/openai/gpt-oss-20b"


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
    """Params only one backend accepts must not 400 the other."""
    assert litellm.drop_params is True


def test_warns_when_the_primary_model_drops_temperature(
    monkeypatch: pytest.MonkeyPatch,
    router_class: MagicMock,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A model that rejects temperature is called out, not silently degraded."""
    calls: list[dict] = []

    def fake_supported(**kwargs: str) -> list[str]:
        calls.append(kwargs)
        return ["tools", "max_tokens"]

    monkeypatch.setattr(litellm, "get_supported_openai_params", fake_supported)

    with caplog.at_level(logging.WARNING):
        llm._get_router()

    assert "openai/gpt-oss-120b" in caplog.text
    assert "not be deterministic" in caplog.text
    assert calls == [{"model": "openai/gpt-oss-120b", "custom_llm_provider": "groq"}]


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
