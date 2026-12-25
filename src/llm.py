"""12 · llm — connect to the model.

Every model call in the app goes through one place: get_llm(). It returns a
LangChain chat model backed by a LiteLLM *Router* (the litellm SDK, running
in-process — NOT a separate proxy service):

    primary   -> config.LLM_PROVIDER / config.LLM_MODEL_NAME
                 ("groq" by default; "vertex_ai" for Gemini on Vertex)
    fallback  -> Groq (config.FALLBACK_MODEL_NAME), used only if the primary
                 errors after num_retries; empty disables the fallback

The app always asks for one logical model ("hr-llm"); the Router decides
what actually serves it. Adding, swapping, or reordering backends is a
change here and in config.py — never in the calling code (agent.py,
guardrails.py).

Why the SDK and not a hosted proxy: with one app there's nothing a separate
gateway service buys that this doesn't — provider-agnostic calls and
automatic failover both live in the Router, with no second service to deploy
or authenticate.

Free-tier note: Groq rate limits apply per model, so using a different
model as the fallback also gives a second quota when the primary returns 429.

Failover is silent by design of the Router: if the primary model is retired,
misconfigured or rate-limited, calls keep working on the fallback. Check the
primary on its own (scripts/smoke_llm.py) after any model or provider change.
"""

import logging
from functools import lru_cache

import litellm
from langchain_litellm import ChatLiteLLMRouter
from litellm import Router

from app import config

logger = logging.getLogger(__name__)

# Gemini accepts params (e.g. some tool/response-format options) that Groq's
# OpenAI-compatible endpoint rejects. Drop unsupported params on the way to
# whichever backend serves the call, rather than 400-ing on the fallback.
litellm.drop_params = True

_PRIMARY_GROUP = "hr-llm"
_FALLBACK_GROUP = "hr-llm-fallback"

# Only Groq's gpt-oss models take a reasoning_effort setting.
_REASONING_MODEL_PREFIX = "openai/gpt-oss"


def _groq_params(model_name: str) -> dict[str, str | None]:
    """Build the LiteLLM parameters for a Groq-hosted model.

    Reasoning tokens count against Groq's tokens-per-minute limit, so a low
    reasoning_effort (config.LLM_REASONING_EFFORT) stretches the free tier.

    Args:
        model_name: Groq model id, e.g. "openai/gpt-oss-120b".

    Returns:
        LiteLLM parameters for the deployment.
    """
    params: dict[str, str | None] = {
        "model": f"groq/{model_name}",
        "api_key": config.GROQ_API_KEY,
    }
    if config.LLM_REASONING_EFFORT and model_name.startswith(_REASONING_MODEL_PREFIX):
        params["reasoning_effort"] = config.LLM_REASONING_EFFORT
    return params


def primary_litellm_params() -> dict[str, str | None]:
    """Build the LiteLLM parameters for the primary model.

    Public because scripts/smoke_llm.py tests exactly this deployment.

    Returns:
        LiteLLM parameters for config.LLM_PROVIDER / config.LLM_MODEL_NAME.

    Raises:
        ValueError: If LLM_PROVIDER is not "groq" or "vertex_ai".
    """
    provider = config.LLM_PROVIDER

    if provider == "groq":
        return _groq_params(config.LLM_MODEL_NAME)

    if provider == "vertex_ai":
        return {
            "model": f"vertex_ai/{config.LLM_MODEL_NAME}",
            "vertex_project": config.PROJECT_ID,
            "vertex_location": config.LOCATION,
        }

    raise ValueError(
        f"Unsupported LLM_PROVIDER {provider!r}; expected 'groq' or 'vertex_ai'"
    )


def _warn_if_temperature_is_dropped() -> None:
    """Log a warning if the primary model will silently ignore temperature=0.

    litellm.drop_params is on (so the fallback does not 400 on params only
    the primary accepts), which also means a model that rejects `temperature`
    has it dropped without any error. Some Gemini 3.x models do this, and
    their answers are then not deterministic. Unknown models (the installed
    litellm has no metadata for them) are not warned about.
    """
    supported = litellm.get_supported_openai_params(
        model=config.LLM_MODEL_NAME, custom_llm_provider=config.LLM_PROVIDER
    )
    if supported is not None and "temperature" not in supported:
        logger.warning(
            "Model '%s' does not accept temperature; temperature=0 will be "
            "dropped and outputs will not be deterministic.",
            config.LLM_MODEL_NAME,
        )


@lru_cache(maxsize=1)
def _get_router() -> Router:
    """Build the process-wide Router.

    One Router for the whole process — it holds per-deployment state
    (cooldowns, retry counters). get_llm() is called per guardrail check and
    once per agent build, so a fresh Router each call would throw that away.

    Returns:
        The shared Router, created on first use.

    Raises:
        ValueError: If LLM_PROVIDER is not supported.
    """
    primary = primary_litellm_params()
    _warn_if_temperature_is_dropped()

    model_list: list[dict] = [{"model_name": _PRIMARY_GROUP, "litellm_params": primary}]
    fallbacks: list[dict[str, list[str]]] = []

    if config.FALLBACK_MODEL_NAME:
        fallback = _groq_params(config.FALLBACK_MODEL_NAME)
        if fallback["model"] != primary["model"]:
            model_list.append(
                {"model_name": _FALLBACK_GROUP, "litellm_params": fallback}
            )
            fallbacks = [{_PRIMARY_GROUP: [_FALLBACK_GROUP]}]

    # Retry the primary a couple of times, THEN cross over to the fallback.
    return Router(model_list=model_list, num_retries=2, fallbacks=fallbacks)


def get_llm() -> ChatLiteLLMRouter:
    """Return the app's chat model: the configured primary plus fallback.

    A LangChain chat model (supports tool calling and structured output), so
    agent.py and guardrails.py use it unchanged. temperature=0 is set once
    here — the single source of truth for every backend.

    Returns:
        A chat model bound to the shared Router.
    """
    return ChatLiteLLMRouter(
        router=_get_router(), model_name=_PRIMARY_GROUP, temperature=0
    )
