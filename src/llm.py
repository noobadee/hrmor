"""12 · llm — connect to the model.

Every model call in the app goes through one place: get_llm(). It returns a
LangChain chat model backed by a LiteLLM *Router* (the litellm SDK, running
in-process — NOT a separate proxy service):

    primary   -> Vertex AI Gemini  (config.LLM_MODEL_NAME)
    fallback  -> Groq              (config.FALLBACK_MODEL_NAME), used only if
                                    the Vertex call errors after num_retries

The app always asks for one logical model ("hr-llm"); the Router decides
what actually serves it. Adding, swapping, or reordering backends is a
change here and in config.py — never in the calling code (agent.py,
guardrails.py).

Why the SDK and not a hosted proxy: with one app there's nothing a separate
gateway service buys that this doesn't — provider-agnostic calls and
automatic failover both live in the Router. It also removes an entire class
of deployment problem (a second Cloud Run service, its IAM binding, and
minting a Google ID token per request). Vertex auth is plain Application
Default Credentials, exactly as a direct Gemini call would use.

Failover is silent by design of the Router: if the primary model is retired
or misconfigured, calls keep working on the fallback. Check the primary on
its own (see the smoke test in the migration notes) after any model change.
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


def _warn_if_temperature_is_dropped() -> None:
    """Log a warning if the primary model will silently ignore temperature=0.

    litellm.drop_params is on (so the Groq fallback does not 400 on
    Gemini-only params), which also means a model that rejects `temperature`
    has it dropped without any error. Some Gemini 3.x models do this, and
    their answers are then not deterministic. Unknown models (the installed
    litellm has no metadata for them) are not warned about.
    """
    supported = litellm.get_supported_openai_params(
        model=config.LLM_MODEL_NAME, custom_llm_provider="vertex_ai"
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
    """
    _warn_if_temperature_is_dropped()
    return Router(
        model_list=[
            {
                "model_name": _PRIMARY_GROUP,
                "litellm_params": {
                    "model": f"vertex_ai/{config.LLM_MODEL_NAME}",
                    "vertex_project": config.PROJECT_ID,
                    "vertex_location": config.LOCATION,
                },
            },
            {
                "model_name": _FALLBACK_GROUP,
                "litellm_params": {
                    "model": f"groq/{config.FALLBACK_MODEL_NAME}",
                    "api_key": config.GROQ_API_KEY,
                },
            },
        ],
        # Retry the primary a couple of times, THEN cross over to Groq.
        num_retries=2,
        fallbacks=[{_PRIMARY_GROUP: [_FALLBACK_GROUP]}],
    )


def get_llm() -> ChatLiteLLMRouter:
    """Return the app's chat model: Gemini primary, Groq fallback.

    A LangChain chat model (supports tool calling and structured output), so
    agent.py and guardrails.py use it unchanged. temperature=0 is set once
    here — the single source of truth for both backends.

    Returns:
        A chat model bound to the shared Router.
    """
    return ChatLiteLLMRouter(
        router=_get_router(), model_name=_PRIMARY_GROUP, temperature=0
    )
