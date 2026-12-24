"""13 · guardrails — input/output SAFETY guardrail.

Not to be confused with the RAG SCOPE guardrail in tools.py (category filter
+ relevance threshold, which stops non-HR content from ever being
retrieved). This module screens the raw text going in and out of the agent
for prompt attacks and unsafe content.

Provider: Amazon Bedrock Guardrails through the standalone ApplyGuardrail
API (config.GUARDRAIL_PROVIDER="bedrock"), which screens text without
calling a Bedrock model. Create the guardrail once with
scripts/create_guardrail.py. "none" disables screening.

Failure handling: a provider call can raise (API down, timeout, bad ID,
quota). The guardrail must never crash the request. Instead:

  - INPUT check errors  -> fail CLOSED (refuse). An unscreened prompt must
    never reach the model. Override: GUARDRAIL_FAIL_OPEN_INPUT=true.
  - OUTPUT check errors -> fail OPEN (return the answer, log it). Override:
    GUARDRAIL_FAIL_OPEN_OUTPUT=false.

The error is logged either way.
"""

import logging
from collections.abc import Callable, Iterator, Mapping
from functools import lru_cache
from typing import TYPE_CHECKING, Literal, cast

import boto3
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError
from langsmith import traceable

from app import config

if TYPE_CHECKING:
    from types_boto3_bedrock_runtime import BedrockRuntimeClient

logger = logging.getLogger(__name__)

Direction = Literal["input", "output"]
Check = Callable[[str], tuple[bool, str]]


class GuardrailError(RuntimeError):
    """The text could not be screened."""


@lru_cache(maxsize=1)
def _bedrock_client() -> "BedrockRuntimeClient":
    """Return one shared client with bounded timeouts and retries."""
    return boto3.client(
        "bedrock-runtime",
        region_name=config.AWS_REGION,
        config=Config(
            connect_timeout=5,
            read_timeout=15,
            retries={"max_attempts": 3, "mode": "standard"},
        ),
    )


def _triggered_policies(node: object) -> Iterator[str]:
    """Yield the names of the filters that acted, without any screened text."""
    if isinstance(node, Mapping):
        if node.get("action") in ("BLOCKED", "ANONYMIZED"):
            yield str(node.get("type") or node.get("name") or "custom")
        for value in node.values():
            yield from _triggered_policies(value)
    elif isinstance(node, list):
        for item in node:
            yield from _triggered_policies(item)


def _check_with_bedrock(text: str, direction: Direction) -> tuple[bool, str]:
    """Screen text with ApplyGuardrail.

    Args:
        text: The text to screen.
        direction: "input" for user text, "output" for the agent's answer.

    Returns:
        (allowed, reason).

    Raises:
        GuardrailError: If the guardrail is not configured or the response
            has an unrecognized action.
        BotoCoreError: If the request cannot be sent.
        ClientError: If AWS rejects the request.
    """
    guardrail_id = config.BEDROCK_GUARDRAIL_ID
    version = config.BEDROCK_GUARDRAIL_VERSION
    if not guardrail_id or not version:
        raise GuardrailError("Bedrock guardrail ID or version is not set")

    response = _bedrock_client().apply_guardrail(
        guardrailIdentifier=guardrail_id,
        guardrailVersion=version,
        source="INPUT" if direction == "input" else "OUTPUT",
        content=[{"text": {"text": text}}],
    )
    action = response.get("action")
    if action == "NONE":
        return True, "ok"
    if action != "GUARDRAIL_INTERVENED":
        raise GuardrailError(f"Unrecognized guardrail action: {action!r}")

    policies = sorted(set(_triggered_policies(response.get("assessments", []))))
    return False, f"Bedrock guardrail blocked: {', '.join(policies) or 'unspecified'}"


def _on_provider_error(direction: Direction, exc: Exception) -> tuple[bool, str]:
    """Decide allow/deny when screening failed (see the module docstring)."""
    logger.exception("Guardrail provider error on %s check", direction)
    fail_open = (
        config.GUARDRAIL_FAIL_OPEN_INPUT
        if direction == "input"
        else config.GUARDRAIL_FAIL_OPEN_OUTPUT
    )
    outcome = "open" if fail_open else "closed"
    reason = f"guardrail provider error ({type(exc).__name__}), failing {outcome}"
    return fail_open, reason


def _check(text: str, direction: Direction) -> tuple[bool, str]:
    """Route a screening request to the configured provider.

    Raises:
        ValueError: If GUARDRAIL_PROVIDER is not supported.
    """
    provider = config.GUARDRAIL_PROVIDER
    if provider == "none":
        return True, "guardrail disabled"
    if provider != "bedrock":
        raise ValueError(f"Unsupported GUARDRAIL_PROVIDER: {provider!r}")
    if not text.strip():
        return True, "nothing to screen"
    try:
        return _check_with_bedrock(text, direction)
    except (BotoCoreError, ClientError, GuardrailError) as exc:
        return _on_provider_error(direction, exc)


def _traced(name: str) -> Callable[[Check], Check]:
    """Apply @traceable while keeping the function's own signature.

    ty 1.5.0 rejects calls to functions decorated with @traceable directly.
    """
    return cast("Callable[[Check], Check]", traceable(name=name))


@_traced("guardrail_check_input")
def check_input(text: str) -> tuple[bool, str]:
    """Screen user text before any retrieval or LLM work.

    Args:
        text: The current question, plus recent user turns.

    Returns:
        (allowed, reason).

    Raises:
        ValueError: If GUARDRAIL_PROVIDER is not supported.
    """
    return _check(text, "input")


@_traced("guardrail_check_output")
def check_output(text: str) -> tuple[bool, str]:
    """Screen the agent's final answer before it is returned or cached.

    Args:
        text: The answer to screen.

    Returns:
        (allowed, reason).

    Raises:
        ValueError: If GUARDRAIL_PROVIDER is not supported.
    """
    return _check(text, "output")
