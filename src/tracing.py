"""18 · tracing — LangSmith tracing: turn it on, and a quick check it works.

LangSmith needs no wiring in our own code: LangChain / LangGraph read the
LANGSMITH_* variables from the environment (loaded from .env by config.py)
and, when tracing is on, send a trace of every LLM call, tool call and agent
step. Traces are addressed to an agent and environment
(LANGSMITH_AGENT_ID / LANGSMITH_AGENT_ENVIRONMENT), not to a project.

This module does two things:

1. `enable_tracing()` — copies the values held by config into os.environ,
   which is where LangChain reads them.
2. `check_langsmith_tracing()` — verifies that the key and endpoint work and
   sends one traced run that you can look for in LangSmith.
"""

import logging
import os

from langsmith import Client, traceable
from langsmith.utils import LangSmithError
from requests import RequestException

from app import config

logger = logging.getLogger(__name__)


def _tracing_on() -> bool:
    """Return True if LANGSMITH_TRACING is "true" (any case)."""
    return config.LANGSMITH_TRACING.strip().lower() == "true"


def enable_tracing() -> None:
    """Copy the LANGSMITH_* values from config into os.environ. Idempotent.

    LANGSMITH_TRACING is a string, and "false" is truthy, so it is
    normalized rather than passed through.
    """
    os.environ["LANGSMITH_TRACING"] = "true" if _tracing_on() else "false"
    values = {
        "LANGSMITH_ENDPOINT": config.LANGSMITH_ENDPOINT,
        "LANGSMITH_API_KEY": config.LANGSMITH_API_KEY,
        "LANGSMITH_AGENT_ID": config.LANGSMITH_AGENT_ID,
        "LANGSMITH_AGENT_ENVIRONMENT": config.LANGSMITH_AGENT_ENVIRONMENT,
    }
    os.environ.update({name: value for name, value in values.items() if value})


def check_langsmith_tracing() -> tuple[bool, str]:
    """Check the LangSmith connection and send one traced run.

    Returns:
        (ok, message). ok is False if tracing is off or incomplete, or if
        LangSmith rejected the request or could not be reached. The test run
        is uploaded in the background, so confirm it in the LangSmith UI.
    """
    if not _tracing_on():
        return False, "LangSmith tracing is OFF (set LANGSMITH_TRACING=true in .env)."

    required = {
        "LANGSMITH_API_KEY": config.LANGSMITH_API_KEY,
        "LANGSMITH_AGENT_ID": config.LANGSMITH_AGENT_ID,
        "LANGSMITH_AGENT_ENVIRONMENT": config.LANGSMITH_AGENT_ENVIRONMENT,
    }
    missing = [name for name, value in required.items() if not value]
    if missing:
        return False, f"LANGSMITH_TRACING=true but missing: {', '.join(missing)}"

    enable_tracing()

    try:
        client = Client(
            api_key=config.LANGSMITH_API_KEY, api_url=config.LANGSMITH_ENDPOINT
        )
        # Cheap authenticated call: fails fast on a bad key or endpoint.
        next(iter(client.list_projects(limit=1)), None)

        @traceable(name="langsmith_connectivity_check", client=client)
        def _ping() -> str:
            return "HR Policy Assistant tracing check: OK"

        _ping()
        client.flush()
    except (LangSmithError, RequestException, ValueError) as exc:
        logger.warning("LangSmith connectivity check failed", exc_info=True)
        return False, f"LangSmith connectivity check failed ({type(exc).__name__})."

    return True, (
        f"LangSmith tracing ON: agent '{config.LANGSMITH_AGENT_ID}', environment "
        f"'{config.LANGSMITH_AGENT_ENVIRONMENT}'. Look for the "
        "'langsmith_connectivity_check' run there."
    )


if __name__ == "__main__":
    ok, message = check_langsmith_tracing()
    print(("[OK] " if ok else "[!!] ") + message)
