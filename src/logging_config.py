"""03 · logging_config — one place to turn on readable console logging.

The library modules (pipeline, guardrails, semantic_cache, ingestion,
processor) emit their operational lines — guardrail pass/block, cache
hit/miss, ingestion progress — through `logging` at INFO, not bare
print(). Errors go through logger.warning / logger.exception.

The CLI entry points call `configure_logging()` so those INFO lines show
on stdout. streamlit_app.py (Streamlit) calls it too; the lines then land in the
server console / CloudWatch logs, which is where operational telemetry
belongs — not in the chat UI.

Bare print() is still used for a script's own *output* (the demo Q&A
display, red-team progress markers, "Ingestion complete") — that is not
logging.
"""

import logging
import os

DEFAULT_LOG_LEVEL = "INFO"

# Third-party loggers that can emit request URLs, headers or credential
# material (botocore logs signed request headers at DEBUG, httpx logs full
# URLs at INFO). Pinned to WARNING whatever level the app runs at.
_NOISY_LIBRARY_LOGGERS = (
    "boto3",
    "botocore",
    "s3transfer",
    "urllib3",
    "httpx",
    "httpcore",
)

_CONFIGURED = False


def _resolve_level(level: str | int | None) -> int:
    """Resolve the effective logging level to its numeric value.

    Args:
        level: Explicit level name or number. If None, $LOG_LEVEL is used,
            falling back to INFO.

    Returns:
        The numeric logging level.

    Raises:
        ValueError: If the level name is not a valid logging level.
    """

    if level is None:
        level = os.getenv("LOG_LEVEL", DEFAULT_LOG_LEVEL)

    if isinstance(level, int):
        return level

    name = level.strip().upper()
    levels = logging.getLevelNamesMapping()

    if name not in levels:
        valid = ", ".join(sorted(levels))

        raise ValueError(f"Invalid log level {level!r}; expected one of: {valid}")

    return levels[name]


def configure_logging(level: str | int | None = None) -> None:
    """Attach a plain-message handler to the root logger, once per process.

    Idempotent: safe to call from every entry point and from a Streamlit
    rerun. The process is only marked configured if the level is valid.

    Args:
        level: Explicit level name or number. If None, $LOG_LEVEL is used,
            falling back to INFO.

    Raises:
        ValueError: If the level is not a valid logging level.
    """

    global _CONFIGURED

    if _CONFIGURED:
        return

    resolved = _resolve_level(level)
    logging.basicConfig(level=resolved, format="%(message)s")

    # Streamlit configures the root logger before our code runs, so
    # basicConfig above is a no-op there; make sure our package's lines
    # still pass the level filter.
    logging.getLogger("hr_assistant").setLevel(resolved)

    for name in _NOISY_LIBRARY_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)

    _CONFIGURED = True
