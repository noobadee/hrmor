"""Unit tests for logging_config."""

import logging
from collections.abc import Iterator

import pytest

import logging_config

_TRACKED_LOGGERS = ("hr_assistant", *logging_config._NOISY_LIBRARY_LOGGERS)


@pytest.fixture(autouse=True)
def isolated_logging_state(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Reset module state, LOG_LEVEL, and tracked logger levels per test."""
    monkeypatch.setattr(logging_config, "_CONFIGURED", False)
    monkeypatch.delenv("LOG_LEVEL", raising=False)
    saved = {name: logging.getLogger(name).level for name in _TRACKED_LOGGERS}
    yield
    for name, saved_level in saved.items():
        logging.getLogger(name).setLevel(saved_level)


def test_resolve_level_defaults_to_info() -> None:
    """With no argument and no env var, the level is INFO."""
    assert logging_config._resolve_level(None) == logging.INFO


def test_resolve_level_reads_env_case_insensitively(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A lowercase LOG_LEVEL value is normalized."""
    monkeypatch.setenv("LOG_LEVEL", " debug ")
    assert logging_config._resolve_level(None) == logging.DEBUG


def test_resolve_level_explicit_argument_beats_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An explicit level wins over $LOG_LEVEL."""
    monkeypatch.setenv("LOG_LEVEL", "DEBUG")
    assert logging_config._resolve_level("ERROR") == logging.ERROR


def test_resolve_level_passes_integers_through() -> None:
    """Numeric levels, including 0, are returned unchanged."""
    assert logging_config._resolve_level(0) == 0


def test_resolve_level_rejects_unknown_name() -> None:
    """An invalid name raises a clear ValueError."""
    with pytest.raises(ValueError, match="Invalid log level"):
        logging_config._resolve_level("verbose")


def test_configure_logging_sets_package_level_and_quiets_libraries() -> None:
    """The package follows the requested level; client libraries stay at WARNING."""
    logging_config.configure_logging("DEBUG")

    assert logging.getLogger("hr_assistant").level == logging.DEBUG
    for name in logging_config._NOISY_LIBRARY_LOGGERS:
        assert logging.getLogger(name).level == logging.WARNING


def test_configure_logging_is_idempotent() -> None:
    """A second call does not change the configured level."""
    logging_config.configure_logging("DEBUG")
    logging_config.configure_logging("ERROR")

    assert logging.getLogger("hr_assistant").level == logging.DEBUG


def test_configure_logging_invalid_level_leaves_unconfigured() -> None:
    """A failed call must not mark the process as configured."""
    with pytest.raises(ValueError):
        logging_config.configure_logging("nonsense")

    assert logging_config._CONFIGURED is False
