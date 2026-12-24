"""Unit tests for LangSmith tracing setup and the connectivity check."""

import os
from collections.abc import Iterator
from unittest.mock import MagicMock

import pytest
from langsmith.utils import LangSmithAuthError

import tracing
from app import config


@pytest.fixture(autouse=True)
def settings(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Set complete tracing settings and restore os.environ afterwards."""
    saved = dict(os.environ)
    monkeypatch.setattr(config, "LANGSMITH_TRACING", "true")
    monkeypatch.setattr(config, "LANGSMITH_ENDPOINT", "https://example.invalid")
    monkeypatch.setattr(config, "LANGSMITH_API_KEY", "test-key")
    monkeypatch.setattr(config, "LANGSMITH_AGENT_ID", "hrmor")
    monkeypatch.setattr(config, "LANGSMITH_AGENT_ENVIRONMENT", "local")
    yield
    os.environ.clear()
    os.environ.update(saved)


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """Replace the LangSmith client and decorator with test doubles."""
    mock = MagicMock()
    monkeypatch.setattr(tracing, "Client", lambda **_: mock)
    monkeypatch.setattr(tracing, "traceable", lambda **_: lambda func: func)
    return mock


def test_enable_tracing_sets_agent_address() -> None:
    tracing.enable_tracing()

    assert os.environ["LANGSMITH_AGENT_ID"] == "hrmor"
    assert os.environ["LANGSMITH_AGENT_ENVIRONMENT"] == "local"


def test_check_succeeds_and_flushes(client: MagicMock) -> None:
    ok, message = tracing.check_langsmith_tracing()

    assert ok
    assert "hrmor" in message
    client.flush.assert_called_once()


@pytest.mark.parametrize(
    ("name", "value", "expected"),
    [
        ("LANGSMITH_TRACING", "false", "OFF"),
        ("LANGSMITH_AGENT_ID", None, "LANGSMITH_AGENT_ID"),
    ],
)
def test_check_skips_when_not_configured(
    client: MagicMock,
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    value: str | None,
    expected: str,
) -> None:
    monkeypatch.setattr(config, name, value)

    ok, message = tracing.check_langsmith_tracing()

    assert not ok
    assert expected in message
    client.list_projects.assert_not_called()


def test_check_reports_auth_failure(client: MagicMock) -> None:
    client.list_projects.side_effect = LangSmithAuthError("secret detail")

    ok, message = tracing.check_langsmith_tracing()

    assert not ok
    assert "LangSmithAuthError" in message
    assert "secret detail" not in message
