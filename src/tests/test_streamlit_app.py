"""UI tests for streamlit_app.py with the pipeline and config mocked."""

import sys
from pathlib import Path
from types import ModuleType
from unittest.mock import MagicMock

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import app

APP_PATH = str(Path(__file__).parents[1] / "app" / "streamlit_app.py")
CLERK = {"clerk": {"client_id": "x"}}


@pytest.fixture(autouse=True)
def fakes(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """Replace external dependencies and return the fake ``ask``."""
    ask = MagicMock(return_value="An answer.")
    modules = {
        "app.config": {
            "GUARDRAIL_PROVIDER": "none",
        },
        "logging_config": {"configure_logging": MagicMock()},
        "pipeline": {
            "INPUT_BLOCKED_MESSAGE": "input blocked",
            "OUTPUT_BLOCKED_MESSAGE": "output blocked",
            "ask": ask,
            "build_hr_assistant": MagicMock(return_value=("agent", "cache")),
        },
        "tracing": {
            "check_langsmith_tracing": MagicMock(return_value=(True, "traced")),
            "enable_tracing": MagicMock(),
        },
    }
    for name, attributes in modules.items():
        module = ModuleType(name)
        module.__dict__.update(attributes)
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(app, "config", sys.modules["app.config"], raising=False)
    monkeypatch.delenv("ALLOW_OPEN_MODE", raising=False)
    st.cache_resource.clear()
    return ask


def _run(secrets: dict | None = None) -> AppTest:
    at = AppTest.from_file(APP_PATH)
    at.secrets["auth"] = secrets or {}
    return at.run()


def _fake_user(monkeypatch: pytest.MonkeyPatch, claims: dict) -> None:
    user = MagicMock(is_logged_in=bool(claims))
    user.to_dict.return_value = claims
    monkeypatch.setattr(st, "user", user)


def test_refuses_to_serve_without_login_config() -> None:
    at = _run()

    assert not at.chat_input
    assert "not configured" in at.error[0].value


def test_open_mode_answers(monkeypatch: pytest.MonkeyPatch, fakes: MagicMock) -> None:
    monkeypatch.setenv("ALLOW_OPEN_MODE", "true")
    at = _run()

    at.chat_input[0].set_value("How much leave?").run()

    assert [m.markdown[0].value for m in at.chat_message] == [
        "How much leave?",
        "An answer.",
    ]
    fakes.assert_called_once()


def test_blocked_input_is_not_kept(
    monkeypatch: pytest.MonkeyPatch, fakes: MagicMock
) -> None:
    monkeypatch.setenv("ALLOW_OPEN_MODE", "true")
    fakes.return_value = "input blocked"
    at = _run()

    at.chat_input[0].set_value("attack").run()

    assert at.session_state.messages == []


def test_logged_out_visitor_sees_login(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_user(monkeypatch, {})

    at = _run(CLERK)

    assert at.button[0].label == "Log in"
    assert not at.chat_input


def test_signed_in_user_can_chat(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_user(monkeypatch, {"email": "anyone@example.com"})

    at = _run(CLERK)

    assert at.chat_input
    assert not at.exception
