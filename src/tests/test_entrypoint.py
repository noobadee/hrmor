"""Tests for app.entrypoint with the process replacement mocked."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from app import entrypoint


def test_write_secrets_creates_private_file(tmp_path: Path) -> None:
    path = tmp_path / ".streamlit" / "secrets.toml"
    environ = {entrypoint.SECRETS_VAR: "[auth]\n"}

    written = entrypoint.write_secrets(environ, path)

    assert written
    assert path.read_text(encoding="utf-8") == "[auth]\n"
    assert path.stat().st_mode & 0o777 == 0o600
    assert entrypoint.SECRETS_VAR not in environ


def test_write_secrets_leaves_existing_file_alone(tmp_path: Path) -> None:
    path = tmp_path / "secrets.toml"
    path.write_text("mounted", encoding="utf-8")

    written = entrypoint.write_secrets({}, path)

    assert not written
    assert path.read_text(encoding="utf-8") == "mounted"


def test_main_starts_streamlit_on_port(monkeypatch: pytest.MonkeyPatch) -> None:
    execvp = MagicMock()
    monkeypatch.setattr(entrypoint.os, "execvp", execvp)
    monkeypatch.delenv(entrypoint.SECRETS_VAR, raising=False)
    monkeypatch.setenv("PORT", "9000")

    entrypoint.main()

    assert "--server.port=9000" in execvp.call_args.args[1]
