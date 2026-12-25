"""Tests for scripts/put_secrets.py with AWS and the file system mocked."""

from unittest.mock import MagicMock

import pytest

from scripts import put_secrets

ENV = dict.fromkeys(put_secrets.ENV_SECRETS, "value")


def test_collect_secrets_excludes_aws_keys() -> None:
    env = {**ENV, "AWS_SECRET_ACCESS_KEY": "nope"}

    result = put_secrets.collect_secrets(env, "[auth]")

    assert result["/hrmor/STREAMLIT_SECRETS_TOML"] == "[auth]"
    assert len(result) == len(put_secrets.ENV_SECRETS) + 1
    assert "nope" not in result.values()


def test_collect_secrets_rejects_missing_values() -> None:
    env = {**ENV, "GROQ_API_KEY": ""}

    with pytest.raises(ValueError, match="GROQ_API_KEY"):
        put_secrets.collect_secrets(env, "[auth]")


def test_upload_encrypts_and_hides_values(capsys: pytest.CaptureFixture) -> None:
    client = MagicMock()

    put_secrets.upload(client, {"/hrmor/KEY": "hidden-value"})

    client.put_parameter.assert_called_once_with(
        Name="/hrmor/KEY", Value="hidden-value", Type="SecureString", Overwrite=True
    )
    assert "hidden-value" not in capsys.readouterr().out


def test_main_reads_files_and_uploads(monkeypatch: pytest.MonkeyPatch) -> None:
    client = MagicMock()
    monkeypatch.setattr(put_secrets, "dotenv_values", lambda _: ENV)
    monkeypatch.setattr(put_secrets.Path, "read_text", lambda *_, **__: "[auth]")
    monkeypatch.setattr(put_secrets.boto3, "client", lambda *_, **__: client)

    put_secrets.main()

    assert client.put_parameter.call_count == len(put_secrets.ENV_SECRETS) + 1
