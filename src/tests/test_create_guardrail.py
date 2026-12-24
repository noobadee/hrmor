"""Unit tests for the guardrail creation script."""

from unittest.mock import MagicMock

import pytest

from app import config
from scripts import create_guardrail as script


def make_client(existing: bool = False) -> MagicMock:
    """Return a mocked Bedrock control-plane client."""
    client = MagicMock()
    found = [{"name": script.GUARDRAIL_NAME, "id": "old-id"}] if existing else []
    client.get_paginator.return_value.paginate.return_value = [{"guardrails": found}]
    client.create_guardrail.return_value = {"guardrailId": "new-id"}
    client.get_guardrail.return_value = {"status": "READY"}
    client.create_guardrail_version.return_value = {"version": "1"}
    return client


def test_creates_and_publishes() -> None:
    client = make_client()

    result = script.publish_guardrail(client, "au.guardrail.v1:0", update=False)

    assert result == ("new-id", "1")
    kwargs = client.create_guardrail.call_args.kwargs
    assert kwargs["contentPolicyConfig"]["tierConfig"] == {"tierName": "STANDARD"}


def test_updates_existing() -> None:
    client = make_client(existing=True)

    result = script.publish_guardrail(client, "au.guardrail.v1:0", update=True)

    assert result == ("old-id", "1")
    client.create_guardrail.assert_not_called()


@pytest.mark.parametrize(("existing", "update"), [(True, False), (False, True)])
def test_refuses_mismatched_mode(existing: bool, update: bool) -> None:
    with pytest.raises(RuntimeError):
        script.publish_guardrail(make_client(existing), "p", update)


def test_prompt_attack_is_input_only() -> None:
    filters = script.content_policy()["filtersConfig"]

    attack = next(f for f in filters if f["type"] == "PROMPT_ATTACK")

    assert attack["outputStrength"] == "NONE"


@pytest.mark.parametrize("status", ["FAILED", "CREATING"])
def test_wait_raises_when_not_ready(
    status: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = make_client()
    client.get_guardrail.return_value = {"status": status}
    monkeypatch.setattr(script.time, "sleep", lambda _: None)

    with pytest.raises(RuntimeError):
        script.wait_until_ready(client, "id", timeout=0.01)


def test_main_rejects_unmapped_region(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "AWS_REGION", "us-east-1")

    assert script.main([]) == 1
