"""Tests for scripts/create_ecs_roles.py with AWS mocked."""

import json
from unittest.mock import MagicMock

import pytest

from scripts import create_ecs_roles as roles


class AlreadyExists(Exception):
    """Stand-in for the IAM client's exception."""


def _iam() -> MagicMock:
    iam = MagicMock()
    iam.exceptions.EntityAlreadyExistsException = AlreadyExists
    return iam


def test_trust_policy_names_the_service() -> None:
    policy = roles.trust_policy("ecs.amazonaws.com")

    assert policy["Statement"][0]["Principal"] == {"Service": "ecs.amazonaws.com"}


def test_execution_policy_is_limited_to_app_parameters() -> None:
    statement = roles.execution_policy("123")["Statement"][0]

    assert statement["Resource"] == ["arn:aws:ssm:ap-southeast-2:123:parameter/hrmor/*"]


def test_task_policy_has_no_wildcard_or_delete_actions() -> None:
    policy = roles.task_policy("123", "bucket", "gr1")

    actions = [a for s in policy["Statement"] for a in s["Action"]]
    assert not [a for a in actions if "*" in a or "Delete" in a]
    assert len(policy["Statement"][2]["Resource"]) == 3


def test_ensure_role_updates_an_existing_role() -> None:
    iam = _iam()
    iam.create_role.side_effect = AlreadyExists

    roles.ensure_role(iam, "r", "ecs.amazonaws.com", inline={"a": 1})

    assert json.loads(iam.put_role_policy.call_args.kwargs["PolicyDocument"]) == {
        "a": 1
    }


def test_main_creates_three_roles(monkeypatch: pytest.MonkeyPatch) -> None:
    client = _iam()
    client.get_caller_identity.return_value = {"Account": "123"}
    env = {"S3_BUCKET_NAME": "b", "BEDROCK_GUARDRAIL_ID": "g"}
    monkeypatch.setattr(roles, "dotenv_values", lambda _: env)
    monkeypatch.setattr(roles.boto3, "client", lambda *_, **__: client)

    roles.main()

    assert client.create_role.call_count == 3


def test_main_requires_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(roles, "dotenv_values", lambda _: {})

    with pytest.raises(ValueError, match="S3_BUCKET_NAME"):
        roles.main()
