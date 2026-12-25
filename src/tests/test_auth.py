"""Tests for the access rules in app.auth."""

import pytest

from app.auth import is_open_mode_allowed, is_provider_configured


@pytest.mark.parametrize(
    ("secrets", "expected"),
    [
        ({"auth": {"clerk": {"client_id": "x"}}}, True),
        ({"auth": {"google": {"client_id": "x"}}}, False),
        ({"auth": {"clerk": {}}}, False),
        ({}, False),
    ],
)
def test_is_provider_configured(secrets: dict, expected: bool) -> None:
    assert is_provider_configured(secrets) is expected


@pytest.mark.parametrize(
    ("value", "expected"),
    [("true", True), (" TRUE ", True), ("1", False), ("false", False)],
)
def test_is_open_mode_allowed(value: str, expected: bool) -> None:
    assert is_open_mode_allowed({"ALLOW_OPEN_MODE": value}) is expected


def test_open_mode_is_off_by_default() -> None:
    assert is_open_mode_allowed({}) is False
