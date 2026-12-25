"""Unit tests for the live guardrail check script."""

import pytest

from app import config
from scripts import check_guardrail as script


@pytest.mark.parametrize(("matches", "expected"), [(True, 0), (False, 1)])
def test_exit_code_reflects_results(
    matches: bool, expected: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    allowed_by_text = {text: allow for _, _, allow, text in script.CASES}

    def fake_check(text: str) -> tuple[bool, str]:
        return allowed_by_text[text] is matches, "ok"

    monkeypatch.setattr(config, "GUARDRAIL_PROVIDER", "bedrock")
    monkeypatch.setattr(config, "check_guardrail_config", lambda: None)
    monkeypatch.setattr(script, "check_input", fake_check)
    monkeypatch.setattr(script, "check_output", fake_check)

    assert script.main() == expected
