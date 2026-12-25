"""Unit tests for the agent builders."""

from collections.abc import Callable
from unittest.mock import MagicMock

import pytest

import agent
import prompts


@pytest.mark.parametrize(
    ("build", "prompt_name"),
    [
        (agent.create_hr_agent, "SYSTEM_PROMPT"),
        (agent.create_reliability_agent, "RELIABILITY_SYSTEM_PROMPT"),
    ],
)
def test_builders_use_their_prompt_and_memory(
    build: Callable, prompt_name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    factory = MagicMock()
    monkeypatch.setattr(agent, "create_agent", factory)
    monkeypatch.setattr(prompts, prompt_name, prompt_name, raising=False)

    result = build(MagicMock(), [])

    assert result is factory.return_value
    assert factory.call_args.kwargs["system_prompt"] == prompt_name
    assert factory.call_args.kwargs["checkpointer"] is not None
