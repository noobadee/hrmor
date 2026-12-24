"""Unit tests for tools: the scope guardrail and relevance floor (all mocked)."""

from dataclasses import dataclass
from unittest.mock import MagicMock

import pytest
from langchain_core.documents import Document

import tools
from app import config

LEAVE = Document(
    page_content="Annual leave is 24 days.", metadata={"source": "leave.txt"}
)
HOLIDAYS = Document(
    page_content="Ten public holidays.", metadata={"source": "holidays.txt"}
)
QUESTION = "How many days of annual leave do I get?"


@dataclass
class Mocks:
    """Handles to the collaborators the tools call."""

    get_retriever: MagicMock
    retriever: MagicMock
    rerank: MagicMock
    rerank_with_scores: MagicMock


@pytest.fixture
def mocks(monkeypatch: pytest.MonkeyPatch) -> Mocks:
    """Patch retrieval and re-ranking; by default one candidate scores well."""
    retriever = MagicMock()
    retriever.invoke.return_value = [LEAVE, HOLIDAYS]
    handles = Mocks(
        get_retriever=MagicMock(return_value=retriever),
        retriever=retriever,
        rerank=MagicMock(return_value=[LEAVE, HOLIDAYS]),
        rerank_with_scores=MagicMock(return_value=[(LEAVE, 0.9), (HOLIDAYS, 0.5)]),
    )
    monkeypatch.setattr(tools, "get_retriever", handles.get_retriever)
    monkeypatch.setattr(tools, "rerank", handles.rerank)
    monkeypatch.setattr(tools, "rerank_with_scores", handles.rerank_with_scores)
    return handles


def run(tool_factory, store: MagicMock) -> str:
    """Build a tool and invoke it with the standard question."""
    return tool_factory(store).invoke({"question": QUESTION})


def test_both_tools_keep_the_name_the_agent_relies_on() -> None:
    """The agent prompt refers to search_hr_policy; renaming it would break it."""
    store = MagicMock()

    assert tools.create_search_tool(store).name == "search_hr_policy"
    assert tools.create_guarded_search_tool(store).name == "search_hr_policy"


def test_guarded_tool_hard_filters_retrieval_to_hr_categories(mocks: Mocks) -> None:
    """Layer 1: retrieval is restricted to the HR category allow-list."""
    store = MagicMock()

    run(tools.create_guarded_search_tool, store)

    mocks.get_retriever.assert_called_once_with(
        store,
        k=config.RERANK_CANDIDATE_K,
        filter_categories=config.HR_POLICY_CATEGORIES,
    )
    mocks.retriever.invoke.assert_called_once_with(QUESTION)


def test_guarded_tool_reports_not_found_without_candidates(mocks: Mocks) -> None:
    """No in-scope candidates means NOT_FOUND and no wasted rerank call."""
    mocks.retriever.invoke.return_value = []

    result = run(tools.create_guarded_search_tool, MagicMock())

    assert result == tools.NOT_FOUND_SENTINEL
    mocks.rerank_with_scores.assert_not_called()


def test_guarded_tool_reports_not_found_below_the_relevance_floor(
    mocks: Mocks,
) -> None:
    """Layer 2: a weak top result is refused, not passed to the model."""
    mocks.rerank_with_scores.return_value = [(LEAVE, config.RELEVANCE_THRESHOLD - 0.01)]

    result = run(tools.create_guarded_search_tool, MagicMock())

    assert result == tools.NOT_FOUND_SENTINEL


def test_guarded_tool_accepts_a_score_exactly_at_the_threshold(mocks: Mocks) -> None:
    """The floor is strict less-than: a score equal to the threshold passes."""
    mocks.rerank_with_scores.return_value = [(LEAVE, config.RELEVANCE_THRESHOLD)]

    result = run(tools.create_guarded_search_tool, MagicMock())

    assert result != tools.NOT_FOUND_SENTINEL
    assert "Annual leave is 24 days." in result


def test_guarded_tool_reports_not_found_for_an_empty_rerank(mocks: Mocks) -> None:
    """An empty rerank result is treated like no match."""
    mocks.rerank_with_scores.return_value = []

    assert (
        run(tools.create_guarded_search_tool, MagicMock()) == tools.NOT_FOUND_SENTINEL
    )


def test_guarded_tool_formats_cited_chunks_with_scores(mocks: Mocks) -> None:
    """Each chunk is cited with its source and relevance, in rank order."""
    result = run(tools.create_guarded_search_tool, MagicMock())

    assert result == (
        "[Source: leave.txt] (relevance: 0.90)\nAnnual leave is 24 days."
        "\n\n"
        "[Source: holidays.txt] (relevance: 0.50)\nTen public holidays."
    )
    mocks.rerank_with_scores.assert_called_once_with(
        QUESTION, [LEAVE, HOLIDAYS], top_n=config.TOP_K_RESULTS
    )


def test_chunk_without_a_source_is_labelled_not_fatal(mocks: Mocks) -> None:
    """Missing metadata degrades the citation instead of crashing the tool."""
    mocks.rerank_with_scores.return_value = [(Document(page_content="text"), 0.9)]

    result = run(tools.create_guarded_search_tool, MagicMock())

    assert result.startswith("[Source: unknown]")


def test_plain_tool_applies_no_filter_and_no_relevance_gate(mocks: Mocks) -> None:
    """The red-team baseline has neither guardrail layer."""
    store = MagicMock()

    result = run(tools.create_search_tool, store)

    mocks.get_retriever.assert_called_once_with(store, k=config.RERANK_CANDIDATE_K)
    mocks.rerank_with_scores.assert_not_called()
    assert result == (
        "[Source: leave.txt]\nAnnual leave is 24 days."
        "\n\n"
        "[Source: holidays.txt]\nTen public holidays."
    )
