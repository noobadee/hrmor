"""Unit tests for reranker (the Jina API is mocked; no network calls)."""

from collections.abc import Iterator
from unittest.mock import MagicMock

import pytest
import requests
from langchain_core.documents import Document

import reranker
from app import config

DOCS = [
    Document(page_content="alpha", metadata={"source": "a.txt"}),
    Document(page_content="beta", metadata={"source": "b.txt"}),
    Document(page_content="gamma", metadata={"source": "c.txt"}),
]


@pytest.fixture(autouse=True)
def clean_session_cache() -> Iterator[None]:
    """Reset the cached default session around every test."""
    reranker._default_session.cache_clear()
    yield
    reranker._default_session.cache_clear()


def make_session(results: list[dict]) -> MagicMock:
    """Fake session returning the given 'results' payload."""
    response = MagicMock()
    response.json.return_value = {"results": results}
    session = MagicMock()
    session.post.return_value = response
    return session


def test_rerank_with_scores_maps_indexes_back_to_documents() -> None:
    """Each result's index points at the original candidate."""
    session = make_session(
        [
            {"index": 2, "relevance_score": 0.9},
            {"index": 0, "relevance_score": 0.4},
        ]
    )

    ranked = reranker.rerank_with_scores("q", DOCS, top_n=2, session=session)

    assert ranked == [(DOCS[2], 0.9), (DOCS[0], 0.4)]


def test_results_are_sorted_by_score_even_if_api_order_differs() -> None:
    """The tool gates on ranked[0], so the highest score must come first."""
    session = make_session(
        [
            {"index": 1, "relevance_score": 0.2},
            {"index": 0, "relevance_score": 0.8},
        ]
    )

    ranked = reranker.rerank_with_scores("q", DOCS, session=session)

    assert [score for _doc, score in ranked] == [0.8, 0.2]


def test_request_payload_and_timeout() -> None:
    """The request carries the model, query, top_n and the chunk texts."""
    session = make_session([{"index": 0, "relevance_score": 0.5}])

    reranker.rerank_with_scores("my question", DOCS, top_n=3, session=session)

    call = session.post.call_args
    assert call.args[0] == reranker.JINA_RERANK_URL
    assert call.kwargs["json"] == {
        "model": config.RERANKER_MODEL_NAME,
        "query": "my question",
        "top_n": 3,
        "documents": ["alpha", "beta", "gamma"],
        "return_documents": False,
    }
    assert call.kwargs["timeout"] == reranker.RERANK_TIMEOUT


def test_no_candidates_makes_no_request() -> None:
    """An empty shortlist short-circuits before any API call."""
    session = MagicMock()

    assert reranker.rerank_with_scores("q", [], session=session) == []
    session.post.assert_not_called()


def test_rerank_returns_documents_only(monkeypatch: pytest.MonkeyPatch) -> None:
    """rerank() drops the scores."""
    session = make_session([{"index": 1, "relevance_score": 0.7}])
    monkeypatch.setattr(reranker, "_default_session", lambda: session)

    assert reranker.rerank("q", DOCS) == [DOCS[1]]


def test_http_error_reports_status_code() -> None:
    """A 429 becomes a RerankError naming the status."""
    response = MagicMock(status_code=429)
    response.raise_for_status.side_effect = requests.HTTPError(response=response)
    session = MagicMock()
    session.post.return_value = response

    with pytest.raises(reranker.RerankError, match="HTTP 429"):
        reranker.rerank_with_scores("q", DOCS, session=session)


def test_network_error_is_wrapped_without_leaking_details() -> None:
    """A timeout becomes a RerankError naming only the exception type."""
    session = MagicMock()
    session.post.side_effect = requests.Timeout("secret detail")

    with pytest.raises(reranker.RerankError, match="Timeout") as excinfo:
        reranker.rerank_with_scores("q", DOCS, session=session)

    assert "secret detail" not in str(excinfo.value)


@pytest.mark.parametrize(
    "payload",
    [
        {"detail": "bad"},
        {"results": [{"index": 0}]},
        {"results": [{"index": 99, "relevance_score": 0.5}]},
        {"results": [{"index": 0, "relevance_score": "high"}]},
        [],
    ],
)
def test_malformed_response_raises(payload: object) -> None:
    """Unusable responses raise RerankError, never KeyError or IndexError."""
    response = MagicMock()
    response.json.return_value = payload
    session = MagicMock()
    session.post.return_value = response

    with pytest.raises(reranker.RerankError, match="Unexpected response"):
        reranker.rerank_with_scores("q", DOCS, session=session)


def test_default_session_requires_an_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """A missing key fails clearly instead of sending 'Bearer None'."""
    monkeypatch.setattr(config, "JINA_API_KEY", None)

    with pytest.raises(ValueError, match="JINA_API_KEY"):
        reranker.rerank_with_scores("q", DOCS)


def test_default_session_is_built_once_with_the_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The authenticated session is created once and reused."""
    monkeypatch.setattr(config, "JINA_API_KEY", "test-key")
    builder = MagicMock()
    monkeypatch.setattr(reranker, "build_session", builder)

    first = reranker._default_session()
    second = reranker._default_session()

    assert first is second
    builder.assert_called_once_with("test-key")
