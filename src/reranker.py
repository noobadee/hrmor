"""10 · reranker — re-rank retrieved candidates with Jina's cross-encoder.

Retrieval (08) is fast but rough; the reranker reads the question and each
candidate chunk *together* and re-scores the shortlist. Plain REST call
through the shared Jina session (retries 429/5xx) — no extra SDK beyond
`requests`. See https://jina.ai/reranker/
"""

from functools import lru_cache

import requests
from langchain_core.documents import Document

from app import config
from jina_http import build_session

JINA_RERANK_URL = "https://api.jina.ai/v1/rerank"

# Tighter read timeout than ingestion uses: this call sits on the chat path.
RERANK_TIMEOUT = (5.0, 30.0)  # (connect, read) seconds


class RerankError(RuntimeError):
    """Raised when the Jina rerank API fails or returns a malformed reply."""


@lru_cache(maxsize=1)
def _default_session() -> requests.Session:
    """One authenticated session for the process.

    Raises:
        ValueError: If JINA_API_KEY is not set. Without this check the
            request would go out with a literal "Bearer None" header.
    """
    if not config.JINA_API_KEY:
        raise ValueError("No Jina API key: set JINA_API_KEY in .env")
    return build_session(config.JINA_API_KEY)


def rerank_with_scores(
    query: str,
    candidates: list[Document],
    top_n: int = config.TOP_K_RESULTS,
    session: requests.Session | None = None,
) -> list[tuple[Document, float]]:
    """Re-rank candidates with Jina, returning (Document, relevance_score) pairs.

    The guarded search tool (hr_assistant/tools.py) uses the scores to gate
    on relevance, not just reorder. candidates is typically a wider
    shortlist (see RERANK_CANDIDATE_K).

    Args:
        query: The user's question.
        candidates: Retrieved chunks to re-score.
        top_n: How many results to return.
        session: Optional pre-built session (used by tests).

    Returns:
        Up to top_n (Document, score) pairs, highest score first. Empty if
        there are no candidates.

    Raises:
        ValueError: If JINA_API_KEY is not set.
        RerankError: On a network failure, an HTTP error status, or a
            malformed response.
    """
    if not candidates:
        return []

    http = session if session is not None else _default_session()

    try:
        response = http.post(
            JINA_RERANK_URL,
            json={
                "model": config.RERANKER_MODEL_NAME,
                "query": query,
                "top_n": top_n,
                "documents": [candidate.page_content for candidate in candidates],
                "return_documents": False,
            },
            timeout=RERANK_TIMEOUT,
        )
        response.raise_for_status()
        payload = response.json()
    except requests.HTTPError as exc:
        status = exc.response.status_code if exc.response is not None else "?"
        raise RerankError(f"Jina rerank API returned HTTP {status}") from exc
    except requests.RequestException as exc:
        raise RerankError(f"Jina rerank request failed: {type(exc).__name__}") from exc

    # Each result carries an "index" back into the original candidate list.
    try:
        ranked = [
            (candidates[item["index"]], float(item["relevance_score"]))
            for item in payload["results"]
        ]
    except (KeyError, TypeError, IndexError, ValueError) as exc:
        raise RerankError("Unexpected response shape from the Jina rerank API") from exc

    # The guarded tool gates on ranked[0], so never rely on the API's order.
    ranked.sort(key=lambda pair: pair[1], reverse=True)
    return ranked


def rerank(
    query: str,
    candidates: list[Document],
    top_n: int = config.TOP_K_RESULTS,
) -> list[Document]:
    """Return just the re-ordered Documents, no scores.

    Thin wrapper around rerank_with_scores().

    Args:
        query: The user's question.
        candidates: Retrieved chunks to re-score.
        top_n: How many results to return.

    Returns:
        Up to top_n Documents, most relevant first.

    Raises:
        ValueError: If JINA_API_KEY is not set.
        RerankError: If the rerank call fails.
    """
    return [doc for doc, _score in rerank_with_scores(query, candidates, top_n)]
