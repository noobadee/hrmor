"""07 · embeddings — turn text into vectors using Jina.

Jina uses a plain API key (JINA_API_KEY), not cloud ADC-style auth — a
deliberate multi-vendor choice.

This is a thin client over Jina's REST API rather than the
langchain_community wrapper, which is being sunset upstream and sends
requests with no timeout, no retry and no status check.

jina-embeddings-v5 picks a task-specific adapter per request, so documents
are embedded with one task and queries with another (see EmbeddingTasks).
With both tasks None the payload is the plain {"input", "model"} request that
v2 expects.
"""

import logging
from dataclasses import dataclass

import requests
from langchain_core.embeddings import Embeddings
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from app import config

logger = logging.getLogger(__name__)

JINA_EMBEDDINGS_URL = "https://api.jina.ai/v1/embeddings"
DEFAULT_BATCH_SIZE = 64
REQUEST_TIMEOUT = (10.0, 60.0)  # (connect, read) seconds
_RETRY_TOTAL = 3
_RETRY_STATUSES = (429, 500, 502, 503, 504)


class EmbeddingError(RuntimeError):
    """Raised when the Jina embeddings API fails or returns a malformed reply."""


@dataclass(frozen=True)
class EmbeddingTasks:
    """The Jina `task` sent for each kind of text; None omits the parameter.

    Attributes:
        query: Task for embed_query, e.g. "retrieval.query".
        document: Task for embed_documents, e.g. "retrieval.passage".
    """

    query: str | None = None
    document: str | None = None


def _build_session(api_key: str) -> requests.Session:
    """Create a session with the auth header and retry on transient errors.

    POST is not retried by default, so it is allowed explicitly. Retries
    honour the Retry-After header and use exponential backoff.

    Args:
        api_key: The Jina API key, sent as a bearer token.

    Returns:
        A configured requests session.
    """

    retry = Retry(
        total=_RETRY_TOTAL,
        backoff_factor=1.0,
        status_forcelist=_RETRY_STATUSES,
        allowed_methods=frozenset({"POST"}),
        respect_retry_after_header=True,
        raise_on_status=False,  # return the last response so we report its status
    )

    session = requests.Session()
    session.headers.update(
        {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
    )
    session.mount("https://", HTTPAdapter(max_retries=retry))

    return session


class JinaEmbeddings(Embeddings):
    """LangChain-compatible embeddings backed by the Jina REST API."""

    def __init__(
        self,
        api_key: str,
        model_name: str,
        batch_size: int = DEFAULT_BATCH_SIZE,
        session: requests.Session | None = None,
        tasks: EmbeddingTasks = EmbeddingTasks(),
    ) -> None:
        """Create the client.

        Args:
            api_key: Jina API key.
            model_name: Jina embedding model id.
            batch_size: Maximum texts sent per request.
            session: Optional pre-built session (used by tests).
            tasks: Jina task per text kind; the default sends no task.

        Raises:
            ValueError: If the key or model name is empty, or batch_size is
                not positive.
        """

        if not api_key:
            raise ValueError("A Jina API key is required")

        if not model_name:
            raise ValueError("A Jina embedding model name is required")

        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")

        self._model_name = model_name
        self._batch_size = batch_size
        self._tasks = tasks
        self._session = session if session is not None else _build_session(api_key)

    def _embed_batch(self, texts: list[str], task: str | None) -> list[list[float]]:
        """Embed one batch with a single API request.

        Args:
            texts: The texts to embed.
            task: Jina task to request, or None to omit the parameter.

        Returns:
            One vector per text, in input order.

        Raises:
            EmbeddingError: On a network failure, an HTTP error status, a
                malformed response, or a wrong number of vectors.
        """

        body: dict[str, str | list[str]] = {
            "input": texts,
            "model": self._model_name,
        }

        if task:
            body["task"] = task

        try:
            response = self._session.post(
                JINA_EMBEDDINGS_URL,
                json=body,
                timeout=REQUEST_TIMEOUT,
            )
            response.raise_for_status()
            payload = response.json()
        except requests.HTTPError as exc:
            status = exc.response.status_code if exc.response is not None else "?"
            raise EmbeddingError(f"Jina embeddings API returned HTTP {status}") from exc
        except requests.RequestException as exc:
            raise EmbeddingError(
                f"Jina embeddings request failed: {type(exc).__name__}"
            ) from exc

        try:
            ordered = sorted(payload["data"], key=lambda item: item["index"])
            vectors = [item["embedding"] for item in ordered]
        except (KeyError, TypeError) as exc:
            raise EmbeddingError(
                "Unexpected response shape from the Jina embeddings API"
            ) from exc

        if len(vectors) != len(texts):
            raise EmbeddingError(
                f"Expected {len(texts)} embeddings from Jina, got {len(vectors)}"
            )

        return vectors

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed documents, splitting them into batches.

        Args:
            texts: The texts to embed.

        Returns:
            One vector per text, in input order.

        Raises:
            EmbeddingError: If any request fails.
        """

        vectors: list[list[float]] = []

        for start in range(0, len(texts), self._batch_size):
            batch = texts[start : start + self._batch_size]
            vectors.extend(self._embed_batch(batch, self._tasks.document))

        return vectors

    def embed_query(self, text: str) -> list[float]:
        """Embed a single query.

        Args:
            text: The query text.

        Returns:
            The query vector.

        Raises:
            EmbeddingError: If the request fails.
        """

        return self._embed_batch([text], self._tasks.query)[0]


def get_embeddings_model(
    api_key: str | None = None,
    model_name: str | None = None,
) -> JinaEmbeddings:
    """Return a Jina embeddings model.

    Args:
        api_key: Jina API key; defaults to JINA_API_KEY from config.
        model_name: Model id; defaults to EMBEDDING_MODEL_NAME from config.

    Returns:
        A ready-to-use embeddings model. Query and document tasks come from
        EMBEDDING_QUERY_TASK and EMBEDDING_DOCUMENT_TASK (empty means none).

    Raises:
        ValueError: If no API key is available.
    """

    resolved_key = api_key or config.JINA_API_KEY

    if not resolved_key:
        raise ValueError("No Jina API key: set JINA_API_KEY in .env")

    return JinaEmbeddings(
        api_key=resolved_key,
        model_name=model_name or config.EMBEDDING_MODEL_NAME,
        tasks=EmbeddingTasks(
            query=config.EMBEDDING_QUERY_TASK or None,
            document=config.EMBEDDING_DOCUMENT_TASK or None,
        ),
    )
