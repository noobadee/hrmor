"""Unit tests for embeddings (the Jina API is mocked; no network calls)."""

from unittest.mock import MagicMock

import pytest
import requests
from requests.adapters import HTTPAdapter

import embeddings
from app import config


def make_session() -> MagicMock:
    """Fake session whose reply embeds each text as [float(int(text))].

    Results are returned in reverse order, so tests also prove the client
    restores input order from the "index" field.
    """
    session = MagicMock()

    def post(url: str, json: dict, timeout: tuple[float, float]) -> MagicMock:
        data = [
            {"index": i, "embedding": [float(int(text))]}
            for i, text in enumerate(json["input"])
        ]
        response = MagicMock()
        response.json.return_value = {"data": list(reversed(data))}
        return response

    session.post.side_effect = post
    return session


def make_model(session: MagicMock, batch_size: int = 64) -> embeddings.JinaEmbeddings:
    """Build a model around a fake session."""
    return embeddings.JinaEmbeddings(
        api_key="test-key",
        model_name="jina-test-model",
        batch_size=batch_size,
        session=session,
    )


def test_embed_documents_restores_input_order() -> None:
    """Vectors come back in input order even if the API reorders them."""
    model = make_model(make_session())

    vectors = model.embed_documents(["3", "1", "2"])

    assert vectors == [[3.0], [1.0], [2.0]]


def test_embed_documents_splits_into_batches() -> None:
    """150 texts at batch size 64 take three requests, in order."""
    session = make_session()
    model = make_model(session, batch_size=64)
    texts = [str(i) for i in range(150)]

    vectors = model.embed_documents(texts)

    assert session.post.call_count == 3
    assert [
        len(call.kwargs["json"]["input"]) for call in session.post.call_args_list
    ] == [
        64,
        64,
        22,
    ]
    assert vectors == [[float(i)] for i in range(150)]


def test_embed_documents_empty_makes_no_request() -> None:
    """No texts means no API call."""
    session = make_session()

    assert make_model(session).embed_documents([]) == []
    session.post.assert_not_called()


def test_embed_query_returns_one_vector() -> None:
    """A query is embedded as a single flat vector."""
    assert make_model(make_session()).embed_query("7") == [7.0]


def test_request_sends_model_url_and_timeout_but_no_key() -> None:
    """The payload carries the model; the key travels only in session headers."""
    session = make_session()

    make_model(session).embed_documents(["1"])

    call = session.post.call_args
    assert call.args[0] == embeddings.JINA_EMBEDDINGS_URL
    assert call.kwargs["json"] == {"input": ["1"], "model": "jina-test-model"}
    assert call.kwargs["timeout"] == embeddings.REQUEST_TIMEOUT
    assert "test-key" not in str(call)


def test_documents_and_queries_use_their_own_task() -> None:
    """Documents request the document task, queries the query task."""
    session = make_session()
    model = embeddings.JinaEmbeddings(
        api_key="test-key",
        model_name="jina-test-model",
        session=session,
        tasks=embeddings.EmbeddingTasks(
            query="retrieval.query", document="retrieval.passage"
        ),
    )

    model.embed_documents(["1", "2"])
    document_body = session.post.call_args.kwargs["json"]
    model.embed_query("3")
    query_body = session.post.call_args.kwargs["json"]

    assert document_body["task"] == "retrieval.passage"
    assert query_body["task"] == "retrieval.query"
    assert query_body["model"] == "jina-test-model"


def test_every_document_batch_carries_the_task() -> None:
    """The task is sent on each batch, not just the first."""
    session = make_session()
    model = embeddings.JinaEmbeddings(
        api_key="test-key",
        model_name="jina-test-model",
        batch_size=2,
        session=session,
        tasks=embeddings.EmbeddingTasks(document="retrieval.passage"),
    )

    model.embed_documents(["1", "2", "3"])

    bodies = [call.kwargs["json"] for call in session.post.call_args_list]
    assert [body["task"] for body in bodies] == ["retrieval.passage"] * 2


def test_no_task_key_is_sent_when_tasks_are_none() -> None:
    """With no tasks configured the payload has no 'task' key at all."""
    session = make_session()

    make_model(session).embed_query("1")

    assert "task" not in session.post.call_args.kwargs["json"]


def test_http_error_reports_status_code() -> None:
    """A 429 becomes an EmbeddingError naming the status."""
    response = MagicMock(status_code=429)
    response.raise_for_status.side_effect = requests.HTTPError(response=response)
    session = MagicMock()
    session.post.return_value = response

    with pytest.raises(embeddings.EmbeddingError, match="HTTP 429"):
        make_model(session).embed_documents(["1"])


def test_network_error_is_wrapped_without_leaking_details() -> None:
    """A timeout becomes an EmbeddingError naming only the exception type."""
    session = MagicMock()
    session.post.side_effect = requests.Timeout("secret detail")

    with pytest.raises(embeddings.EmbeddingError, match="Timeout") as excinfo:
        make_model(session).embed_documents(["1"])

    assert "secret detail" not in str(excinfo.value)


@pytest.mark.parametrize("payload", [{"detail": "bad"}, {"data": [{"index": 0}]}, []])
def test_malformed_response_raises(payload: object) -> None:
    """Responses without usable data raise EmbeddingError, not KeyError."""
    response = MagicMock()
    response.json.return_value = payload
    session = MagicMock()
    session.post.return_value = response

    with pytest.raises(embeddings.EmbeddingError, match="Unexpected response"):
        make_model(session).embed_documents(["1"])


def test_wrong_vector_count_raises() -> None:
    """Fewer vectors than texts is an error, never a silent misalignment."""
    response = MagicMock()
    response.json.return_value = {"data": [{"index": 0, "embedding": [1.0]}]}
    session = MagicMock()
    session.post.return_value = response

    with pytest.raises(embeddings.EmbeddingError, match="Expected 2"):
        make_model(session).embed_documents(["1", "2"])


@pytest.mark.parametrize(
    ("api_key", "model_name", "batch_size"),
    [("", "m", 1), ("k", "", 1), ("k", "m", 0)],
)
def test_constructor_validates_arguments(
    api_key: str, model_name: str, batch_size: int
) -> None:
    """Empty key, empty model name or a non-positive batch size is rejected."""
    with pytest.raises(ValueError):
        embeddings.JinaEmbeddings(api_key, model_name, batch_size)


def test_real_session_has_auth_header_and_post_retries() -> None:
    """The built session authenticates and retries POST on rate limits."""
    session = embeddings._build_session("test-key")

    assert session.headers["Authorization"] == "Bearer test-key"
    adapter = session.get_adapter("https://api.jina.ai")
    assert isinstance(adapter, HTTPAdapter)
    retry = adapter.max_retries
    assert retry.allowed_methods is not None
    assert "POST" in retry.allowed_methods
    assert retry.status_forcelist is not None
    assert 429 in retry.status_forcelist
    assert retry.total == 3


def test_get_embeddings_model_uses_config(monkeypatch: pytest.MonkeyPatch) -> None:
    """Defaults come from config at call time."""
    monkeypatch.setattr(config, "JINA_API_KEY", "cfg-key")
    monkeypatch.setattr(config, "EMBEDDING_MODEL_NAME", "cfg-model")
    monkeypatch.setattr(
        config, "EMBEDDING_QUERY_TASK", "retrieval.query", raising=False
    )
    monkeypatch.setattr(
        config, "EMBEDDING_DOCUMENT_TASK", "retrieval.passage", raising=False
    )

    model = embeddings.get_embeddings_model()

    assert model._model_name == "cfg-model"
    assert model._tasks == embeddings.EmbeddingTasks(
        query="retrieval.query", document="retrieval.passage"
    )


def test_get_embeddings_model_empty_task_means_no_task(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An empty task setting (for models without adapters) is treated as None."""
    monkeypatch.setattr(config, "JINA_API_KEY", "cfg-key")
    monkeypatch.setattr(config, "EMBEDDING_QUERY_TASK", "", raising=False)
    monkeypatch.setattr(config, "EMBEDDING_DOCUMENT_TASK", "", raising=False)

    model = embeddings.get_embeddings_model()

    assert model._tasks == embeddings.EmbeddingTasks(query=None, document=None)


def test_get_embeddings_model_without_key_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A missing key fails with a clear message."""
    monkeypatch.setattr(config, "JINA_API_KEY", None)

    with pytest.raises(ValueError, match="JINA_API_KEY"):
        embeddings.get_embeddings_model()
