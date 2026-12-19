"""Unit tests for vector_store (Qdrant, Jina and FastEmbed are all mocked)."""

from collections.abc import Iterator
from unittest.mock import MagicMock

import pytest
from langchain_core.documents import Document
from langchain_qdrant import RetrievalMode
from qdrant_client.models import FieldCondition, Filter, MatchAny, PayloadSchemaType

import vector_store
from app import config

# The real lru_cache-wrapped factory; tests may temporarily patch the module name.
_REAL_CLIENT_FACTORY = vector_store._qdrant_client


@pytest.fixture(autouse=True)
def isolated_state(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Give every test a configured Qdrant URL and a clean client cache."""
    monkeypatch.setattr(config, "QDRANT_URL", "https://qdrant.example.com")
    monkeypatch.setattr(config, "QDRANT_API_KEY", "qdrant-test-key")
    _REAL_CLIENT_FACTORY.cache_clear()
    yield
    _REAL_CLIENT_FACTORY.cache_clear()


@pytest.fixture
def mock_sparse_class(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """Replace FastEmbedSparse so no sparse model is ever downloaded."""
    sparse_class = MagicMock()
    monkeypatch.setattr(vector_store, "FastEmbedSparse", sparse_class)
    return sparse_class


@pytest.fixture
def mock_store_class(
    monkeypatch: pytest.MonkeyPatch, mock_sparse_class: MagicMock
) -> MagicMock:
    """Replace QdrantVectorStore and the embeddings factory (and the sparse model)."""
    store_class = MagicMock()
    monkeypatch.setattr(vector_store, "QdrantVectorStore", store_class)
    monkeypatch.setattr(vector_store, "get_embeddings_model", lambda: "embeddings")
    return store_class


def make_chunk(text: str = "text", source: str = "leave.txt", **extra: str) -> Document:
    """Build a chunk with source metadata."""
    return Document(page_content=text, metadata={"source": source, **extra})


def patch_client(
    monkeypatch: pytest.MonkeyPatch, exists: bool, count: int = 0
) -> MagicMock:
    """Make _qdrant_client return a fake with the given collection state."""
    client = MagicMock()
    client.collection_exists.return_value = exists
    client.count.return_value.count = count
    monkeypatch.setattr(vector_store, "_qdrant_client", lambda: client)
    return client


def test_stable_chunk_id_is_pinned() -> None:
    """The ID formula must never change, or re-ingestion would duplicate points."""
    chunk = make_chunk("Employees get 24 days.")

    assert (
        vector_store._stable_chunk_id(chunk) == "b23360bf-21a3-5dff-8680-c16cbe003fac"
    )


def test_stable_chunk_id_depends_on_source_and_text_only() -> None:
    """Storage paths do not affect the ID; source and text do."""
    base = make_chunk("body", s3_path="s3://a/x")

    same = make_chunk("body", s3_path="s3://other-bucket/y")
    other_text = make_chunk("different")
    other_source = make_chunk("body", source="holidays.txt")

    assert vector_store._stable_chunk_id(base) == vector_store._stable_chunk_id(same)
    assert vector_store._stable_chunk_id(base) != vector_store._stable_chunk_id(
        other_text
    )
    assert vector_store._stable_chunk_id(base) != vector_store._stable_chunk_id(
        other_source
    )


@pytest.mark.parametrize(
    ("exists", "count", "expected"),
    [(False, 0, False), (True, 0, False), (True, 3, True)],
)
def test_collection_exists_requires_points(
    monkeypatch: pytest.MonkeyPatch, exists: bool, count: int, expected: bool
) -> None:
    """A collection counts as present only if it has at least one point."""
    patch_client(monkeypatch, exists, count)

    assert vector_store.collection_exists("hr") is expected


def test_qdrant_client_requires_url(monkeypatch: pytest.MonkeyPatch) -> None:
    """A missing URL fails loudly instead of falling back to localhost."""
    monkeypatch.setattr(config, "QDRANT_URL", None)

    with pytest.raises(ValueError, match="QDRANT_URL"):
        vector_store._qdrant_client()


def test_qdrant_client_is_cached_and_uses_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One client per process, created with the URL, key and timeout."""
    client_class = MagicMock()
    monkeypatch.setattr(vector_store, "QdrantClient", client_class)

    first = vector_store._qdrant_client()
    second = vector_store._qdrant_client()

    assert first is second
    client_class.assert_called_once_with(
        url="https://qdrant.example.com",
        api_key="qdrant-test-key",
        timeout=vector_store._QDRANT_TIMEOUT_SECONDS,
    )


def test_load_vector_store_missing_collection_points_at_ingest(
    monkeypatch: pytest.MonkeyPatch, mock_store_class: MagicMock
) -> None:
    """A missing or empty collection raises with the fix in the message."""
    patch_client(monkeypatch, exists=False)

    with pytest.raises(RuntimeError, match=r"ingest\.py"):
        vector_store.load_vector_store("hr")

    mock_store_class.from_existing_collection.assert_not_called()


def test_load_vector_store_hybrid(
    monkeypatch: pytest.MonkeyPatch,
    mock_store_class: MagicMock,
    mock_sparse_class: MagicMock,
) -> None:
    """Hybrid mode wires in the BM25 sparse model."""
    patch_client(monkeypatch, exists=True, count=5)

    vector_store.load_vector_store("hr", hybrid=True)

    kwargs = mock_store_class.from_existing_collection.call_args.kwargs
    assert kwargs["collection_name"] == "hr"
    assert kwargs["retrieval_mode"] == RetrievalMode.HYBRID
    assert kwargs["sparse_embedding"] is not None
    assert kwargs["url"] == "https://qdrant.example.com"
    assert kwargs["timeout"] == vector_store._QDRANT_TIMEOUT_SECONDS
    mock_sparse_class.assert_called_once_with(model_name="Qdrant/bm25")


def test_load_vector_store_dense(
    monkeypatch: pytest.MonkeyPatch,
    mock_store_class: MagicMock,
    mock_sparse_class: MagicMock,
) -> None:
    """Dense mode loads no sparse model."""
    patch_client(monkeypatch, exists=True, count=5)

    vector_store.load_vector_store("hr", hybrid=False)

    kwargs = mock_store_class.from_existing_collection.call_args.kwargs
    assert kwargs["retrieval_mode"] == RetrievalMode.DENSE
    assert kwargs["sparse_embedding"] is None
    mock_sparse_class.assert_not_called()


def test_build_vector_store_upserts_with_stable_ids_and_indexes_category(
    mock_store_class: MagicMock,
) -> None:
    """Chunks are upserted with deterministic IDs, then the filter index is made."""
    chunks = [make_chunk("one"), make_chunk("two")]
    store = mock_store_class.from_documents.return_value

    result = vector_store.build_vector_store(chunks, hybrid=True, collection_name="hr")

    kwargs = mock_store_class.from_documents.call_args.kwargs
    assert kwargs["documents"] == chunks
    assert kwargs["ids"] == [vector_store._stable_chunk_id(c) for c in chunks]
    assert kwargs["collection_name"] == "hr"
    assert kwargs["retrieval_mode"] == RetrievalMode.HYBRID
    assert kwargs["timeout"] == vector_store._QDRANT_TIMEOUT_SECONDS
    store.client.create_payload_index.assert_called_once_with(
        collection_name="hr",
        field_name="metadata.policy_category",
        field_schema=PayloadSchemaType.KEYWORD,
    )
    assert result is store


def test_build_vector_store_forwards_force_recreate(
    mock_store_class: MagicMock,
) -> None:
    """force_recreate defaults to False and is passed through when set."""
    vector_store.build_vector_store([make_chunk()], collection_name="hr")
    default_kwargs = mock_store_class.from_documents.call_args.kwargs

    vector_store.build_vector_store(
        [make_chunk()], collection_name="hr", force_recreate=True
    )
    forced_kwargs = mock_store_class.from_documents.call_args.kwargs

    assert default_kwargs["force_recreate"] is False
    assert forced_kwargs["force_recreate"] is True


def test_build_vector_store_dense_only(mock_store_class: MagicMock) -> None:
    """hybrid=False builds a dense-only collection with no sparse model."""
    vector_store.build_vector_store([make_chunk()], hybrid=False)

    kwargs = mock_store_class.from_documents.call_args.kwargs
    assert kwargs["retrieval_mode"] == RetrievalMode.DENSE
    assert kwargs["sparse_embedding"] is None


def test_build_vector_store_rejects_empty_input(mock_store_class: MagicMock) -> None:
    """No chunks means no collection is created."""
    with pytest.raises(ValueError, match="No chunks"):
        vector_store.build_vector_store([], collection_name="hr")

    mock_store_class.from_documents.assert_not_called()


def test_get_retriever_without_filter() -> None:
    """With no categories only k is passed."""
    store = MagicMock()

    vector_store.get_retriever(store, k=3)

    store.as_retriever.assert_called_once_with(search_kwargs={"k": 3})


@pytest.mark.parametrize("empty", [None, set(), []])
def test_get_retriever_empty_filter_is_no_filter(
    empty: set[str] | list[str] | None,
) -> None:
    """None and empty collections both mean 'no category restriction'."""
    store = MagicMock()

    vector_store.get_retriever(store, k=3, filter_categories=empty)

    assert "filter" not in store.as_retriever.call_args.kwargs["search_kwargs"]


def test_get_retriever_filters_on_sorted_categories() -> None:
    """The filter is an allow-list, sorted so queries are deterministic."""
    store = MagicMock()

    vector_store.get_retriever(store, k=4, filter_categories={"Leave", "Holidays"})

    search_kwargs = store.as_retriever.call_args.kwargs["search_kwargs"]
    assert search_kwargs["k"] == 4
    assert search_kwargs["filter"] == Filter(
        must=[
            FieldCondition(
                key="metadata.policy_category",
                match=MatchAny(any=["Holidays", "Leave"]),
            )
        ]
    )
