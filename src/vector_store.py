"""08 · vector_store — store chunk embeddings in Qdrant Cloud and search them.

Covers retrieval, metadata filtering, and hybrid (dense + sparse) search.

Two entry points:
  - build_vector_store(chunks, ...)  — embed + upsert. Only ingestion (09) calls this.
  - load_vector_store(name)          — connect to an EXISTING collection, no
                                       embedding. pipeline / evaluation use this.
"""

import logging
import uuid
from functools import lru_cache

from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStoreRetriever
from langchain_qdrant import FastEmbedSparse, QdrantVectorStore, RetrievalMode
from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchAny, PayloadSchemaType

from app import config
from embeddings import get_embeddings_model

logger = logging.getLogger(__name__)

_ID_NAMESPACE = uuid.UUID("5b9c1a1e-8b1a-4f7d-9d5e-2b6a7c9d1e3f")  # fixed, arbitrary
_SPARSE_MODEL = "Qdrant/bm25"
_CATEGORY_FIELD = "metadata.policy_category"

# The Qdrant REST client otherwise falls back to a 5 second timeout, which a
# 64-point hybrid upsert can exceed on a slow link.
_QDRANT_TIMEOUT_SECONDS = 30


def _qdrant_url() -> str:
    """Return the configured Qdrant URL.

    Raises:
        ValueError: If QDRANT_URL is not set. Without this check the client
            would silently fall back to localhost:6333.
    """

    if not config.QDRANT_URL:
        raise ValueError("No Qdrant URL: set QDRANT_URL in .env")

    return config.QDRANT_URL


@lru_cache(maxsize=1)
def _qdrant_client() -> QdrantClient:
    """One client for the process.

    collection_exists() is called a few times per startup and QdrantClient
    holds a connection pool.

    Raises:
        ValueError: If QDRANT_URL is not set.
    """

    return QdrantClient(
        url=_qdrant_url(),
        api_key=config.QDRANT_API_KEY,
        timeout=_QDRANT_TIMEOUT_SECONDS,
    )


def _retrieval_options(hybrid: bool) -> tuple[RetrievalMode, FastEmbedSparse | None]:
    """Return the retrieval mode and sparse embedder for a search mode.

    Args:
        hybrid: True for dense + sparse (BM25) search, False for dense only.

    Returns:
        The retrieval mode, and the sparse embedder (None when dense-only).
    """

    if hybrid:
        return RetrievalMode.HYBRID, FastEmbedSparse(model_name=_SPARSE_MODEL)

    return RetrievalMode.DENSE, None


def collection_exists(collection_name: str) -> bool:
    """Check that a collection exists and holds at least one point.

    Args:
        collection_name: Name of the Qdrant collection.

    Returns:
        True only if the collection exists AND has at least one point in it.
    """

    client = _qdrant_client()

    if not client.collection_exists(collection_name):
        return False

    return client.count(collection_name).count > 0


def load_vector_store(
    collection_name: str = config.QDRANT_COLLECTION_NAME,
    hybrid: bool = True,
) -> QdrantVectorStore:
    """Connect to an existing Qdrant collection — no embedding, no upsert.

    Args:
        collection_name: Collection to open.
        hybrid: Open in hybrid (dense + sparse) mode; the collection must
            have been built with hybrid=True.

    Returns:
        A vector store bound to the existing collection.

    Raises:
        RuntimeError: If the collection is missing or empty; the fix is
            always to run the ingestion pipeline once (`python ingest.py`).
        ValueError: If QDRANT_URL or the Jina API key is not set.
    """

    if not collection_exists(collection_name):
        raise RuntimeError(
            f"Qdrant collection '{collection_name}' is missing or empty. "
            f"Run `python ingest.py` once to ingest the corpus."
        )

    retrieval_mode, sparse_embedding = _retrieval_options(hybrid)

    return QdrantVectorStore.from_existing_collection(
        collection_name=collection_name,
        embedding=get_embeddings_model(),
        sparse_embedding=sparse_embedding,
        retrieval_mode=retrieval_mode,
        url=_qdrant_url(),
        api_key=config.QDRANT_API_KEY,
        timeout=_QDRANT_TIMEOUT_SECONDS,
    )


def _stable_chunk_id(chunk: Document) -> str:
    """Return a deterministic point ID from (source, chunk text).

    The same chunk always maps to the same Qdrant point ID. Without this,
    QdrantVectorStore.from_documents generates a fresh random ID every call,
    so re-running `ingest.py` would INSERT duplicate copies instead of
    overwriting. With stable IDs, re-ingestion is a true upsert.

    The ID deliberately ignores every other metadata field (including the
    storage path), so moving the raw files between buckets does not change
    it. Changing this formula would orphan every existing point.

    Args:
        chunk: The chunk to identify.

    Returns:
        A UUID string.
    """

    key = f"{chunk.metadata.get('source', '')}::{chunk.page_content}"

    return str(uuid.uuid5(_ID_NAMESPACE, key))


def build_vector_store(
    chunks: list[Document],
    hybrid: bool = True,
    collection_name: str = config.QDRANT_COLLECTION_NAME,
    force_recreate: bool = False,
) -> QdrantVectorStore:
    """Embed every chunk and upsert into a Qdrant Cloud collection.

    hybrid=True (the default, matching load_vector_store) also computes
    sparse (keyword/BM25) vectors — a DENSE-only collection built here
    can't later be opened in hybrid mode. collection_name defaults to the
    clean HR collection; ingestion also builds the mixed
    config.QDRANT_NOISY_COLLECTION_NAME.

    Re-ingesting upserts by stable ID. Chunks whose text no longer exists
    (an edited or deleted policy) are NOT removed unless force_recreate is
    True, which drops the collection first. That is also the only way to
    change the embedding dimension of an existing collection. The chunks
    are already in memory when the drop happens, but a failure during
    embedding or upsert afterwards leaves the collection empty or partial.

    Args:
        chunks: The chunks to embed and store.
        hybrid: Also store sparse vectors for hybrid search.
        collection_name: Target collection.
        force_recreate: Drop and recreate the collection before upserting.

    Returns:
        The vector store for the collection.

    Raises:
        ValueError: If chunks is empty (an empty collection would later
            look "missing" to load_vector_store), or QDRANT_URL or the Jina
            API key is not set.
    """

    if not chunks:
        raise ValueError(
            f"No chunks to ingest into '{collection_name}'; check the "
            "processed zone is populated"
        )

    retrieval_mode, sparse_embedding = _retrieval_options(hybrid)

    store = QdrantVectorStore.from_documents(
        documents=chunks,
        embedding=get_embeddings_model(),
        ids=[_stable_chunk_id(chunk) for chunk in chunks],
        url=_qdrant_url(),
        api_key=config.QDRANT_API_KEY,
        timeout=_QDRANT_TIMEOUT_SECONDS,
        collection_name=collection_name,
        sparse_embedding=sparse_embedding,
        retrieval_mode=retrieval_mode,
        force_recreate=force_recreate,
    )

    # Qdrant's query_points API (used under hybrid/dense search alike)
    # requires a payload index to filter on a field — without this,
    # get_retriever's filter_categories fails with "Index required but not
    # found". Idempotent, safe to call every time.
    store.client.create_payload_index(
        collection_name=collection_name,
        field_name=_CATEGORY_FIELD,
        field_schema=PayloadSchemaType.KEYWORD,
    )

    logger.info(
        "Upserted %d chunks into '%s' (%s)",
        len(chunks),
        collection_name,
        retrieval_mode.value,
    )
    return store


def get_retriever(
    vector_store: QdrantVectorStore,
    k: int = config.TOP_K_RESULTS,
    filter_categories: set[str] | list[str] | None = None,
) -> VectorStoreRetriever:
    """Turn a vector store into a retriever.

    Args:
        vector_store: The store to search.
        k: Number of results to return.
        filter_categories: Restrict results to an allow-list of policy
            categories — pass a single-element set for one category, or
            config.HR_POLICY_CATEGORIES for the hard scope guardrail in
            hr_assistant/tools.py's guarded search tool. None or empty
            means no filter.

    Returns:
        A retriever configured with k and the optional category filter.
    """

    search_kwargs: dict[str, int | Filter] = {"k": k}

    if filter_categories:
        search_kwargs["filter"] = Filter(
            must=[
                FieldCondition(
                    key=_CATEGORY_FIELD,
                    match=MatchAny(any=sorted(filter_categories)),
                )
            ]
        )

    return vector_store.as_retriever(search_kwargs=search_kwargs)
