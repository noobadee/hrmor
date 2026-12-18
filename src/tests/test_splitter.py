"""Unit tests for splitter."""

import logging

import pytest
from langchain_core.documents import Document

import splitter

METADATA = {
    "source": "leave.txt",
    "policy_category": "Leave",
    "s3_path": "s3://test-bucket/raw/hr-policies/leave.txt",
}


def make_document(text: str, **overrides: str) -> Document:
    """Build a Document with the standard metadata."""
    return Document(page_content=text, metadata={**METADATA, **overrides})


def test_short_document_becomes_one_chunk() -> None:
    """Text under the chunk size is returned unsplit."""
    chunks = splitter.split_into_chunks([make_document("Short policy.")])

    assert [chunk.page_content for chunk in chunks] == ["Short policy."]


def test_long_document_is_split_within_size() -> None:
    """A long document yields several chunks, none larger than the limit."""
    text = " ".join(f"word{i}" for i in range(400))

    chunks = splitter.split_into_chunks(
        [make_document(text)], chunk_size=100, chunk_overlap=20
    )

    assert len(chunks) > 1
    assert all(len(chunk.page_content) <= 100 for chunk in chunks)


def test_consecutive_chunks_overlap() -> None:
    """The end of one chunk reappears at the start of the next."""
    text = " ".join(f"word{i}" for i in range(400))

    chunks = splitter.split_into_chunks(
        [make_document(text)], chunk_size=100, chunk_overlap=30
    )

    shared_words = set(chunks[0].page_content.split()) & set(
        chunks[1].page_content.split()
    )
    assert shared_words


def test_metadata_carries_onto_every_chunk() -> None:
    """Each chunk keeps its parent's metadata."""
    text = " ".join(f"word{i}" for i in range(400))

    chunks = splitter.split_into_chunks(
        [make_document(text)], chunk_size=100, chunk_overlap=20
    )

    assert all(chunk.metadata["source"] == "leave.txt" for chunk in chunks)
    assert all(chunk.metadata["policy_category"] == "Leave" for chunk in chunks)
    assert all(chunk.metadata["s3_path"] == METADATA["s3_path"] for chunk in chunks)


def test_chunks_keep_document_order() -> None:
    """Chunks from the first document come before those of the second."""
    first = make_document("alpha " * 100, source="a.txt")
    second = make_document("beta " * 100, source="b.txt")

    chunks = splitter.split_into_chunks(
        [first, second], chunk_size=100, chunk_overlap=10
    )

    sources = [chunk.metadata["source"] for chunk in chunks]
    assert sources == sorted(sources)
    assert set(sources) == {"a.txt", "b.txt"}


def test_empty_input_returns_empty_list() -> None:
    """No documents in, no chunks out."""
    assert splitter.split_into_chunks([]) == []


def test_empty_document_is_logged_by_name(caplog: pytest.LogCaptureFixture) -> None:
    """A whitespace-only document yields no chunks and a named warning."""
    with caplog.at_level(logging.WARNING):
        chunks = splitter.split_into_chunks(
            [make_document("   \n  ", source="blank.txt")]
        )

    assert chunks == []
    assert "blank.txt" in caplog.text


@pytest.mark.parametrize(
    ("chunk_size", "chunk_overlap"),
    [(0, 0), (100, 150)],
)
def test_invalid_sizes_raise(chunk_size: int, chunk_overlap: int) -> None:
    """A non-positive size or an overlap above the size is rejected."""
    with pytest.raises(ValueError):
        splitter.split_into_chunks(
            [make_document("text")],
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
