"""06 · splitter — chop each document into small, searchable, overlapping
chunks (config.CHUNK_SIZE / CHUNK_OVERLAP)."""

import logging

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app import config

logger = logging.getLogger(__name__)


def split_into_chunks(
    documents: list[Document],
    chunk_size: int = config.CHUNK_SIZE,
    chunk_overlap: int = config.CHUNK_OVERLAP,
) -> list[Document]:
    """Split documents into small overlapping chunks.

    Metadata (source, policy_category, s3_path) carries over onto every
    chunk automatically. Documents are split one at a time so that a
    document producing no chunks (empty or whitespace-only text) is logged
    by name instead of vanishing silently.

    Args:
        documents: Documents to split.
        chunk_size: Maximum characters per chunk.
        chunk_overlap: Characters shared between consecutive chunks.

    Returns:
        The chunks, in document order.

    Raises:
        ValueError: If chunk_size is not positive or chunk_overlap is
            larger than chunk_size.
    """

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    chunks: list[Document] = []

    for document in documents:
        document_chunks = text_splitter.split_documents([document])

        if not document_chunks:
            logger.warning(
                "No chunks produced for %s (empty text?)",
                document.metadata.get("source", "<unknown source>"),
            )

        chunks.extend(document_chunks)

    logger.info(
        "Split %d documents into %d chunks (size=%d, overlap=%d)",
        len(documents),
        len(chunks),
        chunk_size,
        chunk_overlap,
    )

    return chunks
