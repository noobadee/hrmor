"""04 · document_loader — read documents out of Amazon S3.

Two readers, nothing else:
  load_documents_from_s3()            — the raw .txt HR policies (raw zone)
  load_processed_documents_from_s3()  — the parsed JSON records (processed
                                        zone), written by processor.py (05)

Binary formats (.pdf/.docx/.pptx) are parsed in processor.py, not here —
this file only loads text that is already text.

AWS credentials are never read here: boto3 resolves them from its default
chain (environment variables, a named profile, or an IAM role).
"""

import json
import logging
from collections.abc import Iterator
from typing import TYPE_CHECKING

import boto3
from langchain_core.documents import Document

from app import config

if TYPE_CHECKING:
    from mypy_boto3_s3.client import S3Client

logger = logging.getLogger(__name__)


def extract_policy_category(text: str) -> str:
    """Extract the category from a policy document's header lines.

    Every policy file starts with a 'Policy Category: X' line (HR docs) or
    a 'Category: X' line (noise docs). Shared with processor.py (05).

    Args:
        text: Full document text.

    Returns:
        The category value from the first five lines, or "Unknown" if no
        category line is present.
    """
    for line in text.splitlines()[:5]:
        if line.strip().lower().startswith(("policy category:", "category:")):
            return line.split(":", 1)[1].strip()

    return "Unknown"


def load_documents_from_gcs(
    bucket_name: str = config.GCS_BUCKET_NAME,
    prefix: str = config.GCS_PREFIX,
) -> list[Document]:
    """List and download every .txt file under the given GCS prefix,
    returning one LangChain Document per file with source + category
    metadata."""

    client = storage.Client(project=config.PROJECT_ID)
    bucket = client.bucket(bucket_name)

    documents: list[Document] = []

    for blob in bucket.list_blobs(prefix=prefix):
        if not blob.name.endswith(".txt"):
            continue

        text = blob.download_as_text()
        filename = blob.name.rsplit("/", 1)[-1]
        documents.append(
            Document(
                page_content=text,
                metadata={
                    "source": filename,
                    "policy_category": extract_policy_category(text),
                    "gcs_path": f"gs://{bucket_name}/{blob.name}",
                },
            )
        )

    return documents


def load_processed_documents_from_gcs(
    bucket_name: str = config.GCS_BUCKET_NAME,
    prefixes: tuple[str, ...] = (
        config.PROCESSED_HR_PREFIX,
        config.PROCESSED_NOISE_PREFIX,
    ),
) -> list[Document]:
    """Read the processed zone (JSON records written by processor.py) and
    return LangChain Documents. No parsing here — just reading already-parsed
    text out of JSON. This is what the ingestion pipeline (09) calls."""

    client = storage.Client(project=config.PROJECT_ID)
    bucket = client.bucket(bucket_name)

    documents: list[Document] = []

    for prefix in prefixes:
        for blob in bucket.list_blobs(prefix=prefix):
            if not blob.name.endswith(".json"):
                continue

            record = json.loads(blob.download_as_text())
            documents.append(
                Document(
                    page_content=record["text"],
                    metadata={
                        "source": record["source"],
                        "policy_category": record["policy_category"],
                        "gcs_path": record["raw_gcs_path"],
                    },
                )
            )

    return documents
