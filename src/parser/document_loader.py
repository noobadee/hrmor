"""04 · document_loader — read documents out of Amazon S3.

Two readers, nothing else:
  load_documents_from_s3()            — the raw .txt HR policies (raw zone)
  load_processed_documents_from_s3()  — the parsed JSON records (processed
                                        zone), written by processor.py (05)

Binary formats (.pdf/.docx/.pptx) are parsed in processor.py, not here —
this file only loads text that is already text.

The S3 helpers (resolve_bucket, get_s3_client, iter_keys, read_object_bytes)
are public because processor.py (05) shares them.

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
    from types_boto3_s3.client import S3Client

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


def resolve_bucket(bucket_name: str | None) -> str:
    """Return the explicit bucket name, else the configured default.

    Args:
        bucket_name: Explicit bucket name, or None to use S3_BUCKET_NAME.

    Returns:
        The bucket name to use.

    Raises:
        ValueError: If neither an argument nor S3_BUCKET_NAME is set.
    """

    resolved = bucket_name or config.S3_BUCKET_NAME

    if not resolved:
        raise ValueError(
            "No S3 bucket configured: pass bucket_name or set S3_BUCKET_NAME in .env"
        )

    return resolved


def get_s3_client(s3_client: "S3Client | None" = None) -> "S3Client":
    """Return the injected client, else a new one for the configured region.

    Args:
        s3_client: Optional pre-built client (used by tests).

    Returns:
        An S3 client.
    """

    if s3_client is not None:
        return s3_client

    return boto3.client("s3", region_name=config.AWS_REGION)


def iter_keys(
    client: "S3Client", bucket: str, prefix: str, suffix: str
) -> Iterator[str]:
    """Yield every object key under a prefix that ends with the suffix.

    Uses a paginator because S3 returns at most 1000 keys per request.

    Args:
        client: S3 client.
        bucket: Bucket name.
        prefix: Key prefix to list.
        suffix: Required key suffix; an empty string matches every key.

    Yields:
        Matching object keys.
    """

    paginator = client.get_paginator("list_objects_v2")

    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            key = obj["Key"]
            if key.endswith(suffix):
                yield key


def read_object_bytes(client: "S3Client", bucket: str, key: str) -> bytes:
    """Download one object and return its raw bytes.

    Args:
        client: S3 client.
        bucket: Bucket name.
        key: Object key.

    Returns:
        The object body.

    Raises:
        botocore.exceptions.ClientError: On any S3 failure (access denied,
            missing bucket or key, ...).
    """

    response = client.get_object(Bucket=bucket, Key=key)
    body = response["Body"]

    try:
        return body.read()
    finally:
        body.close()


def _read_text(client: "S3Client", bucket: str, key: str) -> str:
    """Download one object and decode it as UTF-8.

    Raises:
        ValueError: If the object is not valid UTF-8.
        botocore.exceptions.ClientError: On any S3 failure.
    """

    raw = read_object_bytes(client, bucket, key)

    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"s3://{bucket}/{key} is not valid UTF-8 text") from exc


def _parse_processed_record(text: str, bucket: str, key: str) -> Document:
    """Convert one processed-zone JSON record into a Document.

    Raises:
        ValueError: If the text is not valid JSON, is not a JSON object, or
            lacks a required field. The message names the S3 location.
    """

    location = f"s3://{bucket}/{key}"

    try:
        record = json.loads(text)
        return Document(
            page_content=record["text"],
            metadata={
                "source": record["source"],
                "policy_category": record["policy_category"],
                "s3_path": record["raw_s3_path"],
            },
        )
    except json.JSONDecodeError as exc:
        raise ValueError(f"{location} is not valid JSON") from exc
    except (KeyError, TypeError) as exc:
        raise ValueError(
            f"{location} is not a JSON object with the required fields: {exc!r}"
        ) from exc


def load_documents_from_s3(
    bucket_name: str | None = None,
    prefix: str = config.RAW_HR_PREFIX,
    s3_client: "S3Client | None" = None,
) -> list[Document]:
    """Download every .txt file under an S3 prefix as LangChain Documents.

    Args:
        bucket_name: Bucket to read; defaults to S3_BUCKET_NAME.
        prefix: Key prefix to list, e.g. the raw HR policies zone.
        s3_client: Optional pre-built S3 client (used by tests).

    Returns:
        One Document per file, with source, policy_category and s3_path
        metadata.

    Raises:
        ValueError: If no bucket is configured or a file is not UTF-8.
        botocore.exceptions.ClientError: On any S3 failure.
    """

    bucket = resolve_bucket(bucket_name)
    client = get_s3_client(s3_client)

    documents: list[Document] = []

    for key in iter_keys(client, bucket, prefix, ".txt"):
        text = _read_text(client, bucket, key)
        documents.append(
            Document(
                page_content=text,
                metadata={
                    "source": key.rsplit("/", 1)[-1],
                    "policy_category": extract_policy_category(text),
                    "s3_path": f"s3://{bucket}/{key}",
                },
            )
        )

    logger.info(
        "Loaded %d raw documents from s3://%s/%s", len(documents), bucket, prefix
    )

    return documents


def load_processed_documents_from_s3(
    bucket_name: str | None = None,
    prefixes: tuple[str, ...] = (
        config.PROCESSED_HR_PREFIX,
        config.PROCESSED_NOISE_PREFIX,
    ),
    s3_client: "S3Client | None" = None,
) -> list[Document]:
    """Read the processed zone (JSON records written by processor.py).

    No parsing of PDFs or Office files happens here, only reading
    already-parsed text out of JSON. The ingestion pipeline (09) calls this.

    Args:
        bucket_name: Bucket to read; defaults to S3_BUCKET_NAME.
        prefixes: Key prefixes to read, HR and noise zones by default.
        s3_client: Optional pre-built S3 client (used by tests).

    Returns:
        One Document per JSON record.

    Raises:
        ValueError: If no bucket is configured, or a record is malformed.
        botocore.exceptions.ClientError: On any S3 failure.
    """

    bucket = resolve_bucket(bucket_name)
    client = get_s3_client(s3_client)

    documents: list[Document] = []

    for prefix in prefixes:
        for key in iter_keys(client, bucket, prefix, ".json"):
            text = _read_text(client, bucket, key)
            documents.append(_parse_processed_record(text, bucket, key))

    logger.info("Loaded %d processed documents from s3://%s", len(documents), bucket)

    return documents
