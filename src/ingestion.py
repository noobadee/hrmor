"""09 · ingestion — the one place documents get loaded into Qdrant.
Orchestrates steps 04–08.

    local data/ files
        -> S3  raw/hr-policies/   +  raw/other-data/    (upload)
        -> S3  processed/...      (pdf/docx/pptx parsed to JSON, once — 05)
        -> chunk (06) -> embed (07) -> Qdrant collections (08)

Idempotent by default: a Qdrant collection that already has points in it is
left alone. Pass force=True to rebuild it from scratch: the collection is
dropped and recreated, which also purges chunks of edited or deleted
policies and picks up a changed embedding dimension. `ingest.py` (21) is
the runnable entry point; the app never ingests — it connects to what this
built.
"""

import glob
import logging
import os
from typing import TYPE_CHECKING

from app import config
from parser.document_loader import (
    get_s3_client,
    load_documents_from_s3,
    load_processed_documents_from_s3,
    resolve_bucket,
)
from parser.processor import process_raw_to_json
from splitter import split_into_chunks
from vector_store import build_vector_store, collection_exists

if TYPE_CHECKING:
    from types_boto3_s3.client import S3Client

logger = logging.getLogger(__name__)

_LOCAL_HR_GLOB = os.path.join("data", "*.txt")
_LOCAL_NOISE_GLOB = os.path.join("data", "noise", "*")


def upload_corpus_to_s3(s3_client: "S3Client | None" = None) -> None:
    """Push the local data/ files to the S3 raw zone.

    Overwrites — cheap and keeps S3 in sync with the repo. Paths are
    relative to the current directory, so run from the repo root.

    Args:
        s3_client: Optional pre-built S3 client (used by tests).

    Raises:
        ValueError: If S3_BUCKET_NAME is not set.
        boto3.exceptions.S3UploadFailedError: If an upload fails.
    """

    bucket = resolve_bucket(None)
    client = get_s3_client(s3_client)

    pairs = [
        (_LOCAL_HR_GLOB, config.RAW_HR_PREFIX),
        (_LOCAL_NOISE_GLOB, config.RAW_NOISE_PREFIX),
    ]

    for local_glob, prefix in pairs:
        files = sorted(f for f in glob.glob(local_glob) if os.path.isfile(f))

        if not files:
            logger.warning(
                "No local files match %s, nothing uploaded to s3://%s/%s "
                "(are you running from the repo root?)",
                local_glob,
                bucket,
                prefix,
            )

        for path in files:
            client.upload_file(
                Filename=path,
                Bucket=bucket,
                Key=f"{prefix}{os.path.basename(path)}",
            )

        logger.info("Uploaded %d file(s) -> s3://%s/%s", len(files), bucket, prefix)


def _should_skip(name: str, force: bool) -> bool:
    """Decide whether a collection can be left alone.

    Args:
        name: Qdrant collection name.
        force: True to rebuild regardless of what is there.

    Returns:
        True if the collection already has points and force is False.
    """

    if force or not collection_exists(name):
        return False

    logger.info(
        "Collection '%s' already populated — skipping (use --force to rebuild).",
        name,
    )

    return True


def ingest_hr_policies(force: bool = False) -> None:
    """Build the clean HR-only collection the app connects to.

    Reads the raw .txt policies directly (the HR zone holds plain text
    only); other file types in that prefix are not ingested here.

    Args:
        force: Drop and rebuild the collection even if it has points.

    Raises:
        RuntimeError: If the raw HR zone contains no .txt documents.
    """

    name = config.QDRANT_COLLECTION_NAME

    if _should_skip(name, force):
        return

    documents = load_documents_from_s3()

    if not documents:
        raise RuntimeError(
            f"No .txt documents found under s3://{config.S3_BUCKET_NAME}/"
            f"{config.RAW_HR_PREFIX} — check the upload step and the raw zone."
        )

    chunks = split_into_chunks(documents)

    build_vector_store(chunks, hybrid=True, collection_name=name, force_recreate=force)

    logger.info(
        "Ingested %d HR document(s) -> %d chunk(s) into '%s'.",
        len(documents),
        len(chunks),
        name,
    )


def ingest_noisy_corpus(force: bool = False) -> None:
    """Build the mixed HR + noise collection.

    Used by demo_reliability.py and redteam_test.py to test retrieval
    against real cross-domain noise. Raw pdf/docx/pptx are parsed into the
    processed JSON zone first — always on force=True, otherwise only when
    that zone is still empty.

    Args:
        force: Re-parse the raw zone and rebuild the collection even if it
            already has points.

    Raises:
        RuntimeError: If no processed documents exist after parsing.
        ProcessingError: If any raw file fails to parse (see processor.py);
            the collection is left untouched.
    """

    name = config.QDRANT_NOISY_COLLECTION_NAME

    if _should_skip(name, force):
        return

    if force:
        logger.info("Parsing raw files into the processed/ zone...")
        process_raw_to_json()

    documents = load_processed_documents_from_s3()

    if not documents:
        logger.info("Processed zone is empty — parsing raw files...")

        process_raw_to_json()
        documents = load_processed_documents_from_s3()

    if not documents:
        raise RuntimeError(
            "Still no processed documents after parsing — check the S3 raw zone."
        )

    chunks = split_into_chunks(documents)

    build_vector_store(chunks, hybrid=True, collection_name=name, force_recreate=force)

    logger.info(
        "Ingested %d document(s) (HR + noise) -> %d chunk(s) into '%s'.",
        len(documents),
        len(chunks),
        name,
    )


def run_ingestion(
    force: bool = False, hr: bool = True, noisy: bool = True, upload: bool = True
) -> None:
    """Run the selected ingestion steps.

    Args:
        force: Rebuild the selected collections even if populated.
        hr: Build the clean HR collection.
        noisy: Build the mixed HR + noise collection.
        upload: Upload the local data/ files to the S3 raw zone first.

    Raises:
        ValueError: If a required .env value is missing.
        RuntimeError: If a zone has no documents to ingest.
    """

    config.check_api_keys()

    if upload:
        upload_corpus_to_s3()

    if hr:
        ingest_hr_policies(force=force)

    if noisy:
        ingest_noisy_corpus(force=force)
