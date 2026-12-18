"""05 · processor — parse raw files to plain text, once.

    raw/<prefix>/file.pdf|docx|pptx|txt  --parse-->  processed/<prefix>/file.json

Called by the ingestion pipeline (09) so PDFs/DOCX/PPTX are parsed a single
time, not on every vector-store rebuild. document_loader.py (04) then reads
the JSON back. .txt files are copied through the same path so the ingestion
pipeline only ever reads the processed zone.
"""

import io
import json
import logging
from collections.abc import Callable
from pathlib import PurePosixPath
from typing import TYPE_CHECKING
from zipfile import BadZipFile

from docx import Document as DocxReader
from docx.opc.exceptions import PackageNotFoundError as DocxPackageNotFoundError
from docx.oxml.ns import qn
from docx.table import Table as DocxTable
from docx.text.paragraph import Paragraph as DocxParagraph
from pptx import Presentation
from pptx.exc import PackageNotFoundError as PptxPackageNotFoundError
from pypdf import PdfReader
from pypdf.errors import PyPdfError

from app import config
from parser.document_loader import (
    extract_policy_category,
    get_s3_client,
    iter_keys,
    read_object_bytes,
    resolve_bucket,
)

if TYPE_CHECKING:
    from types_boto3_s3.client import S3Client

logger = logging.getLogger(__name__)

_RAW_TO_PROCESSED = {
    config.RAW_HR_PREFIX: config.PROCESSED_HR_PREFIX,
    config.RAW_NOISE_PREFIX: config.PROCESSED_NOISE_PREFIX,
}

# Errors that mean "this one file is bad", as opposed to an S3 or
# configuration failure, which must abort the run.
_PARSE_ERRORS = (
    ValueError,
    KeyError,
    BadZipFile,
    PyPdfError,
    DocxPackageNotFoundError,
    PptxPackageNotFoundError,
)


class ProcessingError(RuntimeError):
    """Raised after a run in which one or more raw files could not be processed."""


def _parse_pdf(raw_bytes: bytes) -> str:
    """Extract the text of every page of a PDF.

    Args:
        raw_bytes: The PDF file content.

    Returns:
        Page texts joined by newlines. Image-only pages contribute nothing.
    """

    reader = PdfReader(io.BytesIO(raw_bytes))

    return "\n".join(page.extract_text() or "" for page in reader.pages)


def _table_rows_to_text(rows: list[list[str]]) -> str:
    """Render table rows as text, one line per row, cells joined by ' | '."""

    return "\n".join(" | ".join(cell.strip() for cell in row) for row in rows)


def _parse_docx(raw_bytes: bytes) -> str:
    """Extract paragraphs and tables from a Word document, in body order.

    Tables matter for HR policies (leave entitlements, approval limits), and
    `doc.paragraphs` alone skips them, so the body is walked element by
    element.

    Args:
        raw_bytes: The .docx file content.

    Returns:
        Paragraph text and table rows joined by newlines.
    """

    doc = DocxReader(io.BytesIO(raw_bytes))
    blocks: list[str] = []

    for child in doc.element.body.iterchildren():
        if child.tag == qn("w:p"):
            blocks.append(DocxParagraph(child, doc).text)
        elif child.tag == qn("w:tbl"):
            table = DocxTable(child, doc)
            blocks.append(
                _table_rows_to_text(
                    [[cell.text for cell in row.cells] for row in table.rows]
                )
            )

    return "\n".join(blocks)


def _parse_pptx(raw_bytes: bytes) -> str:
    """Extract titles, text frames and tables from a PowerPoint deck.

    Args:
        raw_bytes: The .pptx file content.

    Returns:
        Slide text joined by newlines. Speaker notes and grouped shapes are
        not extracted.
    """

    prs = Presentation(io.BytesIO(raw_bytes))
    lines: list[str] = []

    for slide in prs.slides:
        title = slide.shapes.title

        if title is not None:
            lines.append(title.text)

        for shape in slide.shapes:
            if title is not None and shape.shape_id == title.shape_id:
                continue

            if shape.has_text_frame:
                lines.append(shape.text_frame.text)
            elif shape.has_table:
                rows = [[cell.text for cell in row.cells] for row in shape.table.rows]
                lines.append(_table_rows_to_text(rows))

    return "\n".join(lines)


_PARSERS: dict[str, Callable[[bytes], str]] = {
    ".pdf": _parse_pdf,
    ".docx": _parse_docx,
    ".pptx": _parse_pptx,
}
_SUPPORTED_EXTENSIONS = frozenset({".txt", *_PARSERS})


def parse_document(key: str, raw_bytes: bytes) -> str:
    """Return a file's plain text, dispatching on its extension.

    Args:
        key: Object key or filename; only the extension is used.
        raw_bytes: The file content.

    Returns:
        The extracted plain text.

    Raises:
        ValueError: If the extension is unsupported, a .txt file is not
            UTF-8, or the file contains no extractable text (for example a
            scanned PDF). Library-specific parse errors also propagate.
    """

    ext = PurePosixPath(key).suffix.lower()

    if ext == ".txt":
        try:
            text = raw_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(f"{key} is not valid UTF-8 text") from exc
    else:
        parser = _PARSERS.get(ext)

        if parser is None:
            raise ValueError(f"No parser registered for file extension {ext!r} ({key})")

        text = parser(raw_bytes)

    if not text.strip():
        raise ValueError(f"{key} contains no extractable text (scanned or empty?)")

    return text


def process_raw_to_json(
    bucket_name: str | None = None,
    s3_client: "S3Client | None" = None,
) -> int:
    """Parse every raw file and write it as a processed JSON record in S3.

    Each record holds exactly what load_processed_documents_from_s3() reads
    back: source, policy_category, text, raw_s3_path. Files that cannot be
    parsed do not stop the run: they are logged, the remaining files are
    processed, and a ProcessingError listing them is raised at the end.
    Unsupported file types are skipped with a warning.

    Args:
        bucket_name: Bucket to use; defaults to S3_BUCKET_NAME.
        s3_client: Optional pre-built S3 client (used by tests).

    Returns:
        The number of records written.

    Raises:
        ValueError: If no bucket is configured.
        ProcessingError: If any file failed to parse, or two raw files map
            to the same processed record name.
        botocore.exceptions.ClientError: On any S3 failure.
    """

    bucket = resolve_bucket(bucket_name)
    client = get_s3_client(s3_client)

    written: dict[str, str] = {}  # processed key -> raw key that produced it
    failures: list[str] = []
    skipped = 0

    for raw_prefix, processed_prefix in _RAW_TO_PROCESSED.items():
        for key in iter_keys(client, bucket, raw_prefix, ""):
            filename = key.rsplit("/", 1)[-1]

            if not filename:  # folder placeholder object
                continue

            path = PurePosixPath(filename)

            if path.suffix.lower() not in _SUPPORTED_EXTENSIONS:
                logger.warning("Skipping unsupported file: %s", key)
                skipped += 1
                continue

            processed_key = f"{processed_prefix}{path.stem}.json"

            if processed_key in written:
                message = (
                    f"{key} collides with {written[processed_key]} "
                    f"(both map to {processed_key})"
                )
                logger.error(message)
                failures.append(message)
                continue

            try:
                text = parse_document(key, read_object_bytes(client, bucket, key))
            except _PARSE_ERRORS:
                logger.exception("Failed to parse %s", key)
                failures.append(key)
                continue

            record = {
                "source": filename,
                "policy_category": extract_policy_category(text),
                "text": text,
                "raw_s3_path": f"s3://{bucket}/{key}",
            }

            client.put_object(
                Bucket=bucket,
                Key=processed_key,
                Body=json.dumps(record, indent=2).encode("utf-8"),
                ContentType="application/json",
            )

            written[processed_key] = key

            logger.info("  %s  ->  %s", key, processed_key)

    logger.info("Processed %d files (%d skipped)", len(written), skipped)

    if failures:
        raise ProcessingError(
            f"{len(failures)} file(s) failed ({len(written)} written): "
            + "; ".join(failures)
        )

    return len(written)
