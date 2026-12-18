"""Unit tests for document_loader (S3 is mocked; no AWS calls)."""

import io
from collections.abc import Iterator
from unittest.mock import MagicMock

import pytest

from parser import document_loader
from app import config

BUCKET = "test-bucket"


def make_client(objects: dict[str, bytes]) -> MagicMock:
    """Build a fake S3 client serving `objects` across multiple pages."""
    client = MagicMock()

    def paginate(Bucket: str, Prefix: str) -> Iterator[dict]:
        keys = [key for key in objects if key.startswith(Prefix)]
        middle = len(keys) // 2
        yield {}  # S3 omits "Contents" entirely on an empty page
        yield {"Contents": [{"Key": key} for key in keys[:middle]]}
        yield {"Contents": [{"Key": key} for key in keys[middle:]]}

    client.get_paginator.return_value.paginate.side_effect = paginate
    client.get_object.side_effect = lambda Bucket, Key: {
        "Body": io.BytesIO(objects[Key])
    }
    return client


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Policy Category: Leave\nbody", "Leave"),
        ("Category: Finance\nbody", "Finance"),
        ("  policy category:  Probation  \nbody", "Probation"),
        ("no header here", "Unknown"),
        ("a\nb\nc\nd\ne\nPolicy Category: Leave", "Unknown"),
    ],
)
def test_extract_policy_category(text: str, expected: str) -> None:
    """The category comes from the first five lines, case-insensitively."""
    assert document_loader.extract_policy_category(text) == expected


def test_load_documents_reads_only_txt_across_pages() -> None:
    """Only .txt files are loaded, and every page of results is consumed."""
    prefix = config.RAW_HR_PREFIX
    client = make_client(
        {
            prefix: b"",
            f"{prefix}a.txt": b"Policy Category: Leave\nA",
            f"{prefix}b.txt": b"Policy Category: Holidays\nB",
            f"{prefix}c.txt": b"Policy Category: Probation\nC",
            f"{prefix}ignore.pdf": b"%PDF",
        }
    )

    documents = document_loader.load_documents_from_s3(BUCKET, prefix, client)

    assert sorted(d.metadata["source"] for d in documents) == [
        "a.txt",
        "b.txt",
        "c.txt",
    ]
    first = next(d for d in documents if d.metadata["source"] == "a.txt")
    assert first.metadata["policy_category"] == "Leave"
    assert first.metadata["s3_path"] == f"s3://{BUCKET}/{prefix}a.txt"


def test_load_documents_rejects_non_utf8() -> None:
    """A non-UTF-8 file raises a ValueError naming the object."""
    prefix = config.RAW_HR_PREFIX
    client = make_client({f"{prefix}bad.txt": b"\xff\xfe\x00bad"})

    with pytest.raises(ValueError, match="bad.txt"):
        document_loader.load_documents_from_s3(BUCKET, prefix, client)


def test_load_processed_documents_reads_both_zones() -> None:
    """JSON records from every prefix become Documents with s3_path metadata."""
    record = (
        b'{"text": "body", "source": "a.txt", "policy_category": "Leave",'
        b' "raw_s3_path": "s3://test-bucket/raw/hr-policies/a.txt"}'
    )
    hr_key = f"{config.PROCESSED_HR_PREFIX}a.json"
    noise_key = f"{config.PROCESSED_NOISE_PREFIX}n.json"
    client = make_client({hr_key: record, noise_key: record})

    documents = document_loader.load_processed_documents_from_s3(
        BUCKET, s3_client=client
    )

    assert len(documents) == 2
    assert documents[0].page_content == "body"
    assert documents[0].metadata["s3_path"] == "s3://test-bucket/raw/hr-policies/a.txt"


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        (b"{not json", "not valid JSON"),
        (b'{"text": "body"}', "required fields"),
        (b'["a", "list"]', "required fields"),
    ],
)
def test_load_processed_documents_malformed_record_names_the_key(
    payload: bytes, message: str
) -> None:
    """A malformed record fails loudly with its S3 location in the message."""
    key = f"{config.PROCESSED_HR_PREFIX}broken.json"
    client = make_client({key: payload})

    with pytest.raises(ValueError, match=message) as excinfo:
        document_loader.load_processed_documents_from_s3(
            BUCKET, (config.PROCESSED_HR_PREFIX,), client
        )

    assert "broken.json" in str(excinfo.value)


def test_missing_bucket_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    """With no argument and no S3_BUCKET_NAME, a clear ValueError is raised."""
    monkeypatch.setattr(config, "S3_BUCKET_NAME", None)

    with pytest.raises(ValueError, match="S3_BUCKET_NAME"):
        document_loader.load_documents_from_s3(s3_client=make_client({}))
