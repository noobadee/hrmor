"""Unit tests for processor (S3 is mocked; no AWS calls)."""

import io
import json
from collections.abc import Iterator
from unittest.mock import MagicMock

import pytest
from docx import Document as DocxWriter
from pptx import Presentation
from pptx.util import Inches
from pypdf import PdfWriter

from parser import processor
from app import config

BUCKET = "test-bucket"
HR = config.RAW_HR_PREFIX
NOISE = config.RAW_NOISE_PREFIX


def make_client(objects: dict[str, bytes]) -> MagicMock:
    """Build a fake S3 client serving `objects` and recording put_object calls."""
    client = MagicMock()

    def paginate(Bucket: str, Prefix: str) -> Iterator[dict]:
        keys = [key for key in objects if key.startswith(Prefix)]
        yield {}  # S3 omits "Contents" entirely on an empty page
        yield {"Contents": [{"Key": key} for key in keys]}

    client.get_paginator.return_value.paginate.side_effect = paginate
    client.get_object.side_effect = lambda Bucket, Key: {
        "Body": io.BytesIO(objects[Key])
    }
    return client


def written_records(client: MagicMock) -> dict[str, dict]:
    """Return {processed key: decoded JSON record} for every put_object call."""
    return {
        call.kwargs["Key"]: json.loads(call.kwargs["Body"])
        for call in client.put_object.call_args_list
    }


def build_docx() -> bytes:
    """A Word file with a paragraph, a table, then another paragraph."""
    doc = DocxWriter()
    doc.add_paragraph("Policy Category: Leave")
    table = doc.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Type"
    table.cell(0, 1).text = "Days"
    table.cell(1, 0).text = "Annual"
    table.cell(1, 1).text = "24"
    doc.add_paragraph("After the table")
    buffer = io.BytesIO()
    doc.save(buffer)
    return buffer.getvalue()


def build_pptx() -> bytes:
    """A deck with a title, a text box and a table on one slide."""
    prs = Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[5])  # "Title Only"
    slide.shapes.title.text = "Leave Overview"
    box = slide.shapes.add_textbox(Inches(1), Inches(1.5), Inches(4), Inches(1))
    box.text_frame.text = "Body text"
    table = slide.shapes.add_table(
        2, 2, Inches(1), Inches(3), Inches(4), Inches(1)
    ).table
    table.cell(0, 0).text = "Type"
    table.cell(0, 1).text = "Days"
    table.cell(1, 0).text = "Annual"
    table.cell(1, 1).text = "24"
    buffer = io.BytesIO()
    prs.save(buffer)
    return buffer.getvalue()


def build_blank_pdf() -> bytes:
    """A valid PDF whose single page has no text."""
    writer = PdfWriter()
    writer.add_blank_page(width=72, height=72)
    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


def test_parse_docx_keeps_table_text_in_body_order() -> None:
    """Table rows are extracted, between the paragraphs that surround them."""
    text = processor.parse_document("policy.docx", build_docx())

    assert "Type | Days" in text
    assert "Annual | 24" in text
    assert (
        text.index("Policy Category: Leave")
        < text.index("Type | Days")
        < text.index("After the table")
    )


def test_parse_pptx_includes_title_once_and_table_rows() -> None:
    """The title is not duplicated, and body text and tables are included."""
    text = processor.parse_document("deck.pptx", build_pptx())

    assert text.count("Leave Overview") == 1
    assert "Body text" in text
    assert "Annual | 24" in text


def test_parse_txt_decodes_utf8() -> None:
    """Plain text is decoded directly."""
    assert processor.parse_document("a.TXT", "Café".encode()) == "Café"


def test_parse_txt_rejects_non_utf8() -> None:
    """A non-UTF-8 text file raises a ValueError naming the file."""
    with pytest.raises(ValueError, match="a.txt"):
        processor.parse_document("a.txt", b"\xff\xfe\x00bad")


def test_parse_unsupported_extension_raises() -> None:
    """An unregistered extension is an error."""
    with pytest.raises(ValueError, match="No parser registered"):
        processor.parse_document("sheet.xlsx", b"data")


def test_parse_pdf_without_text_raises() -> None:
    """An image-only PDF is reported, not turned into an empty record."""
    with pytest.raises(ValueError, match="no extractable text"):
        processor.parse_document("scan.pdf", build_blank_pdf())


def test_process_writes_records_and_skips_unsupported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Supported files become JSON records; others are skipped, not fatal."""
    monkeypatch.setitem(
        processor._PARSERS, ".pdf", lambda raw: "Policy Category: Holidays\nh"
    )
    client = make_client(
        {
            HR: b"",  # folder placeholder object
            f"{HR}leave.txt": b"Policy Category: Leave\nbody",
            f"{HR}holidays.pdf": b"%PDF",
            f"{HR}notes.md": b"# not supported",
            f"{NOISE}finance.txt": b"Category: Finance\nx",
        }
    )

    count = processor.process_raw_to_json(BUCKET, s3_client=client)

    records = written_records(client)
    assert count == 3
    assert set(records) == {
        f"{config.PROCESSED_HR_PREFIX}leave.json",
        f"{config.PROCESSED_HR_PREFIX}holidays.json",
        f"{config.PROCESSED_NOISE_PREFIX}finance.json",
    }
    leave = records[f"{config.PROCESSED_HR_PREFIX}leave.json"]
    assert leave == {
        "source": "leave.txt",
        "policy_category": "Leave",
        "text": "Policy Category: Leave\nbody",
        "raw_s3_path": f"s3://{BUCKET}/{HR}leave.txt",
    }
    assert client.put_object.call_args_list[0].kwargs["ContentType"] == (
        "application/json"
    )


def test_process_reports_name_collision_but_writes_the_rest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """a.txt and a.pdf would overwrite each other, so the second is a failure."""
    monkeypatch.setitem(processor._PARSERS, ".pdf", lambda raw: "pdf text")
    client = make_client(
        {
            f"{HR}a.txt": b"Policy Category: Leave\nbody",
            f"{HR}a.pdf": b"%PDF",
            f"{HR}b.txt": b"Policy Category: Leave\nbody",
        }
    )

    with pytest.raises(processor.ProcessingError, match="collides"):
        processor.process_raw_to_json(BUCKET, s3_client=client)

    assert set(written_records(client)) == {
        f"{config.PROCESSED_HR_PREFIX}a.json",
        f"{config.PROCESSED_HR_PREFIX}b.json",
    }


def test_process_continues_past_a_bad_file_then_raises() -> None:
    """One corrupt file does not stop the others, and is named in the error."""
    client = make_client(
        {
            f"{HR}bad.pdf": b"this is not a pdf",
            f"{HR}empty.txt": b"   \n",
            f"{HR}good.txt": b"Policy Category: Leave\nbody",
        }
    )

    with pytest.raises(processor.ProcessingError) as excinfo:
        processor.process_raw_to_json(BUCKET, s3_client=client)

    assert "bad.pdf" in str(excinfo.value)
    assert "empty.txt" in str(excinfo.value)
    assert set(written_records(client)) == {f"{config.PROCESSED_HR_PREFIX}good.json"}


def test_process_without_bucket_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    """With no argument and no S3_BUCKET_NAME, a clear ValueError is raised."""
    monkeypatch.setattr(config, "S3_BUCKET_NAME", None)

    with pytest.raises(ValueError, match="S3_BUCKET_NAME"):
        processor.process_raw_to_json(s3_client=make_client({}))
