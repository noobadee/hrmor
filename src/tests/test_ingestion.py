"""Unit tests for ingestion (S3, parsing, embedding and Qdrant are all mocked)."""

import logging
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from langchain_core.documents import Document

import ingestion
from app import config


@dataclass
class Mocks:
    """Handles to every collaborator ingestion calls."""

    collection_exists: MagicMock
    load_raw: MagicMock
    load_processed: MagicMock
    process: MagicMock
    split: MagicMock
    build: MagicMock


DOC = Document(page_content="policy text", metadata={"source": "leave.txt"})
CHUNKS = [Document(page_content="chunk-1"), Document(page_content="chunk-2")]


@pytest.fixture
def mocks(monkeypatch: pytest.MonkeyPatch) -> Mocks:
    """Patch ingestion's collaborators; by default nothing is populated."""
    handles = Mocks(
        collection_exists=MagicMock(return_value=False),
        load_raw=MagicMock(return_value=[DOC]),
        load_processed=MagicMock(return_value=[DOC]),
        process=MagicMock(return_value=1),
        split=MagicMock(return_value=CHUNKS),
        build=MagicMock(),
    )
    monkeypatch.setattr(ingestion, "collection_exists", handles.collection_exists)
    monkeypatch.setattr(ingestion, "load_documents_from_s3", handles.load_raw)
    monkeypatch.setattr(
        ingestion, "load_processed_documents_from_s3", handles.load_processed
    )
    monkeypatch.setattr(ingestion, "process_raw_to_json", handles.process)
    monkeypatch.setattr(ingestion, "split_into_chunks", handles.split)
    monkeypatch.setattr(ingestion, "build_vector_store", handles.build)
    return handles


# --- upload ---------------------------------------------------------------


def make_local_corpus(root: Path) -> None:
    """Create two HR .txt files, a stray HR pdf, a noise pdf and a noise subdir."""
    (root / "data" / "noise" / "subdir").mkdir(parents=True)
    (root / "data" / "a.txt").write_text("a")
    (root / "data" / "b.txt").write_text("b")
    (root / "data" / "ignored.pdf").write_bytes(b"%PDF")
    (root / "data" / "noise" / "n.pdf").write_bytes(b"%PDF")


def test_upload_sends_hr_and_noise_files_to_their_prefixes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """HR .txt files and noise files land under their raw prefixes."""
    make_local_corpus(tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(config, "S3_BUCKET_NAME", "test-bucket")
    client = MagicMock()

    ingestion.upload_corpus_to_s3(client)

    uploads = {
        (call.kwargs["Bucket"], call.kwargs["Key"], Path(call.kwargs["Filename"]).name)
        for call in client.upload_file.call_args_list
    }
    assert uploads == {
        ("test-bucket", f"{config.RAW_HR_PREFIX}a.txt", "a.txt"),
        ("test-bucket", f"{config.RAW_HR_PREFIX}b.txt", "b.txt"),
        ("test-bucket", f"{config.RAW_NOISE_PREFIX}n.pdf", "n.pdf"),
    }


def test_upload_warns_when_no_local_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Running from the wrong directory is surfaced, not silent."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(config, "S3_BUCKET_NAME", "test-bucket")
    client = MagicMock()

    with caplog.at_level(logging.WARNING):
        ingestion.upload_corpus_to_s3(client)

    client.upload_file.assert_not_called()
    assert "repo root" in caplog.text


def test_upload_requires_a_bucket(monkeypatch: pytest.MonkeyPatch) -> None:
    """With no S3_BUCKET_NAME the upload fails with a clear message."""
    monkeypatch.setattr(config, "S3_BUCKET_NAME", None)

    with pytest.raises(ValueError, match="S3_BUCKET_NAME"):
        ingestion.upload_corpus_to_s3(MagicMock())


# --- HR collection --------------------------------------------------------


def test_hr_ingestion_builds_the_collection(mocks: Mocks) -> None:
    """Raw .txt documents are chunked and built without recreating."""
    ingestion.ingest_hr_policies()

    mocks.split.assert_called_once_with([DOC])
    mocks.build.assert_called_once_with(
        CHUNKS,
        hybrid=True,
        collection_name=config.QDRANT_COLLECTION_NAME,
        force_recreate=False,
    )


def test_hr_ingestion_skips_a_populated_collection(mocks: Mocks) -> None:
    """Without force, a populated collection is left alone."""
    mocks.collection_exists.return_value = True

    ingestion.ingest_hr_policies()

    mocks.load_raw.assert_not_called()
    mocks.build.assert_not_called()


def test_hr_ingestion_force_recreates_even_if_populated(mocks: Mocks) -> None:
    """force=True rebuilds a populated collection from scratch."""
    mocks.collection_exists.return_value = True

    ingestion.ingest_hr_policies(force=True)

    assert mocks.build.call_args.kwargs["force_recreate"] is True


def test_hr_ingestion_with_no_documents_raises(mocks: Mocks) -> None:
    """An empty raw zone is an error, never an empty collection."""
    mocks.load_raw.return_value = []

    with pytest.raises(RuntimeError, match="No .txt documents"):
        ingestion.ingest_hr_policies()

    mocks.build.assert_not_called()


# --- noisy collection -----------------------------------------------------


def test_noisy_ingestion_uses_existing_processed_zone(mocks: Mocks) -> None:
    """A populated processed zone is used as is, with no re-parsing."""
    ingestion.ingest_noisy_corpus()

    mocks.process.assert_not_called()
    mocks.build.assert_called_once_with(
        CHUNKS,
        hybrid=True,
        collection_name=config.QDRANT_NOISY_COLLECTION_NAME,
        force_recreate=False,
    )


def test_noisy_ingestion_parses_on_demand_when_zone_is_empty(mocks: Mocks) -> None:
    """An empty processed zone triggers one parse, then a reload."""
    mocks.load_processed.side_effect = [[], [DOC]]

    ingestion.ingest_noisy_corpus()

    mocks.process.assert_called_once_with()
    assert mocks.load_processed.call_count == 2
    mocks.build.assert_called_once()


def test_noisy_ingestion_force_reparses_and_recreates(mocks: Mocks) -> None:
    """force=True re-parses the raw zone first, then rebuilds the collection."""
    mocks.collection_exists.return_value = True

    ingestion.ingest_noisy_corpus(force=True)

    mocks.process.assert_called_once_with()
    mocks.load_processed.assert_called_once()
    assert mocks.build.call_args.kwargs["force_recreate"] is True


def test_noisy_ingestion_skips_a_populated_collection(mocks: Mocks) -> None:
    """Without force, a populated collection is left alone."""
    mocks.collection_exists.return_value = True

    ingestion.ingest_noisy_corpus()

    mocks.process.assert_not_called()
    mocks.build.assert_not_called()


def test_noisy_ingestion_still_empty_after_parsing_raises(mocks: Mocks) -> None:
    """If parsing produces nothing, fail instead of building an empty collection."""
    mocks.load_processed.side_effect = [[], []]

    with pytest.raises(RuntimeError, match="Still no processed documents"):
        ingestion.ingest_noisy_corpus()

    mocks.build.assert_not_called()


def test_noisy_ingestion_stops_when_parsing_fails(mocks: Mocks) -> None:
    """A processing failure aborts before the collection is touched."""
    mocks.process.side_effect = RuntimeError("1 file(s) failed")

    with pytest.raises(RuntimeError, match="failed"):
        ingestion.ingest_noisy_corpus(force=True)

    mocks.build.assert_not_called()


# --- run_ingestion --------------------------------------------------------


@pytest.fixture
def steps(monkeypatch: pytest.MonkeyPatch) -> dict[str, MagicMock]:
    """Patch the config check and the three steps run_ingestion calls."""
    handles = {
        "check": MagicMock(),
        "upload": MagicMock(),
        "hr": MagicMock(),
        "noisy": MagicMock(),
    }
    monkeypatch.setattr(config, "check_api_keys", handles["check"])
    monkeypatch.setattr(ingestion, "upload_corpus_to_s3", handles["upload"])
    monkeypatch.setattr(ingestion, "ingest_hr_policies", handles["hr"])
    monkeypatch.setattr(ingestion, "ingest_noisy_corpus", handles["noisy"])
    return handles


def test_run_ingestion_runs_everything_by_default(steps: dict[str, MagicMock]) -> None:
    """All three steps run, after the config check."""
    ingestion.run_ingestion()

    steps["check"].assert_called_once_with()
    steps["upload"].assert_called_once_with()
    steps["hr"].assert_called_once_with(force=False)
    steps["noisy"].assert_called_once_with(force=False)


def test_run_ingestion_respects_flags_and_passes_force(
    steps: dict[str, MagicMock],
) -> None:
    """Disabled steps are skipped and force reaches the enabled ones."""
    ingestion.run_ingestion(force=True, hr=False, upload=False)

    steps["upload"].assert_not_called()
    steps["hr"].assert_not_called()
    steps["noisy"].assert_called_once_with(force=True)


def test_run_ingestion_stops_on_bad_config(steps: dict[str, MagicMock]) -> None:
    """A failed config check prevents any work."""
    steps["check"].side_effect = ValueError("Missing required .env values: X")

    with pytest.raises(ValueError, match="Missing required"):
        ingestion.run_ingestion()

    steps["upload"].assert_not_called()
    steps["hr"].assert_not_called()
    steps["noisy"].assert_not_called()
