"""Unit tests for the ingest.py command line (the pipeline itself is mocked)."""

import logging
from unittest.mock import MagicMock

import pytest

import ingest


@pytest.fixture
def run_ingestion(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """Replace logging setup and the pipeline; return the pipeline mock."""
    monkeypatch.setattr(ingest, "configure_logging", lambda: None)
    mock = MagicMock()
    monkeypatch.setattr(ingest, "run_ingestion", mock)
    return mock


def test_defaults_run_everything_and_report_success(
    run_ingestion: MagicMock, capsys: pytest.CaptureFixture[str]
) -> None:
    """With no flags both collections are built, uploading first."""
    exit_code = ingest.main([])

    assert exit_code == 0
    run_ingestion.assert_called_once_with(force=False, hr=True, noisy=True, upload=True)
    assert "Ingestion complete." in capsys.readouterr().out


def test_force_and_no_upload_are_passed_through(run_ingestion: MagicMock) -> None:
    """--force and --no-upload map onto run_ingestion's arguments."""
    ingest.main(["--force", "--no-upload"])

    run_ingestion.assert_called_once_with(force=True, hr=True, noisy=True, upload=False)


def test_hr_only_skips_the_noisy_collection(run_ingestion: MagicMock) -> None:
    """--hr-only builds only the clean collection."""
    ingest.main(["--hr-only"])

    run_ingestion.assert_called_once_with(
        force=False, hr=True, noisy=False, upload=True
    )


def test_noisy_only_skips_the_hr_collection(run_ingestion: MagicMock) -> None:
    """--noisy-only builds only the mixed collection."""
    ingest.main(["--noisy-only"])

    run_ingestion.assert_called_once_with(
        force=False, hr=False, noisy=True, upload=True
    )


def test_conflicting_scope_flags_are_rejected(
    run_ingestion: MagicMock, capsys: pytest.CaptureFixture[str]
) -> None:
    """--hr-only with --noisy-only is a usage error, not a silent no-op."""
    with pytest.raises(SystemExit) as excinfo:
        ingest.main(["--hr-only", "--noisy-only"])

    assert excinfo.value.code == 2
    assert "not allowed with" in capsys.readouterr().err
    run_ingestion.assert_not_called()


@pytest.mark.parametrize(
    "error", [ValueError("bad config"), RuntimeError("empty zone")]
)
def test_expected_failures_return_exit_code_one(
    run_ingestion: MagicMock,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
    error: Exception,
) -> None:
    """Config and data problems are logged, exit 1, and never say 'complete'."""
    run_ingestion.side_effect = error

    with caplog.at_level(logging.ERROR):
        exit_code = ingest.main([])

    assert exit_code == 1
    assert str(error) in caplog.text
    assert "Ingestion complete." not in capsys.readouterr().out


def test_unexpected_errors_propagate(run_ingestion: MagicMock) -> None:
    """Network or AWS failures keep their traceback instead of being hidden."""
    run_ingestion.side_effect = ConnectionError("network down")

    with pytest.raises(ConnectionError):
        ingest.main([])
