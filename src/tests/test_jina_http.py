"""Unit tests for the shared Jina HTTP session (no network calls)."""

from requests.adapters import HTTPAdapter

import jina_http


def test_session_sends_bearer_token_and_json_content_type() -> None:
    """The session authenticates every request."""
    session = jina_http.build_session("test-key")

    assert session.headers["Authorization"] == "Bearer test-key"
    assert session.headers["Content-Type"] == "application/json"


def test_session_retries_post_on_rate_limits_and_server_errors() -> None:
    """POST is retried on 429/5xx, which urllib3 does not do by default."""
    session = jina_http.build_session("test-key")

    adapter = session.get_adapter("https://api.jina.ai")
    assert isinstance(adapter, HTTPAdapter)
    retry = adapter.max_retries
    assert retry.allowed_methods is not None
    assert "POST" in retry.allowed_methods
    assert retry.status_forcelist is not None
    assert {429, 500, 502, 503, 504} <= set(retry.status_forcelist)
    assert retry.total == 3
    assert retry.raise_on_status is False
