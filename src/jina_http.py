"""Shared HTTP plumbing for Jina's REST APIs (embeddings 07, reranker 10).

One place for the auth header and the retry policy, so both clients behave
the same when Jina rate-limits or has a transient failure.
"""

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

REQUEST_TIMEOUT = (10.0, 60.0)  # (connect, read) seconds
_RETRY_TOTAL = 3
_RETRY_STATUSES = (429, 500, 502, 503, 504)


def build_session(api_key: str) -> requests.Session:
    """Create a session with the auth header and retry on transient errors.

    POST is not retried by default, so it is allowed explicitly. Retries
    honour the Retry-After header and use exponential backoff.

    Args:
        api_key: The Jina API key, sent as a bearer token.

    Returns:
        A configured requests session.
    """
    retry = Retry(
        total=_RETRY_TOTAL,
        backoff_factor=1.0,
        status_forcelist=_RETRY_STATUSES,
        allowed_methods=frozenset({"POST"}),
        respect_retry_after_header=True,
        raise_on_status=False,  # return the last response so we report its status
    )
    session = requests.Session()
    session.headers.update(
        {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
    )
    session.mount("https://", HTTPAdapter(max_retries=retry))
    return session
