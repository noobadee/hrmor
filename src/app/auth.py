"""Access rules for the Streamlit UI: who may use the assistant.

Clerk (Google sign-in) proves identity, and any signed-in user may use the
assistant. Nothing here imports Streamlit, so the rules are easy to test.
"""

from collections.abc import Mapping

PROVIDER = "clerk"
OPEN_MODE_VAR = "ALLOW_OPEN_MODE"


def is_provider_configured(secrets: Mapping[str, object]) -> bool:
    """Report whether the secrets contain an ``[auth.clerk]`` section.

    Args:
        secrets: Streamlit secrets, or any mapping with the same shape.

    Returns:
        True if the Clerk provider section is present and not empty.

    Raises:
        FileNotFoundError: If Streamlit cannot load any secrets file.
    """
    auth = secrets.get("auth")
    return isinstance(auth, Mapping) and bool(auth.get(PROVIDER))


def is_open_mode_allowed(environ: Mapping[str, str]) -> bool:
    """Report whether running without login was explicitly requested.

    Args:
        environ: Environment variables.

    Returns:
        True only if ``ALLOW_OPEN_MODE`` is ``true`` (any letter case).
    """
    return environ.get(OPEN_MODE_VAR, "").strip().lower() == "true"
