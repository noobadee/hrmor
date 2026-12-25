"""Container start: write the Streamlit secrets file, then run the app.

On ECS the file's content arrives in ``STREAMLIT_SECRETS_TOML``. With Docker
Compose the variable is unset and the mounted file is used instead.
"""

import os
from collections.abc import MutableMapping
from pathlib import Path

SECRETS_VAR = "STREAMLIT_SECRETS_TOML"
SECRETS_PATH = Path(".streamlit/secrets.toml")


def write_secrets(environ: MutableMapping[str, str], path: Path) -> bool:
    """Move the secrets from the environment into an owner-only file.

    Args:
        environ: Environment variables. The secrets variable is removed.
        path: Where to write the file.

    Returns:
        True if a file was written.

    Raises:
        OSError: If the file cannot be written.
    """
    content = environ.pop(SECRETS_VAR, "")
    if not content.strip():
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch(mode=0o600)
    path.write_text(content, encoding="utf-8")
    return True


def main() -> None:
    """Prepare the secrets and replace this process with Streamlit."""
    write_secrets(os.environ, SECRETS_PATH)
    os.execvp(
        "streamlit",
        [
            "streamlit",
            "run",
            "src/app/streamlit_app.py",
            f"--server.port={os.environ.get('PORT', '8080')}",
            "--server.address=0.0.0.0",
            "--server.headless=true",
            "--client.showErrorDetails=none",
        ],
    )


if __name__ == "__main__":
    main()
