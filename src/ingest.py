"""21 · ingest.py — entry point: run the data ingestion pipeline (09).

    local data/ files  ->  S3 raw/  ->  S3 processed/  ->  Qdrant

Idempotent: a Qdrant collection that already has data is left alone.

  python ingest.py                 # ingest whatever is missing
  python ingest.py --force         # drop and rebuild the selected collections
  python ingest.py --hr-only       # only the clean HR collection
  python ingest.py --noisy-only    # only the mixed HR + noise collection
  python ingest.py --no-upload     # skip pushing local data/ to S3

Run this once after filling in .env. main.py / streamlit_app.py / evaluate.py assume
it has already been run. Run it from the repo root: data/ is resolved
relative to the current directory.
"""

import argparse
import logging

from ingestion import run_ingestion
from logging_config import configure_logging

logger = logging.getLogger(__name__)


def _build_arg_parser() -> argparse.ArgumentParser:
    """Build the command-line parser.

    Returns:
        The configured argument parser.
    """

    arg_parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )

    arg_parser.add_argument(
        "--force",
        action="store_true",
        help="drop and rebuild the selected collections even if they already exist",
    )

    scope = arg_parser.add_mutually_exclusive_group()
    scope.add_argument(
        "--hr-only", action="store_true", help="only ingest the clean HR collection"
    )
    scope.add_argument(
        "--noisy-only",
        action="store_true",
        help="only ingest the mixed HR + noise collection",
    )

    arg_parser.add_argument(
        "--no-upload", action="store_true", help="skip uploading local data/ to S3"
    )

    return arg_parser


def main(argv: list[str] | None = None) -> int:
    """Run the ingestion pipeline from the command line.

    Args:
        argv: Argument list; defaults to sys.argv[1:].

    Returns:
        The process exit code: 0 on success, 1 if ingestion failed for an
        expected reason (missing configuration, an empty or unparseable
        data zone). Unexpected errors, such as network or AWS failures,
        propagate with their traceback.
    """

    configure_logging()

    args = _build_arg_parser().parse_args(argv)

    hr = not args.noisy_only
    noisy = not args.hr_only

    try:
        run_ingestion(force=args.force, hr=hr, noisy=noisy, upload=not args.no_upload)
    except (ValueError, RuntimeError) as exc:
        logger.error("Ingestion failed: %s", exc)
        return 1

    print("\nIngestion complete.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
