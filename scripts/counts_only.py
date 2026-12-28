"""Crash handling for scripts that read DocILE, whose text must never be printed or logged."""
import traceback
from pathlib import Path


def run_counts_only(main):
    """Run main(); if it fails, print only the error's type and place, and exit with status 1.

    The error's message is left out because it could quote document text.
    """
    try:
        main()
    except Exception as error:
        place = traceback.extract_tb(error.__traceback__)[-1]
        print(f"failed with {type(error).__name__} at {Path(place.filename).name}:{place.lineno}", flush=True)
        raise SystemExit(1) from None
