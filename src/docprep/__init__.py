"""docprep: robust preprocessing of camera-captured ID documents for Tesseract OCR."""
from __future__ import annotations

__version__ = "1.0.0"


def main() -> None:
    """Console entry point (`uv run docprep ...`); see docprep.cli."""
    import sys

    from .cli import main as cli_main

    sys.exit(cli_main())
