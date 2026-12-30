#!/usr/bin/env python3
"""Convenience script to run the restoration & upscaling pipeline."""

from __future__ import annotations

import sys
from pathlib import Path

# Allow running directly without editable pip install
SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from media_restorer.cli import main

if __name__ == "__main__":
    main()
