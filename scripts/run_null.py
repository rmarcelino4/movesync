#!/usr/bin/env python3
"""Thin wrapper: `python -m movesync.null` (kept for the diagnostics)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from movesync.null import main

if __name__ == "__main__":
    main()
