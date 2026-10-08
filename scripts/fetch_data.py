#!/usr/bin/env python3
"""Thin wrapper: `python -m movesync.fetch_data` (see the module for details)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from movesync.fetch_data import main

if __name__ == "__main__":
    main()
