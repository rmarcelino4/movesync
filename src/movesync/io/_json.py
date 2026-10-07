"""Fast JSON lines helpers (orjson when available)."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

try:
    import orjson as _oj

    def loads(b):
        return _oj.loads(b)
except ImportError:  # pragma: no cover
    def loads(b):
        return json.loads(b)


def iter_jsonl(path: str | Path):
    """Yield parsed objects from a .jsonl or .jsonl.gz file."""
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rb") as f:
        for line in f:
            line = line.strip()
            if line:
                yield loads(line)


def is_lfs_pointer(path: str | Path) -> bool:
    try:
        with open(path, "rb") as f:
            return f.read(7) == b"version"
    except OSError:
        return False
