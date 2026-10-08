"""kloppy adapter: runs only when kloppy and the SkillCorner open data are present."""
import os
from pathlib import Path

import numpy as np
import pytest

kloppy = pytest.importorskip("kloppy")

DATA = Path(os.environ.get("SKILLCORNER_FOOTBALL", Path(__file__).resolve().parents[2] / "opendata-master" / "data"))
MATCH = DATA / "matches" / "1874553"


@pytest.mark.skipif(not (MATCH / "1874553_tracking_extrapolated.jsonl").exists()
                    or (MATCH / "1874553_tracking_extrapolated.jsonl").stat().st_size < 1000,
                    reason="SkillCorner open data not present")
def test_from_kloppy_matches_native_loader():
    from kloppy import skillcorner
    from movesync import SyncConfig
    from movesync.core import pairwise
    from movesync.io.kloppy_adapter import from_kloppy
    from movesync.io.skillcorner_football import load_match

    ds = skillcorner.load(meta_data=str(MATCH / "1874553_match.json"),
                          raw_data=str(MATCH / "1874553_tracking_extrapolated.jsonl"),
                          limit=4000, coordinates="skillcorner", include_empty_frames=False)
    mk = from_kloppy(ds)
    mn = load_match(MATCH, verbose=False)
    sk, sn = mk.segments[1], mn.segments[1]
    assert sk.hz == sn.hz == 10.0
    # same players, same positions on the overlapping grid (kloppy frames are a prefix of period 1)
    common = [pid for pid in sk.ids if pid in set(sn.ids) and pid != -1]
    assert len(common) >= 20
    n = min(sk.n_frames, sn.n_frames)
    for pid in common[:5]:
        a, b = sk.x[sk.row_of(pid), :n], sn.x[sn.row_of(pid), :n]
        ok = np.isfinite(a) & np.isfinite(b)
        assert ok.sum() > 100 and np.nanmax(np.abs(a[ok] - b[ok])) < 0.01
    assert sk.alive[:n].mean() > 0.3
    cfg = SyncConfig(hz=sk.hz, require_detected=False)
    cp = pairwise(sk, cfg)
    assert cp.n_pairs > 100 and cp.sync(cfg.cmin).any()
