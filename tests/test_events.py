import numpy as np
import pandas as pd

from movesync import SyncConfig
from movesync.core import pairwise
from movesync.events import anchors_from_events, dyad_lead, expand_partners, nearest_opponent, summarise
from movesync.tracking import Match, Segment


def _match(hz=10.0, n=1200, lag=3, seed=0):
    rng = np.random.default_rng(seed)
    ang = np.cumsum(rng.normal(0, 0.15, n)) / np.sqrt(hz)
    x = np.cumsum(3 * np.cos(ang)) / hz; y = np.cumsum(3 * np.sin(ang)) / hz
    X = np.vstack([x, np.roll(x, lag) + 4, np.roll(x, 2 * lag) - 3, -x]).astype(np.float32)   # 10 leads 11 leads 12; 13 opposite
    Y = np.vstack([y, np.roll(y, lag) + 2, np.roll(y, 2 * lag) + 5, -y]).astype(np.float32)
    seg = Segment(period=1, hz=hz, frame0=100, ids=np.array([10, 11, 12, 13]), team=np.array([1, 1, 2, 2]),
                  x=X, y=Y, detected=np.ones_like(X, bool), alive=np.ones(n, bool), possession=np.full(n, 1))
    players = pd.DataFrame(dict(player_id=[10, 11, 12, 13], team_id=[1, 1, 2, 2], name=list("abcd"), role="", jersey=1))
    return Match(sport="football", match_id=7, teams={1: "A", 2: "B"}, players=players, segments={1: seg})


def test_dyad_lead_recovers_direction_and_keeps_columns():
    m = _match(); cfg = SyncConfig(hz=10.0)
    cps = {1: pairwise(m.segments[1], cfg)}
    ev = pd.DataFrame(dict(period=[1, 1], frame_start=[300, 700], frame_end=[500, 900], carrier=[10, 11], other=[11, 10], kind=["x", "y"]))
    anc = anchors_from_events(ev, a="carrier", b="other", keep=["kind"])
    t = dyad_lead(m, cps, anc, cfg)
    assert list(t.kind) == ["x", "y"]
    assert t.loc[0, "lead_share"] > 0.9 and t.loc[1, "lead_share"] < 0.1     # 10 leads 11
    s = summarise(t, by=["kind"])
    assert set(s.kind) == {"x", "y"} and s.n_anchors.sum() == 2


def test_expand_and_nearest():
    m = _match(); cfg = SyncConfig(hz=10.0)
    anc = pd.DataFrame(dict(period=[1], frame_start=[300], frame_end=[600], a=[10], b=[-1]))
    tm = expand_partners(anc, m, "teammates"); op = expand_partners(anc, m, "opponents")
    assert list(tm.b) == [11] and sorted(op.b) == [12, 13]
    near = nearest_opponent(anc, m)
    assert near.loc[0, "b"] in (12, 13)
    t = dyad_lead(m, {1: pairwise(m.segments[1], cfg)}, op, cfg)
    assert t[t.b == 12].lead_share.iloc[0] > 0.9    # 10 leads 12 by 2 lags


def test_cache_roundtrip(tmp_path):
    from movesync.cache import couplings_for
    m = _match(); cfg = SyncConfig(hz=10.0)
    a = couplings_for(m, cfg, tmp_path)
    b = couplings_for(m, cfg, tmp_path)
    live = pairwise(m.segments[1], cfg)
    assert np.array_equal(a[1].sync(cfg.cmin), live.sync(cfg.cmin) )
    assert np.array_equal(b[1].tau, live.tau) and np.array_equal(b[1].together, live.together)
    assert np.allclose(b[1].distance, live.distance, rtol=2e-3, atol=0.05)
