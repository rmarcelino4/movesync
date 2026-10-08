import numpy as np
import pandas as pd

from movesync.core import run_lengths
from movesync.leadership import consistency, icc21, pagerank_leaders, lead_network


def test_run_lengths():
    m = np.array([[0, 1, 1, 0, 1, 1, 1, 0, 1]], dtype=bool)
    out = run_lengths(m)
    assert out.tolist() == [[0, 2, 2, 0, 3, 3, 3, 0, 1]]


def test_icc_perfect_and_null():
    mat = np.tile(np.arange(10.0)[:, None], (1, 3))
    assert abs(icc21(mat) - 1.0) < 1e-9
    rng = np.random.default_rng(0)
    assert abs(icc21(rng.normal(size=(200, 3)))) < 0.15


def test_pagerank_prefers_the_leader():
    edges = pd.DataFrame([dict(leader=1, follower=2, net=50, total=80, asymmetry=.6, sync=80),
                          dict(leader=1, follower=3, net=40, total=70, asymmetry=.5, sync=70),
                          dict(leader=2, follower=3, net=5, total=60, asymmetry=.1, sync=60)])
    pr = pagerank_leaders(edges)
    assert pr.index[0] == 1


def test_lead_network_orients_edges():
    pairs = pd.DataFrame([dict(match_id=1, context="alive", relation="teammates", team_i=7, team_j=7, id_i=10, id_j=11,
                               lead_i_r0=30, lead_j_r0=10, sync_r0=60)])
    e = lead_network(pairs, 1, 7)
    assert e.iloc[0].leader == 10 and e.iloc[0].follower == 11 and abs(e.iloc[0].asymmetry - 0.5) < 1e-9
