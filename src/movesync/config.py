"""Parameters of the synchrony detector.

Definition (Marcelino et al., 2020). For agents i and j with unit velocity
vectors u_i(t), u_j(t):

    C_ij(t) = max over tau in [-tau_max, +tau_max] of
              < u_i(t') . u_j(t' + tau) >  averaged over t' in a window of
              length `window_s` centred on t.

A frame t belongs to a highly correlated segment when C_ij(t) >= cmin.
tau* > 0 means i moves first and j repeats the motion tau* later (i leads).

Defaults are deliberately NOT tuned: window, threshold, smoothing and the
minimum speed are chosen per sport with the surrogate tools in
`movesync.surrogate` and recorded in the analysis outputs.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict

#: trajectory id and team id reserved for the ball
BALL_ID = -1
BALL_TEAM = -1


@dataclass(frozen=True)
class SyncConfig:
    hz: float = 10.0               # working frame rate of the tracking (Hz)
    window_s: float = 2.0          # averaging window T (s), centred
    tau_max_s: float = 4.0         # largest |delay| searched (s)
    tau_step_s: float = 0.2        # delay grid step (s)
    cmin: float = 0.99             # synchrony threshold on C_ij(t)
    smooth_s: float = 0.0          # moving-average smoothing of x, y before differentiating (s); 0 = none
    min_speed: float = 0.0         # m/s below which the heading is undefined
    min_valid_fraction: float = 0.5  # min fraction of valid samples inside the window
    require_detected: bool = True  # both agents must be detected (not extrapolated) for a frame to count
    include_ball: bool = False
    min_pair_seconds: float = 60.0 # report pairs with at least this much time together

    @property
    def window_frames(self) -> int:
        w = max(1, int(round(self.window_s * self.hz)))
        return w if w % 2 == 1 else w + 1

    @property
    def tau_max_frames(self) -> int:
        return int(round(self.tau_max_s * self.hz))

    @property
    def tau_step_frames(self) -> int:
        return max(1, int(round(self.tau_step_s * self.hz)))

    @property
    def smooth_frames(self) -> int:
        return int(round(self.smooth_s * self.hz))

    @property
    def min_pair_frames(self) -> int:
        return int(round(self.min_pair_seconds * self.hz))

    def lags(self) -> range:
        return range(-self.tau_max_frames, self.tau_max_frames + 1, self.tau_step_frames)

    def replace(self, **kw) -> "SyncConfig":
        d = asdict(self)
        d.update(kw)
        return SyncConfig(**d)

    def to_dict(self) -> dict:
        d = asdict(self)
        d.update(window_frames=self.window_frames, tau_max_frames=self.tau_max_frames,
                 tau_step_frames=self.tau_step_frames, smooth_frames=self.smooth_frames)
        return d
