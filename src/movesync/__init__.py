"""movesync: pairwise movement synchrony from tracking data.

Highly correlated segments (Marcelino et al., 2020): windows in which two
agents' directions of motion are almost perfectly aligned after allowing a
short time delay. Sport-agnostic kernel + SkillCorner football/basketball
readers.
"""

from .config import SyncConfig, BALL_ID, BALL_TEAM
from .tracking import Segment, Match
from .core import headings, pairwise, Coupling

__all__ = [
    "SyncConfig", "BALL_ID", "BALL_TEAM", "Segment", "Match",
    "headings", "pairwise", "Coupling",
]
__version__ = "0.1.0"
