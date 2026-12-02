"""Voting: turn many ballots into one collective outcome.

Each rule is a small, pure function from a `Profile` (the ballots) to an `Outcome`.
Most users reach them through a field: `rs["ranking"].elect("irv")`,
`rs["ranking"].elect_all()` or `rs["ranking"].win_shares()`. Call the functions here
directly to count ballots you built yourself with `Profile.from_ballots`.
"""

from .outcome import Election, Outcome, Pairwise, WinShares
from .profile import BallotType, Profile
from .rules import (
    ALIASES,
    RULES,
    Rule,
    approval,
    borda,
    condorcet,
    copeland,
    elect,
    elect_all,
    irv,
    majority,
    pairwise,
    plurality,
    rules_for,
    schulze,
    score,
    star,
    top_two,
    win_shares,
)

__all__ = [
    "ALIASES",
    "RULES",
    "BallotType",
    "Election",
    "Outcome",
    "Pairwise",
    "Profile",
    "Rule",
    "WinShares",
    "approval",
    "borda",
    "condorcet",
    "copeland",
    "elect",
    "elect_all",
    "irv",
    "majority",
    "pairwise",
    "plurality",
    "rules_for",
    "schulze",
    "score",
    "star",
    "top_two",
    "win_shares",
]
