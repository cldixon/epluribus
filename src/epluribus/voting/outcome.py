"""Result types for elections: one outcome, several rules side by side, win shares, pairwise."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..display import Row, _TableDict, fmt, html_table, text_table


def num(x: float) -> int | float:
    """A whole number as `int`, anything else as `float`, for display."""
    x = float(x)
    return int(x) if math.isfinite(x) and abs(x - round(x)) < 1e-9 else x


def show(winners: tuple[Any, ...]) -> str:
    """`"a"`, `"tie: a, b"` or `"no winner"`."""
    if not winners:
        return "no winner"
    if len(winners) == 1:
        return fmt(winners[0])
    return "tie: " + ", ".join(fmt(w) for w in winners)


@dataclass(frozen=True)
class Outcome:
    """The result of counting one profile with one rule.

    Attributes:
        rule: The rule's name, for example `"irv"`.
        winners: The winning options. Empty when the rule finds no winner (no
            majority, no Condorcet winner); more than one on a tie. Ties are reported,
            never broken at random.
        tally: The final count for each option. What it counts is `measure`.
        measure: What `tally` counts, for example `"votes"`, `"points"` or `"mean score"`.
        rounds: For rules that count in rounds (IRV, top-two, STAR), the tally of each
            round. Options already eliminated are left out of a round.
        n: Weighted number of ballots counted.
        abstained: Weighted number of ballots that named no candidate.
        missing: Records with no ballot (failed calls and `None` answers).
        notes: How ties and other special cases were handled, in plain words.
    """

    rule: str
    winners: tuple[Any, ...]
    tally: dict[Any, float]
    measure: str
    rounds: tuple[dict[Any, float], ...] = ()
    n: float = 0.0
    abstained: float = 0.0
    missing: int = 0
    notes: tuple[str, ...] = field(default=())

    @property
    def winner(self) -> Any:
        """The single winner, or `None` on a tie or when there is no winner."""
        return self.winners[0] if len(self.winners) == 1 else None

    @property
    def tie(self) -> bool:
        """True when more than one option wins."""
        return len(self.winners) > 1

    def _cell(self) -> str:
        """The short form used in tables of several outcomes."""
        return show(self.winners)

    def title(self) -> str:
        """One line: the rule, the winner and the ballot counts."""
        extra = [f"n={fmt(num(self.n))}"]
        if self.abstained:
            extra.append(f"abstained={fmt(num(self.abstained))}")
        if self.missing:
            extra.append(f"missing={self.missing}")
        return f"{self.rule}: {show(self.winners)} ({', '.join(extra)})"

    def rows(self) -> tuple[list[str], list[Row]]:
        """Headers and rows for the table display."""
        options = list(self.rounds[0]) if self.rounds else list(self.tally)
        if len(self.rounds) > 1:
            headers = ["option"] + [f"round {i + 1}" for i in range(len(self.rounds))]
            rows = [[o] + [_cell(r.get(o)) for r in self.rounds] for o in options]
        else:
            headers = ["option", self.measure]
            rows = [[o, num(self.tally[o])] for o in options]
        return headers, rows

    def __repr__(self) -> str:
        out = text_table(*self.rows(), title=self.title())
        return out + "".join(f"\nnote: {n}" for n in self.notes)

    def _repr_html_(self) -> str:
        notes = "".join(f"<p>note: {n}</p>" for n in self.notes)
        return html_table(*self.rows(), title=self.title()) + notes


def _cell(x: float | None) -> Any:
    return "" if x is None else num(x)


class Election(_TableDict):
    """Several rules counted on the same ballots, as `{rule: Outcome}`.

    Returned by `elect_all()`. `agree` says whether every rule picked the same winners.
    """

    title = None

    @property
    def winners(self) -> dict[str, tuple[Any, ...]]:
        """`{rule: winners}`."""
        return {k: o.winners for k, o in self.items()}

    @property
    def agree(self) -> bool:
        """True when every rule with a winner picked the same winners."""
        found = {o.winners for o in self.values() if o.winners}
        return len(found) <= 1

    def rows(self) -> tuple[list[str], list[Row]]:
        rows: list[Row] = []
        for rule, o in self.items():
            top = sorted(o.tally.items(), key=lambda kv: -kv[1])[:3]
            detail = ", ".join(f"{fmt(k)} {fmt(num(v))}" for k, v in top)
            rows.append([rule, show(o.winners), f"{o.measure}: {detail}"])
        return ["rule", "winner", "top of the count"], rows


class WinShares(_TableDict):
    """How often each option wins under each rule when the ballots are resampled.

    `{rule: {option: share}}`, plus `"(no winner)"` for resamples where the rule found
    none. A tie splits the win equally among the tied options. Returned by
    `win_shares()`.

    A win share measures how stable a result is under sampling noise: the share of
    bootstrap resamples of the same ballots in which the option wins. It is not the
    chance that the option wins a real election.

    Attributes:
        reps: Number of resamples.
    """

    def __init__(self, data: dict[str, dict[Any, float]], reps: int) -> None:
        super().__init__(data)
        self.reps = reps
        self.title = f"win shares over {reps} bootstrap resamples"

    def rows(self) -> tuple[list[str], list[Row]]:
        cols: list[Any] = []
        for d in self.values():
            cols += [c for c in d if c not in cols]
        rows = [[rule, *[d.get(c, 0.0) for c in cols]] for rule, d in self.items()]
        return ["rule", *[fmt(c) for c in cols]], rows


@dataclass(frozen=True, eq=False)
class Pairwise:
    """Head-to-head counts between every pair of options.

    `counts[i, j]` is the weighted number of ballots that rank option `i` above
    option `j`. A ballot that ranks them equal, or leaves both out, counts for neither.

    Attributes:
        options: The options, in order.
        counts: The matrix of head-to-head counts.
        n: Weighted number of ballots counted.
    """

    options: tuple[Any, ...]
    counts: np.ndarray
    n: float

    def __getitem__(self, pair: tuple[Any, Any]) -> float:
        """`pairwise[a, b]`: ballots that rank `a` above `b`."""
        a, b = pair
        return float(self.counts[self.options.index(a), self.options.index(b)])

    @property
    def margins(self) -> np.ndarray:
        """`counts - counts.T`: how far `i` leads `j` head to head."""
        return self.counts - self.counts.T

    def beats(self, a: Any, b: Any) -> bool:
        """True when more ballots rank `a` above `b` than `b` above `a`."""
        return self[a, b] > self[b, a] + _EPS

    def wins(self) -> dict[Any, tuple[int, int, int]]:
        """`{option: (wins, ties, losses)}` over its head-to-head contests."""
        m = self.margins
        out = {}
        for i, o in enumerate(self.options):
            row = np.delete(m[i], i)
            out[o] = (
                int((row > _EPS).sum()),
                int((abs(row) <= _EPS).sum()),
                int((row < -_EPS).sum()),
            )
        return out

    @property
    def condorcet_winner(self) -> Any:
        """The option that beats every other head to head, or `None`."""
        k = len(self.options)
        return next((o for o, (w, _, _) in self.wins().items() if w == k - 1), None)

    @property
    def condorcet_loser(self) -> Any:
        """The option that loses to every other head to head, or `None`."""
        k = len(self.options)
        if k < 2:
            return None
        return next((o for o, (_, _, lost) in self.wins().items() if lost == k - 1), None)

    @property
    def smith_set(self) -> tuple[Any, ...]:
        """The smallest set of options that each beat every option outside the set.

        It is the Condorcet winner alone when there is one. More than one option
        means a majority cycle or a tie at the top.
        """
        m = self.margins
        k = len(self.options)
        reach = (m >= -_EPS) | np.eye(k, dtype=bool)  # i beats or ties j
        for via in range(k):
            reach = reach | (reach[:, [via]] & reach[[via], :])
        return tuple(o for i, o in enumerate(self.options) if reach[i].all())

    def cycles(self) -> list[tuple[Any, ...]]:
        """Groups of options caught in a majority cycle, such as a beats b, b beats c, c beats a.

        Each group is a strongly connected set of the "beats" relation with more than
        one option. Ties don't make cycles.
        """
        m = self.margins
        k = len(self.options)
        reach = (m > _EPS) | np.eye(k, dtype=bool)
        for via in range(k):
            reach = reach | (reach[:, [via]] & reach[[via], :])
        groups: list[tuple[Any, ...]] = []
        seen: set[int] = set()
        for i in range(k):
            if i in seen:
                continue
            comp = [j for j in range(k) if reach[i, j] and reach[j, i]]
            seen.update(comp)
            if len(comp) > 1:
                groups.append(tuple(self.options[j] for j in comp))
        return groups

    def top_cycles(self) -> list[tuple[Any, ...]]:
        """The cycles inside the Smith set: the ones that stop a Condorcet winner.

        A cycle among options that lose to the Smith set doesn't affect the winner.
        """
        top = set(self.smith_set)
        return [c for c in self.cycles() if set(c) <= top]

    @property
    def has_cycle(self) -> bool:
        """True when the majority relation has a cycle (it is not transitive)."""
        return bool(self.cycles())

    def rows(self) -> tuple[list[str], list[Row]]:
        """Headers and rows for the table display: row option above column option."""
        headers = ["over →", *[fmt(o) for o in self.options]]
        rows = [
            [o, *["—" if i == j else num(self.counts[i, j]) for j in range(len(self.options))]]
            for i, o in enumerate(self.options)
        ]
        return headers, rows

    def _title(self) -> str:
        cw = self.condorcet_winner
        if cw is not None:
            top = f"Condorcet winner: {fmt(cw)}"
        elif self.top_cycles():
            top = (
                "no Condorcet winner (cycle: "
                + "; ".join(" ".join(fmt(o) for o in c) for c in self.top_cycles())
                + ")"
            )
        else:
            top = (
                "no Condorcet winner (tie at the top: "
                + ", ".join(fmt(o) for o in self.smith_set)
                + ")"
            )
        return f"ballots ranking row over column (n={fmt(num(self.n))}); {top}"

    def __repr__(self) -> str:
        return text_table(*self.rows(), title=self._title())

    def _repr_html_(self) -> str:
        return html_table(*self.rows(), title=self._title())

    def to_pandas(self) -> Any:
        """The matrix as a DataFrame, rows over columns."""
        import pandas as pd  # noqa: PLC0415

        return pd.DataFrame(self.counts, index=list(self.options), columns=list(self.options))


_EPS = 1e-9
