"""A `Profile` is a set of ballots: each distinct ballot once, with how many voters cast it.

Ballots come in four types:

| Type | One ballot is | From a field of kind |
|---|---|---|
| `choice` | one option | categorical, ordinal, boolean |
| `ranking` | tiers of options, most preferred first | ranking |
| `approval` | the set of options the voter approves | multi-select |
| `scores` | one number per option | scores |

A ranked ballot is a tuple of tiers. Each tier is a frozenset of options the voter
ranks equal. A ranking field gives one option per tier; a score ballot converted to
a ranking can give several. Options a ranked ballot leaves out count as tied below
every option it ranks.

Counts are floats, so a profile can weight ballots (see `balance` in
`FieldView.ballots`). The raw counts are kept per stratum (one stratum per group when
balancing), so a bootstrap can resample each group on its own.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable, Sequence
from dataclasses import dataclass, field, replace
from enum import Enum
from functools import cached_property
from typing import Any, Literal

import numpy as np

from ..errors import KindError

BallotType = Literal["choice", "ranking", "approval", "scores"]
"""The four ballot types."""

Ranked = tuple[frozenset[Any], ...]
"""A ranked ballot: tiers of options, most preferred first."""


@dataclass(frozen=True, eq=False)
class Profile:
    """Ballots for one election: each distinct ballot with its count.

    Build one with `FieldView.ballots()` or `Profile.from_ballots()`. Pass it to any
    rule in `epluribus.voting`, or call `profile.elect(rule)`.

    Attributes:
        type: The ballot type: `"choice"`, `"ranking"`, `"approval"` or `"scores"`.
        options: The candidates, in declared order.
        ballots: The distinct ballots. A choice ballot is an option; a ranked ballot is
            a tuple of tiers (frozensets); an approval ballot is a frozenset; a score
            ballot is a tuple of numbers, one per option, in `options` order.
        strata: Raw ballot counts, one row per stratum (group), one column per ballot.
        weights: The weight of one ballot in each stratum. All 1 unless balanced.
        scale: For score ballots, the lowest and highest allowed score, if declared.
        abstained: Weighted count of ballots that name no candidate: a choice of an
            option outside `candidates`, an empty ranking, or an approval ballot that
            approves none (including a score ballot with no score at or above the
            approval threshold). They are not counted.
        missing: Records with no ballot: failed calls and `None` answers.
        strata_labels: The group of each stratum, when balanced.
        balanced: True when every group counts equally. The weights are recomputed
            whenever ballots abstain, so each group's counted ballots weigh the same
            in total. `abstained` is weighted as the ballots were before they abstained.
    """

    type: BallotType
    options: tuple[Any, ...]
    ballots: tuple[Any, ...]
    strata: np.ndarray
    weights: np.ndarray
    scale: tuple[float | None, float | None] = (None, None)
    abstained: float = 0.0
    missing: int = 0
    strata_labels: tuple[Any, ...] = field(default=())
    balanced: bool = False

    # --- construction ---------------------------------------------------------------

    @classmethod
    def from_ballots(
        cls,
        type: BallotType,
        options: Sequence[Any],
        ballots: Iterable[Any],
        *,
        groups: Sequence[Hashable] | None = None,
        balance: bool = False,
        scale: tuple[float | None, float | None] = (None, None),
        missing: int = 0,
    ) -> Profile:
        """Build a profile from one ballot per voter.

        Ballots may be given in their plain form: a ranking as a list of options
        (most preferred first), an approval ballot as any collection of options, a
        score ballot as a sequence of numbers in `options` order or a dict
        `{option: score}`.

        Args:
            type: The ballot type.
            options: The candidates, in order.
            ballots: One ballot per voter.
            groups: The group of each ballot. Needed for `balance`.
            balance: Weight ballots so that every group counts equally in total.
                The total weight stays the number of ballots.
            scale: For score ballots, the lowest and highest allowed score.
            missing: Records with no ballot, reported on outcomes.
        """
        options = tuple(options)
        norm = [normalize(type, options, b) for b in ballots]
        _check_ballots(type, options, norm)
        labels: tuple[Any, ...] = ()
        if balance:
            if groups is None:
                raise ValueError("balance needs the group of each ballot")
            labels = tuple(dict.fromkeys(groups))
        if groups is not None and len(groups) != len(norm):
            raise ValueError("groups must have one entry per ballot")
        group_of = [labels.index(g) for g in groups] if balance and groups is not None else None

        index: dict[Any, int] = {}
        distinct: list[Any] = []
        for b in norm:
            if b not in index:
                index[b] = len(distinct)
                distinct.append(b)
        n_strata = len(labels) if balance else 1
        strata = np.zeros((n_strata, len(distinct)))
        for i, b in enumerate(norm):
            strata[group_of[i] if group_of else 0, index[b]] += 1
        weights = _balance(strata) if balance else np.ones(n_strata)
        p = cls(
            type, options, tuple(distinct), strata, weights, scale, 0.0, missing, labels, balance
        )
        return p.restrict(options)

    # --- counts -----------------------------------------------------------------------

    @cached_property
    def counts(self) -> np.ndarray:
        """Weighted count of each distinct ballot."""
        return self.weights @ self.strata if self.strata.size else np.zeros(len(self.ballots))

    @property
    def n(self) -> float:
        """Weighted number of ballots counted."""
        return float(self.counts.sum())

    def items(self) -> list[tuple[Any, float]]:
        """`(ballot, count)` pairs, most common first."""
        pairs = [(b, float(c)) for b, c in zip(self.ballots, self.counts, strict=True) if c > 0]
        return sorted(pairs, key=lambda bc: -bc[1])

    def __len__(self) -> int:
        return len(self.ballots)

    def __repr__(self) -> str:
        return (
            f"<Profile {self.type}: {_num(self.n)} ballots, {len(self.ballots)} distinct, "
            f"options {list(self.options)}>"
        )

    # --- reshaping --------------------------------------------------------------------

    def option(self, name: Any) -> Any:
        """The option `name` refers to: an option itself, or an Enum option's value."""
        if name in self.options:
            return name
        for o in self.options:
            if isinstance(o, Enum) and o.value == name:
                return o
        raise ValueError(f"unknown option {name!r}; options are {list(self.options)}")

    def remap(
        self,
        fn: Callable[[Any], Any],
        *,
        type: BallotType | None = None,
        options: Sequence[Any] | None = None,
    ) -> Profile:
        """Apply `fn` to every ballot and merge equal results. `None` means the ballot abstains."""
        index: dict[Any, int] = {}
        distinct: list[Any] = []
        target: list[int] = []
        for b in self.ballots:
            nb = fn(b)
            if nb is None:
                target.append(-1)
                continue
            if nb not in index:
                index[nb] = len(distinct)
                distinct.append(nb)
            target.append(index[nb])
        strata = np.zeros((self.strata.shape[0], len(distinct)))
        dropped = 0.0
        for j, t in enumerate(target):
            if t >= 0:
                strata[:, t] += self.strata[:, j]
            else:
                dropped += float(self.weights @ self.strata[:, j])
        return replace(
            self,
            type=type or self.type,
            options=tuple(options) if options is not None else self.options,
            ballots=tuple(distinct),
            strata=strata,
            weights=_balance(strata) if self.balanced else self.weights,
            abstained=self.abstained + dropped,
        )

    def restrict(self, candidates: Sequence[Any]) -> Profile:
        """Keep only `candidates`. Ballots left with no candidate abstain.

        An Enum option can be named by its member or its value.
        """
        wanted = {self.option(c) for c in candidates}
        keep = tuple(o for o in self.options if o in wanted)
        if not keep:
            raise ValueError("an election needs at least one candidate")
        keep_set = set(keep)
        if self.type == "choice":
            return self.remap(lambda b: b if b in keep_set else None, options=keep)
        if self.type == "ranking":

            def rank(b: Ranked) -> Ranked | None:
                tiers = tuple(t & keep_set for t in b)
                tiers = tuple(frozenset(t) for t in tiers if t)
                return tiers or None

            return self.remap(rank, options=keep)
        if self.type == "approval":
            return self.remap(lambda b: frozenset(b & keep_set) or None, options=keep)
        cols = [self.options.index(o) for o in keep]
        return self.remap(lambda b: tuple(b[i] for i in cols), options=keep)

    def resample(self, rng: np.random.Generator) -> Profile:
        """A bootstrap copy: each stratum's ballots drawn again with replacement."""
        new = np.zeros_like(self.strata)
        for g, row in enumerate(self.strata):
            size = round(float(row.sum()))
            if size:
                new[g] = rng.multinomial(size, row / row.sum())
        return replace(self, strata=new)

    # --- conversions ------------------------------------------------------------------

    def as_ranking(self) -> Profile:
        """Ranked ballots. Score ballots become rankings, equal scores tied."""
        if self.type == "ranking":
            return self
        if self.type == "scores":
            return self._scores_as_ranking
        raise ballot_error("ranked", self.type)

    @cached_property
    def _scores_as_ranking(self) -> Profile:
        opts = self.options

        def rank(b: tuple[float, ...]) -> Ranked:
            levels = sorted(set(b), reverse=True)
            return tuple(
                frozenset(o for o, s in zip(opts, b, strict=True) if s == v) for v in levels
            )

        return self.remap(rank, type="ranking")

    def as_approval(self, threshold: float | None = None) -> Profile:
        """Approval ballots. A score ballot approves options scored at least `threshold`."""
        if self.type == "approval":
            return self
        if self.type == "scores":
            if threshold is None:
                msg = "approval voting on score ballots needs threshold=: the lowest approved score"
                raise ValueError(msg)
            opts = self.options
            return self.remap(
                lambda b: (
                    frozenset(o for o, s in zip(opts, b, strict=True) if s >= threshold) or None
                ),
                type="approval",
            )
        raise ballot_error("approval", self.type)

    def first_preferences(
        self, among: Iterable[Any] | None = None
    ) -> tuple[dict[Any, float], float]:
        """Votes for each option from each ballot's top choice among `among`.

        A ranked ballot goes to its highest tier that holds a remaining option; a tie
        splits the vote equally. Returns `(tally, exhausted)`, where `exhausted` is
        the weight of ballots that rank none of the remaining options.
        """
        remaining = set(self.options if among is None else among)
        tally = {o: 0.0 for o in self.options if o in remaining}
        exhausted = 0.0
        if self.type == "choice":
            for b, c in zip(self.ballots, self.counts, strict=True):
                if b in remaining:
                    tally[b] += float(c)
                else:
                    exhausted += c
            return tally, exhausted
        ranked = self.as_ranking()
        for b, c in zip(ranked.ballots, ranked.counts, strict=True):
            for tier in b:
                top = tier & remaining
                if top:
                    for o in top:
                        tally[o] += float(c) / len(top)
                    break
            else:
                exhausted += c
        return tally, exhausted

    # --- pairwise ---------------------------------------------------------------------

    @cached_property
    def pairwise_counts(self) -> np.ndarray:
        """`P[i, j]`: weight of ballots that rank option `i` above option `j`."""
        m = len(self.options)
        if self.type == "scores":
            s = np.asarray(self.ballots, dtype=float).reshape(len(self.ballots), m)
            above = s[:, :, None] > s[:, None, :]
        else:
            ranked = self.as_ranking()
            if ranked is not self:
                return ranked.pairwise_counts
            pos = np.full((len(self.ballots), m), float(m))  # unranked: below every tier
            where = {o: i for i, o in enumerate(self.options)}
            for d, b in enumerate(self.ballots):
                for t, tier in enumerate(b):
                    for o in tier:
                        pos[d, where[o]] = t
            above = pos[:, :, None] < pos[:, None, :]
        if not len(self.ballots):
            return np.zeros((m, m))
        return np.tensordot(self.counts, above.astype(float), axes=1)

    def elect(self, rule: str | Callable[..., Any] = "plurality", **options: Any) -> Any:
        """Count these ballots with a rule. See `epluribus.voting.elect`."""
        from .rules import elect  # noqa: PLC0415

        return elect(self, rule, **options)


def normalize(type: BallotType, options: tuple[Any, ...], b: Any) -> Any:  # noqa: PLR0911
    """Bring one ballot into its canonical, hashable form."""
    if type == "choice":
        return b
    if type == "ranking":
        if b and all(isinstance(t, (set, frozenset)) for t in b):
            return tuple(frozenset(t) for t in b if t)
        tiers: list[frozenset[Any]] = []
        seen: set[Any] = set()
        for o in b:
            if o not in seen:  # a repeat adds nothing; keep the first position
                seen.add(o)
                tiers.append(frozenset([o]))
        return tuple(tiers)
    if type == "approval":
        return frozenset(b)
    if isinstance(b, dict):
        return tuple(float(b[o]) for o in options)
    if hasattr(b, "model_dump"):
        d = b.model_dump()
        return tuple(float(d[_name(o)]) for o in options)
    values = tuple(float(x) for x in b)
    if len(values) != len(options):
        raise ValueError(f"a score ballot needs {len(options)} scores, got {len(values)}")
    return values


def _balance(strata: np.ndarray) -> np.ndarray:
    """Weights that give every non-empty stratum the same total; the sum stays the ballot count."""
    sizes = strata.sum(axis=1)
    groups = int((sizes > 0).sum())
    if not groups:
        return np.ones(len(sizes))
    return np.where(sizes > 0, sizes.sum() / (groups * np.maximum(sizes, 1e-12)), 0.0)


def _check_ballots(type: BallotType, options: tuple[Any, ...], ballots: list[Any]) -> None:
    """Reject ballots that name an unknown option, or scores that aren't finite numbers."""
    known = set(options)
    for b in ballots:
        if type == "choice":
            named: set[Any] = {b}
        elif type == "ranking":
            named = set().union(*b) if b else set()
        elif type == "approval":
            named = set(b)
        else:
            if not all(np.isfinite(b)):
                raise ValueError(f"a score ballot has a score that isn't a finite number: {b}")
            continue
        if not named <= known:
            msg = f"a ballot names {sorted(map(repr, named - known))}, which are not options"
            raise ValueError(msg)


def ballot_error(needed: str, have: str) -> KindError:
    """The error for counting ballots of one type with a rule that needs another."""
    hints = {
        "choice": "A single choice doesn't say whom a voter prefers next. Ask for a "
        "ranking: `Annotated[list[Literal[...]], ep.Ranking()]`.",
        "approval": "Approval ballots don't order the approved options.",
        "ranking": "",
        "scores": "",
    }
    msg = f"this rule needs {needed} ballots; these are {have} ballots. {hints[have]}"
    return KindError(msg.strip())


def _name(o: Any) -> Any:
    return o.value if isinstance(o, Enum) else o


def _num(x: float) -> str:
    return str(int(x)) if float(x).is_integer() else f"{x:.2f}"
