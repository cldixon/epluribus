"""Voting rules. Each rule is a small, pure function: `rule(profile, ...) -> Outcome`.

Rules never pick a winner at random. A tie is reported as several winners. The one
place a rule must choose is IRV's elimination step; its `ties` argument says how,
and the outcome's `notes` record every choice made.

| Rule | Ballots | Winner |
|---|---|---|
| `plurality` | choice, ranking, scores | most first preferences |
| `majority` | choice, ranking, scores | more than half the first preferences, if one has it |
| `top_two` | ranking, scores | majority in round 1, else a runoff between the top two |
| `irv` | ranking, scores | instant runoff (ranked choice): drop the last until one has a majority |
| `borda` | ranking, scores | most points: one per option ranked below, a half per option tied |
| `condorcet` | ranking, scores | the option that beats every other head to head, if any |
| `copeland` | ranking, scores | most head-to-head wins (a tie counts a half) |
| `schulze` | ranking, scores | strongest beatpath (Schulze method) |
| `approval` | approval, scores (`threshold`) | most approvals |
| `score` | scores | highest mean score |
| `star` | scores | STAR: the two highest mean scores go to a head-to-head runoff |

Score ballots count as rankings for the ranked rules: higher score, higher rank,
equal scores tied.
"""

from __future__ import annotations

import functools
import inspect
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Concatenate, Literal, ParamSpec

import numpy as np

from ..display import fmt
from .outcome import Election, Outcome, Pairwise, WinShares, show
from .profile import BallotType, Profile, ballot_error

EPS = 1e-9

TieBreak = Literal["previous", "all", "random"]
P = ParamSpec("P")


def _best(tally: dict[Any, float]) -> tuple[Any, ...]:
    """Options with the highest count, in option order."""
    if not tally:
        return ()
    top = max(tally.values())
    return tuple(o for o, v in tally.items() if v >= top - EPS)


def _base(p: Profile) -> dict[str, Any]:
    return {"n": p.n, "abstained": p.abstained, "missing": p.missing}


def _need(p: Profile, *types: BallotType) -> None:
    if p.type not in types:
        raise ballot_error(" or ".join(types), p.type)


def _rule(
    measure: str, *types: BallotType
) -> Callable[
    [Callable[Concatenate[Profile, P], Outcome]], Callable[Concatenate[Profile, P], Outcome]
]:
    """Check the ballot type, and give no winner when there are no ballots to count."""

    def wrap(
        fn: Callable[Concatenate[Profile, P], Outcome],
    ) -> Callable[Concatenate[Profile, P], Outcome]:
        name = getattr(fn, "__name__", "rule")

        @functools.wraps(fn)
        def rule(p: Profile, /, *args: P.args, **kw: P.kwargs) -> Outcome:
            if p.type not in types:
                raise ballot_error(" or ".join(types), p.type)
            if p.n <= EPS:
                tally = dict.fromkeys(p.options, 0.0)
                notes = ("no ballots to count",)
                return Outcome(name, (), tally, measure, notes=notes, **_base(p))
            return fn(p, *args, **kw)

        return rule

    return wrap


def _first_prefs(p: Profile) -> dict[Any, float]:
    tally, _ = p.first_preferences()
    return tally


# --- single choice ---------------------------------------------------------------------


@_rule("votes", "choice", "ranking", "scores")
def plurality(p: Profile) -> Outcome:
    """The option with the most first preferences wins.

    Works on choice ballots, and on ranked and score ballots through their first
    preferences. A tie for first place in a ballot splits its vote.
    """
    tally = _first_prefs(p)
    return Outcome("plurality", _best(tally), tally, "votes", **_base(p))


@_rule("votes", "choice", "ranking", "scores")
def majority(p: Profile) -> Outcome:
    """The option with more than half the first preferences wins. Otherwise no winner.

    This is the majority check: it tells you whether one option has an outright majority.
    """
    tally = _first_prefs(p)
    total = sum(tally.values())
    winners = tuple(o for o, v in tally.items() if total and v > total / 2 + EPS)
    notes = () if winners or not total else ("no option has more than half the votes",)
    return Outcome("majority", winners, tally, "votes", notes=notes, **_base(p))


# --- ranked ------------------------------------------------------------------------------


@_rule("votes", "ranking", "scores")
def top_two(p: Profile) -> Outcome:
    """Two-round system with ranked ballots (the contingent vote).

    Round 1 counts first preferences. An option with more than half wins outright.
    Otherwise the top two go to a runoff, where each ballot counts for the finalist it
    ranks higher; ballots that rank neither finalist are left out. If options tie for
    a place in the runoff, all of them go through, and the runoff is a plurality count.
    """
    r1, _ = p.first_preferences()
    total = sum(r1.values())
    base = _base(p)
    leader = _best(r1)
    if total and len(leader) == 1 and r1[leader[0]] > total / 2 + EPS:
        return Outcome("top_two", leader, r1, "votes", rounds=(r1,), **base)
    ordered = sorted(r1.values(), reverse=True)
    cut = ordered[1] if len(ordered) > 1 else ordered[0]
    finalists = [o for o, v in r1.items() if v >= cut - EPS]
    notes: tuple[str, ...] = ()
    if len(finalists) > 2:
        notes = (f"tie for a runoff place; {len(finalists)} options go through",)
    r2, _ = p.first_preferences(finalists)
    return Outcome("top_two", _best(r2), r2, "votes", rounds=(r1, r2), notes=notes, **base)


@_rule("votes", "ranking", "scores")
def irv(p: Profile, ties: TieBreak = "previous", seed: int = 0) -> Outcome:
    """Instant-runoff voting, also called ranked choice or the alternative vote.

    Each round, every ballot counts for its highest-ranked remaining option. An
    option with more than half of those votes wins. Otherwise the option with the
    fewest votes is eliminated, and its ballots move to their next choice. A ballot
    with no remaining option is exhausted.

    Args:
        p: Ranked or score ballots.
        ties: How to choose when several options tie for fewest votes:
            `"previous"` (default) eliminates the one with fewer votes in the latest
            earlier round where they differ, and eliminates all that still tie if
            they never differ; `"all"` eliminates all of them at once; `"random"`
            eliminates one by a draw seeded with `seed`. The outcome's `notes` record
            each tie-break. If every remaining option ties, they all win.
        seed: Seed for `ties="random"`.
    """
    if ties not in ("previous", "all", "random"):
        raise ValueError(f"ties must be 'previous', 'all' or 'random', not {ties!r}")
    rng = random.Random(seed)
    remaining = list(p.options)
    rounds: list[dict[Any, float]] = []
    notes: list[str] = []
    while True:
        tally, _ = p.first_preferences(remaining)
        rounds.append(tally)
        active = sum(tally.values())
        top = _best(tally)
        if active <= EPS:
            winners = tuple(remaining)
            notes.append("every ballot is exhausted; the remaining options tie")
            break
        if len(top) == 1 and tally[top[0]] > active / 2 + EPS:
            winners = top
            break
        low = min(tally.values())
        losers = [o for o in remaining if tally[o] <= low + EPS]
        if len(losers) == len(remaining):
            winners = tuple(remaining)
            break
        if len(losers) > 1:
            losers = _break_tie(losers, rounds, ties, rng, notes)
        remaining = [o for o in remaining if o not in losers]
    return Outcome(
        "irv", winners, rounds[-1], "votes", rounds=tuple(rounds), notes=tuple(notes), **_base(p)
    )


def _break_tie(
    losers: list[Any],
    rounds: list[dict[Any, float]],
    ties: TieBreak,
    rng: random.Random,
    notes: list[str],
) -> list[Any]:
    names = ", ".join(map(fmt, losers))
    if ties == "random":
        pick = rng.choice(losers)
        notes.append(
            f"round {len(rounds)}: {names} tie for fewest votes; a seeded draw drops {fmt(pick)}"
        )
        return [pick]
    if ties == "previous":
        left = list(losers)
        for earlier in reversed(rounds[:-1]):
            low = min(earlier[o] for o in left)
            left = [o for o in left if earlier[o] <= low + EPS]
            if len(left) == 1:
                notes.append(
                    f"round {len(rounds)}: {names} tie for fewest votes; "
                    f"{fmt(left[0])} had fewer in an earlier round and is dropped"
                )
                return left
        losers = left
    notes.append(
        f"round {len(rounds)}: {', '.join(map(fmt, losers))} tie for fewest votes; all are dropped"
    )
    return losers


def pairwise(p: Profile) -> Pairwise:
    """Head-to-head counts between every pair of options (ranked or score ballots)."""
    _need(p, "ranking", "scores")
    return Pairwise(p.options, p.pairwise_counts, p.n)


@_rule("points", "ranking", "scores")
def borda(p: Profile) -> Outcome:
    """Borda count. Each ballot gives an option one point for every option ranked below
    it, and half a point for every option ranked equal.

    With k options, a full ranking gives k-1, k-2, ..., 0 points. Options a ballot
    leaves out tie at the bottom and share the points left over.
    """
    c = p.pairwise_counts
    ties = p.n - c - c.T
    np.fill_diagonal(ties, 0.0)
    pts = c.sum(axis=1) + 0.5 * ties.sum(axis=1)
    tally = {o: float(v) for o, v in zip(p.options, pts, strict=True)}
    return Outcome("borda", _best(tally), tally, "points", **_base(p))


@_rule("head-to-head wins", "ranking", "scores")
def condorcet(p: Profile) -> Outcome:
    """The Condorcet winner: the option that beats every other head to head.

    There may be none: a majority cycle (a beats b, b beats c, c beats a) or a tie
    leaves no winner, and `notes` says which. The tally is head-to-head wins.
    """
    pw = pairwise(p)
    wins = {o: float(w) for o, (w, _, _) in pw.wins().items()}
    cw = pw.condorcet_winner
    notes: tuple[str, ...] = ()
    if cw is None and len(p.options) > 1:
        cyc = pw.top_cycles()
        if cyc:
            notes = ("majority cycle: " + "; ".join(" ".join(map(fmt, c)) for c in cyc),)
        else:
            notes = ("tie at the top: " + ", ".join(map(fmt, pw.smith_set)),)
    winners = (cw,) if cw is not None else ((p.options[0],) if len(p.options) == 1 else ())
    return Outcome("condorcet", winners, wins, "head-to-head wins", notes=notes, **_base(p))


@_rule("head-to-head wins", "ranking", "scores")
def copeland(p: Profile) -> Outcome:
    """Copeland's method: most head-to-head wins, each tie counting a half."""
    pw = pairwise(p)
    tally = {o: w + 0.5 * t for o, (w, t, _) in pw.wins().items()}
    return Outcome("copeland", _best(tally), tally, "head-to-head wins", **_base(p))


@_rule("beatpath wins", "ranking", "scores")
def schulze(p: Profile) -> Outcome:
    """The Schulze method (beatpath), with winning votes.

    The strength of a path is its weakest head-to-head win. An option wins if its
    strongest path to every other option is at least as strong as the reverse.
    It always picks the Condorcet winner when there is one. The tally is the number
    of options each one beats by strongest path.
    """
    d = p.pairwise_counts
    k = len(p.options)
    s = np.where(d > d.T + EPS, d, 0.0)
    for i in range(k):
        for j in range(k):
            if i != j:
                s[j] = np.maximum(s[j], np.minimum(s[j, i], s[i]))
    np.fill_diagonal(s, 0.0)
    beats = (s > s.T + EPS).sum(axis=1)
    winners = tuple(o for i, o in enumerate(p.options) if (s[i] >= s[:, i] - EPS).all())
    tally = {o: float(b) for o, b in zip(p.options, beats, strict=True)}
    return Outcome("schulze", winners, tally, "beatpath wins", **_base(p))


# --- approval and scores -----------------------------------------------------------------


@_rule("approvals", "approval", "scores")
def approval(p: Profile, threshold: float | None = None) -> Outcome:
    """Approval voting: the option approved on the most ballots wins.

    Args:
        p: Approval ballots, or score ballots with `threshold`.
        threshold: For score ballots, the lowest score that counts as approval.
    """
    a = p.as_approval(threshold)
    if a.n <= EPS:
        notes = ("no ballot approves any option",)
        tally = dict.fromkeys(a.options, 0.0)
        return Outcome("approval", (), tally, "approvals", notes=notes, **_base(a))
    tally = dict.fromkeys(a.options, 0.0)
    for b, c in zip(a.ballots, a.counts, strict=True):
        for o in b:
            tally[o] += float(c)
    return Outcome("approval", _best(tally), tally, "approvals", **_base(a))


def _mean_scores(p: Profile) -> dict[Any, float]:
    s = np.asarray(p.ballots, dtype=float).reshape(len(p.ballots), len(p.options))
    means = (p.counts @ s) / p.n
    return {o: float(v) for o, v in zip(p.options, means, strict=True)}


@_rule("mean score", "scores")
def score(p: Profile) -> Outcome:
    """Score (range) voting: the highest mean score wins."""
    tally = _mean_scores(p)
    return Outcome("score", _best(tally), tally, "mean score", **_base(p))


@_rule("runoff preferences", "scores")
def star(p: Profile) -> Outcome:
    """STAR voting: Score Then Automatic Runoff.

    The two options with the highest mean scores go to a runoff. The finalist
    scored higher on more ballots wins. A runoff tie goes to the higher mean score;
    if that ties too, both win. A tie for a runoff place is broken by head-to-head
    wins among the tied options; if that ties too, all of them go through, and the
    runoff winner is the finalist with the most head-to-head wins.
    """
    means = _mean_scores(p)
    base = _base(p)
    notes: list[str] = []
    c = p.pairwise_counts
    idx = {o: i for i, o in enumerate(p.options)}
    ordered = sorted(means.values(), reverse=True)
    cut = ordered[1] if len(ordered) > 1 else ordered[0]
    sure = [o for o, v in means.items() if v > cut + EPS]
    tied = [o for o, v in means.items() if abs(v - cut) <= EPS]
    finalists = list(sure)
    if len(sure) + len(tied) > 2:
        wins = {
            o: sum(c[idx[o], idx[x]] > c[idx[x], idx[o]] + EPS for x in tied if x != o)
            for o in tied
        }
        need = 2 - len(sure)
        ranked = sorted(tied, key=lambda o: -wins[o])
        cutoff = wins[ranked[need - 1]]
        go = [o for o in tied if wins[o] >= cutoff]
        finalists += go
        if len(go) > need:
            notes.append(f"tie for a runoff place; {len(finalists)} options go through")
        else:
            notes.append("tie for a runoff place, broken by head-to-head wins")
    else:
        finalists += tied
    finalists = [o for o in p.options if o in finalists]
    measure = "runoff preferences"
    prefs = {o: float(sum(c[idx[o], idx[x]] for x in finalists if x != o)) for o in finalists}
    if len(finalists) == 2:
        a, b = finalists
        if abs(prefs[a] - prefs[b]) > EPS:
            winners: tuple[Any, ...] = (a,) if prefs[a] > prefs[b] else (b,)
        else:
            winners = _best({a: means[a], b: means[b]})
            notes.append("runoff tie, decided by mean score" if len(winners) == 1 else "runoff tie")
    else:
        wins = {
            o: float(sum(c[idx[o], idx[x]] > c[idx[x], idx[o]] + EPS for x in finalists if x != o))
            for o in finalists
        }
        winners = _best(wins)
        prefs, measure = wins, "runoff head-to-head wins"
    return Outcome(
        "star",
        winners,
        prefs,
        measure,
        rounds=(means, prefs),
        notes=tuple(notes),
        **base,
    )


# --- registry ----------------------------------------------------------------------------


@dataclass(frozen=True)
class Rule:
    """A voting rule in the registry.

    Attributes:
        name: The name to pass to `elect`.
        fn: The rule: `fn(profile, **options) -> Outcome`.
        ballots: The ballot types it counts.
        summary: One line on how it picks a winner.
    """

    name: str
    fn: Callable[..., Outcome]
    ballots: frozenset[str]
    summary: str


_RANKED = frozenset({"ranking", "scores"})
RULES: dict[str, Rule] = {
    r.name: r
    for r in (
        Rule(
            "plurality",
            plurality,
            frozenset({"choice", "ranking", "scores"}),
            "most first preferences",
        ),
        Rule(
            "majority",
            majority,
            frozenset({"choice", "ranking", "scores"}),
            "more than half the first preferences, if any option has it",
        ),
        Rule("top_two", top_two, _RANKED, "a majority, else a runoff between the top two"),
        Rule("irv", irv, _RANKED, "instant runoff (ranked choice)"),
        Rule("borda", borda, _RANKED, "most Borda points"),
        Rule("condorcet", condorcet, _RANKED, "beats every other option head to head, if one does"),
        Rule("copeland", copeland, _RANKED, "most head-to-head wins"),
        Rule("schulze", schulze, _RANKED, "strongest beatpath"),
        Rule("approval", approval, frozenset({"approval", "scores"}), "most approvals"),
        Rule("score", score, frozenset({"scores"}), "highest mean score"),
        Rule("star", star, frozenset({"scores"}), "score then automatic runoff"),
    )
}
"""Every built-in rule, by name."""

ALIASES = {
    "ranked_choice": "irv",
    "instant_runoff": "irv",
    "range": "score",
    "two_round": "top_two",
}


def rules_for(ballot_type: str, *, threshold: float | None = None) -> list[str]:
    """Names of the built-in rules that can count ballots of this type.

    Approval voting on score ballots needs a `threshold`, so it is listed only with one.
    """
    names = [n for n, r in RULES.items() if ballot_type in r.ballots]
    if ballot_type == "scores" and threshold is None:
        names.remove("approval")
    return names


def get_rule(rule: str | Callable[..., Outcome]) -> tuple[str, Callable[..., Outcome]]:
    """Look up a rule by name, or accept a function `fn(profile, **options) -> Outcome`."""
    if not isinstance(rule, str):
        return getattr(rule, "__name__", "custom"), rule
    name = ALIASES.get(rule, rule)
    if name not in RULES:
        raise ValueError(f"unknown rule {rule!r}; rules are {list(RULES)}")
    return name, RULES[name].fn


def elect(p: Profile, rule: str | Callable[..., Outcome] = "plurality", **options: Any) -> Outcome:
    """Count a profile with one rule.

    Args:
        p: The ballots.
        rule: A rule name from `RULES` (or an alias such as `"ranked_choice"`), or
            your own function `fn(profile, **options) -> Outcome`.
        **options: Passed to the rule, for example `ties="all"` for IRV or
            `threshold=4` for approval voting on score ballots. An option the rule
            doesn't take raises `TypeError`.
    """
    name, fn = get_rule(rule)
    _check_options([(name, fn)], options)
    return fn(p, **options)


def _accepted(fn: Callable[..., Any], options: dict[str, Any]) -> dict[str, Any]:
    params = inspect.signature(fn).parameters
    if any(v.kind is inspect.Parameter.VAR_KEYWORD for v in params.values()):
        return options
    return {k: v for k, v in options.items() if k in params}


def _check_options(rules: list[tuple[str, Callable[..., Any]]], options: dict[str, Any]) -> None:
    """Raise `TypeError` for an option that none of the rules takes, such as a typo."""
    unused = [k for k in options if not any(k in _accepted(fn, {k: 1}) for _, fn in rules)]
    if unused:
        names = ", ".join(n for n, _ in rules)
        raise TypeError(f"no rule here ({names}) takes option(s) {unused}")


def elect_all(
    p: Profile, rules: Sequence[str | Callable[..., Outcome]] | None = None, **options: Any
) -> Election:
    """Count a profile with several rules. By default, every rule that fits the ballots.

    Options go to the rules that take them (`ties`, `seed`, `threshold`). An option
    that none of the rules takes raises `TypeError`.
    """
    names = (
        list(rules) if rules is not None else rules_for(p.type, threshold=options.get("threshold"))
    )
    found = [get_rule(r) for r in names]
    _check_options(found, options)
    out = Election()
    for name, fn in found:
        out[name] = fn(p, **_accepted(fn, options))
    return out


def win_shares(
    p: Profile,
    rules: Sequence[str | Callable[..., Outcome]] | None = None,
    *,
    reps: int = 1000,
    seed: int = 0,
    **options: Any,
) -> WinShares:
    """How often each option wins under each rule across bootstrap resamples of the ballots.

    Each resample draws the same number of ballots with replacement (within each group
    when the profile is balanced) and counts them with every rule. A tie splits the
    win equally among the tied options. Resamples where a rule finds no winner count
    under `"(no winner)"`.
    """
    names = [
        get_rule(r)
        for r in (
            rules if rules is not None else rules_for(p.type, threshold=options.get("threshold"))
        )
    ]
    _check_options(names, options)
    rng = np.random.default_rng(seed)
    acc: dict[str, dict[Any, float]] = {n: dict.fromkeys(p.options, 0.0) for n, _ in names}
    for _ in range(reps):
        q = p.resample(rng)
        for name, fn in names:
            o = fn(q, **_accepted(fn, options))
            if o.winners:
                for w in o.winners:
                    acc[name][w] += 1 / len(o.winners)
            else:
                acc[name]["(no winner)"] = acc[name].get("(no winner)", 0.0) + 1
    return WinShares({n: {o: v / reps for o, v in d.items()} for n, d in acc.items()}, reps)


__all__ = [
    "ALIASES",
    "RULES",
    "Rule",
    "approval",
    "borda",
    "condorcet",
    "copeland",
    "elect",
    "elect_all",
    "get_rule",
    "irv",
    "majority",
    "pairwise",
    "plurality",
    "rules_for",
    "schulze",
    "score",
    "show",
    "star",
    "top_two",
    "win_shares",
]
