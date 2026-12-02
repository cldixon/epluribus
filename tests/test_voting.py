"""Voting rules: textbook profiles with known answers, tie policies, properties, end to end."""

from __future__ import annotations

import itertools
import random
from enum import Enum
from typing import Annotated, Any, Literal

import numpy as np
import pytest
from pydantic import BaseModel, Field, ValidationError

import epluribus as ep
from epluribus import voting as v
from epluribus.clients.base import Client
from epluribus.errors import InvalidOutputError

RANKED_RULES = [
    "plurality",
    "majority",
    "top_two",
    "irv",
    "borda",
    "condorcet",
    "copeland",
    "schulze",
]


def ranked(counts: dict[str, int], options: str | None = None) -> v.Profile:
    """A profile from `{"ABC": 5, ...}`: each key is a ranking, one letter per option."""
    opts = options or "".join(sorted(set("".join(counts))))
    ballots = [list(k) for k, c in counts.items() for _ in range(c)]
    return v.Profile.from_ballots("ranking", tuple(opts), ballots)


# --- textbook profiles -------------------------------------------------------------------

# 25 voters. Plurality, IRV, Borda and Condorcet pick four different winners.
FOUR_WINNERS = {"CADB": 5, "DABC": 7, "BADC": 6, "CBAD": 7}


def test_four_rules_four_winners() -> None:
    p = ranked(FOUR_WINNERS)
    # First preferences: C 12, D 7, B 6, A 0.
    assert v.plurality(p).winners == ("C",)
    assert v.plurality(p).tally == {"A": 0, "B": 6, "C": 12, "D": 7}
    # IRV: A (0) out, then B (6) out; BADC goes to D. D 13 beats C 12.
    out = v.irv(p)
    assert out.winners == ("D",)
    assert [set(r) for r in out.rounds] == [set("ABCD"), set("BCD"), set("CD")]
    assert out.rounds[-1] == {"C": 12, "D": 13}
    # Borda with 3-2-1-0 points: A 43, B 39, C 36, D 32.
    assert v.borda(p).tally == {"A": 43, "B": 39, "C": 36, "D": 32}
    assert v.borda(p).winners == ("A",)
    # B beats every other option 13 to 12.
    assert v.condorcet(p).winners == ("B",)
    assert v.copeland(p).winners == ("B",)
    assert v.schulze(p).winners == ("B",)
    # No majority; the top two (C and D) go to a runoff that D wins 13 to 12.
    assert v.majority(p).winners == ()
    assert v.top_two(p).winners == ("D",)
    assert v.top_two(p).rounds[1] == {"C": 12, "D": 13}
    e = v.elect_all(p)
    assert not e.agree
    assert e.winners["irv"] == ("D",)


def test_condorcet_cycle() -> None:
    # The Condorcet paradox: A beats B, B beats C, C beats A, each 2 to 1.
    p = ranked({"ABC": 1, "BCA": 1, "CAB": 1})
    pw = v.pairwise(p)
    assert pw["A", "B"] == 2
    assert pw.beats("A", "B")
    assert pw.beats("B", "C")
    assert pw.beats("C", "A")
    assert pw.condorcet_winner is None
    assert pw.condorcet_loser is None
    assert pw.has_cycle
    assert pw.cycles() == [("A", "B", "C")]
    assert pw.smith_set == ("A", "B", "C")
    out = v.condorcet(p)
    assert out.winners == ()
    assert "cycle" in out.notes[0]
    for rule in ("plurality", "irv", "borda", "copeland", "schulze"):
        assert v.elect(p, rule).winners == ("A", "B", "C"), rule


def test_rock_paper_scissors_with_more_voters() -> None:
    p = ranked({"RSP": 10, "PRS": 10, "SPR": 10})
    pw = v.pairwise(p)
    assert pw.has_cycle
    assert v.condorcet(p).winner is None
    assert v.schulze(p).tie


def test_irv_monotonicity_failure() -> None:
    # 39 A>B>C, 35 B>C>A, 26 C>A>B: C is out first, and A wins 65 to 35.
    before = ranked({"ABC": 39, "BCA": 35, "CAB": 26})
    assert v.irv(before).winners == ("A",)
    # Ten B>C>A voters move A to the top. Now B is out first, and C wins 51 to 49.
    after = ranked({"ABC": 49, "BCA": 25, "CAB": 26})
    assert v.irv(after).winners == ("C",)
    assert v.irv(after).rounds[-1] == {"A": 49, "C": 51}


def test_condorcet_loser_and_winner() -> None:
    p = ranked({"ABC": 3, "BAC": 2})
    pw = v.pairwise(p)
    assert pw.condorcet_winner == "A"
    assert pw.condorcet_loser == "C"
    assert pw.wins() == {"A": (2, 0, 0), "B": (1, 0, 1), "C": (0, 0, 2)}
    assert not pw.has_cycle


def test_majority_and_top_two_outright() -> None:
    p = ranked({"ABC": 6, "BCA": 3, "CBA": 2})
    assert v.majority(p).winners == ("A",)
    out = v.top_two(p)
    assert out.winners == ("A",)
    assert len(out.rounds) == 1


def test_top_two_tie_for_runoff_place() -> None:
    p = ranked({"ABC": 4, "BCA": 3, "CBA": 3})
    out = v.top_two(p)
    assert set(out.rounds[1]) == {"A", "B", "C"}
    assert "tie for a runoff place" in out.notes[0]


# --- partial rankings ----------------------------------------------------------------------


def test_partial_rankings() -> None:
    # One ballot ranks only a: a gets 2 Borda points; b and c share the last place.
    p = v.Profile.from_ballots("ranking", ("a", "b", "c"), [["a"]])
    assert v.borda(p).tally == {"a": 2.0, "b": 0.5, "c": 0.5}
    pw = v.pairwise(p)
    assert pw["a", "b"] == 1
    assert pw["b", "c"] == 0
    # IRV: a ballot with no remaining option is exhausted.
    p = v.Profile.from_ballots("ranking", ("a", "b", "c"), [["a"], ["a"], ["b"], ["b", "c"], ["c"]])
    out = v.irv(p)
    assert out.rounds[0] == {"a": 2, "b": 2, "c": 1}
    # c out: its ballot has nothing else; b-c stays with b. 2-2 tie at the end.
    assert out.winners == ("a", "b")


def test_empty_ranking_abstains() -> None:
    p = v.Profile.from_ballots("ranking", ("a", "b"), [["a"], []])
    assert p.n == 1
    assert p.abstained == 1


# --- IRV tie policies ----------------------------------------------------------------------

TIES = {"A": 6, "B": 4, "CB": 3, "DCB": 1}


def test_irv_ties_previous() -> None:
    p = ranked(TIES, "ABCD")
    out = v.irv(p)  # B and C tie at 4 in round 2; C had fewer in round 1, so C is out
    assert out.winners == ("B",)
    assert out.rounds[-1] == {"A": 6, "B": 8}
    assert "C had fewer in an earlier round" in out.notes[0]


def test_irv_ties_all() -> None:
    p = ranked(TIES, "ABCD")
    out = v.irv(p, ties="all")
    assert out.winners == ("A",)
    assert "all are dropped" in out.notes[0]


def test_irv_ties_random_is_seeded_and_recorded() -> None:
    p = ranked(TIES, "ABCD")
    a = v.irv(p, ties="random", seed=3)
    assert a == v.irv(p, ties="random", seed=3)
    assert "seeded draw" in a.notes[0]
    results = {v.irv(p, ties="random", seed=s).winners for s in range(20)}
    assert results <= {("A",), ("B",)}
    with pytest.raises(ValueError, match="ties"):
        v.irv(p, ties="coin")  # ty: ignore[invalid-argument-type]


def test_previous_falls_back_to_all() -> None:
    p = ranked({"AB": 2, "BA": 2, "C": 1, "D": 1}, "ABCD")
    out = v.irv(p)  # C and D tie in every round so far
    assert "all are dropped" in out.notes[0]
    assert out.winners == ("A", "B")


def test_every_ballot_exhausted() -> None:
    p = v.Profile.from_ballots("ranking", ("a", "b", "c"), [["a"], ["b"], ["c"]])
    assert v.irv(p).winners == ("a", "b", "c")


# --- choice, approval, scores ----------------------------------------------------------------


def test_choice_ballots() -> None:
    p = v.Profile.from_ballots(
        "choice", ("yes", "no", "abstain"), ["yes"] * 5 + ["no"] * 3 + ["abstain"] * 4
    )
    assert v.plurality(p).winners == ("yes",)
    assert v.majority(p).winners == ()
    q = p.restrict(["yes", "no"])
    assert q.abstained == 4
    assert q.n == 8
    assert v.majority(q).winners == ("yes",)
    out = v.elect_all(q)
    assert list(out) == ["plurality", "majority"]


def test_choice_ballots_reject_runoffs() -> None:
    p = v.Profile.from_ballots("choice", ("a", "b"), ["a", "b"])
    for rule in ("irv", "borda", "condorcet", "top_two", "schulze"):
        with pytest.raises(ep.KindError, match="single choice"):
            v.elect(p, rule)
    with pytest.raises(ep.KindError):
        v.pairwise(p)


def test_approval() -> None:
    p = v.Profile.from_ballots("approval", "abc", [["a", "b"], ["b"], ["b", "c"], ["a"]])
    out = v.approval(p)
    assert out.tally == {"a": 2, "b": 3, "c": 1}
    assert out.winners == ("b",)
    with pytest.raises(ep.KindError, match="approval"):
        v.plurality(p)
    with pytest.raises(ep.KindError):
        v.irv(p)


def test_score_and_star() -> None:
    # Mean scores: a 3.2, b 3.4, c 1.0. STAR runoff a vs b: a higher on 3, b on 2.
    ballots = [
        {"a": 5, "b": 4, "c": 0},
        {"a": 5, "b": 4, "c": 0},
        {"a": 4, "b": 3, "c": 2},
        {"a": 0, "b": 3, "c": 2},
        {"a": 2, "b": 3, "c": 1},
    ]
    p = v.Profile.from_ballots("scores", "abc", ballots, scale=(0, 5))
    assert v.score(p).winners == ("b",)
    assert v.score(p).tally == pytest.approx({"a": 3.2, "b": 3.4, "c": 1.0})
    out = v.star(p)
    assert out.winners == ("a",)
    assert out.tally == {"a": 3, "b": 2}
    assert out.rounds[0] == v.score(p).tally
    assert v.approval(p, threshold=3).tally == {"a": 3, "b": 5, "c": 0}
    with pytest.raises(ValueError, match="threshold"):
        v.approval(p)
    # Score ballots count as rankings for the ranked rules.
    assert v.plurality(p).tally == {"a": 3, "b": 2, "c": 0}
    assert "approval" not in v.rules_for("scores")
    assert "approval" in v.elect_all(p, threshold=3)


def test_star_runoff_tie_goes_to_higher_score() -> None:
    ballots = [{"a": 5, "b": 0}, {"a": 0, "b": 1}]
    p = v.Profile.from_ballots("scores", "ab", ballots)
    out = v.star(p)
    assert out.winners == ("a",)
    assert "decided by mean score" in out.notes[0]


def test_star_tie_for_runoff_place() -> None:
    # b and c tie on mean score for second place; c beats b head to head, 2 to 1.
    ballots = [{"a": 5, "b": 3, "c": 0}, {"a": 5, "b": 0, "c": 1}, {"a": 0, "b": 2, "c": 4}]
    p = v.Profile.from_ballots("scores", "abc", ballots)
    out = v.star(p)
    assert set(out.tally) == {"a", "c"}
    assert "broken by head-to-head" in out.notes[0]
    assert out.winners == ("a",)


def test_scores_with_ties_split_first_preferences() -> None:
    p = v.Profile.from_ballots("scores", "abc", [[3, 3, 0]])
    assert v.plurality(p).tally == {"a": 0.5, "b": 0.5, "c": 0.0}
    assert v.plurality(p).winners == ("a", "b")


def test_no_ballots() -> None:
    p = v.Profile.from_ballots("ranking", "abc", [])
    for rule in RANKED_RULES:
        out = v.elect(p, rule)
        assert out.winners == (), rule
        assert out.notes == ("no ballots to count",)
    ws = v.win_shares(p, ["irv"], reps=5)
    assert ws["irv"]["(no winner)"] == 1.0


def test_unknown_rule_and_candidates() -> None:
    p = ranked({"AB": 1})
    with pytest.raises(ValueError, match="unknown rule"):
        v.elect(p, "dictator")
    with pytest.raises(ValueError, match="unknown option"):
        p.restrict(["Z"])
    assert v.elect(p, "ranked_choice").rule == "irv"


def test_custom_rule() -> None:
    def last_place(p: v.Profile) -> v.Outcome:
        tally, _ = p.first_preferences()
        low = min(tally.values())
        return v.Outcome(
            "last_place", tuple(o for o, x in tally.items() if x == low), tally, "votes"
        )

    p = ranked({"AB": 2, "BA": 1})
    assert v.elect(p, last_place).winners == ("B",)
    assert "last_place" in v.elect_all(p, ["irv", last_place])


# --- bootstrap ---------------------------------------------------------------------------------


def test_win_shares() -> None:
    p = ranked(FOUR_WINNERS)
    ws = v.win_shares(p, ["plurality", "condorcet"], reps=300, seed=1)
    assert ws.reps == 300
    for d in ws.values():
        assert sum(d.values()) == pytest.approx(1.0)
    assert ws["plurality"]["C"] > 0.5
    assert ws == v.win_shares(p, ["plurality", "condorcet"], reps=300, seed=1)
    assert "win shares over 300" in repr(ws)


def test_win_shares_unanimous() -> None:
    p = ranked({"BAC": 7})
    ws = v.win_shares(p, reps=50)
    assert all(d["B"] == 1.0 for d in ws.values())


def test_balance_weights_groups_equally() -> None:
    ballots = [["a", "b"]] * 9 + [["b", "a"]] * 3
    groups = ["big"] * 9 + ["small"] * 3
    p = v.Profile.from_ballots("ranking", "ab", ballots, groups=groups, balance=True)
    assert p.n == pytest.approx(12)
    assert v.plurality(p).tally == pytest.approx({"a": 6, "b": 6})
    q = p.resample(np.random.default_rng(0))
    assert q.strata.sum(axis=1).tolist() == [9, 3]
    with pytest.raises(ValueError, match="balance"):
        v.Profile.from_ballots("ranking", "ab", ballots, balance=True)


# --- properties --------------------------------------------------------------------------------


def random_profile(rng: random.Random, options: str = "ABCD") -> dict[str, int]:
    perms = ["".join(x) for x in itertools.permutations(options)]
    kinds = rng.sample(perms, rng.randint(2, 6))
    return {k: rng.randint(1, 9) for k in kinds}


@pytest.mark.parametrize("seed", range(40))
def test_properties(seed: int) -> None:
    rng = random.Random(seed)
    counts = random_profile(rng)
    p = ranked(counts, "ABCD")
    base = {r: v.elect(p, r).winners for r in RANKED_RULES}

    # The order of the ballots doesn't matter.
    ballots = [list(k) for k, c in counts.items() for _ in range(c)]
    rng.shuffle(ballots)
    q = v.Profile.from_ballots("ranking", tuple("ABCD"), ballots)
    assert {r: v.elect(q, r).winners for r in RANKED_RULES} == base

    # Relabeling the options relabels the winners.
    rename = dict(zip("ABCD", "WXYZ", strict=True))
    relabeled = ranked({"".join(rename[c] for c in k): n for k, n in counts.items()}, "WXYZ")
    for r in RANKED_RULES:
        assert set(v.elect(relabeled, r).winners) == {rename[w] for w in base[r]}, r

    # A Condorcet winner wins under Copeland and Schulze, and is the Smith set.
    pw = v.pairwise(p)
    if pw.condorcet_winner is not None:
        assert base["copeland"] == base["schulze"] == (pw.condorcet_winner,)
        assert pw.smith_set == (pw.condorcet_winner,)
    # Schulze winners are in the Smith set.
    assert set(base["schulze"]) <= set(pw.smith_set)
    # A majority winner wins plurality, IRV and top-two.
    if base["majority"]:
        assert base["plurality"] == base["irv"] == base["top_two"] == base["majority"]
    # Borda points add up to n * k(k-1)/2.
    assert sum(v.borda(p).tally.values()) == pytest.approx(p.n * 6)


@pytest.mark.parametrize("seed", range(20))
def test_unanimous_first_choice_always_wins(seed: int) -> None:
    rng = random.Random(seed)
    rest = list("BCD")
    ballots = []
    for _ in range(rng.randint(1, 15)):
        rng.shuffle(rest)
        ballots.append(["A", *rest])
    p = v.Profile.from_ballots("ranking", tuple("ABCD"), ballots)
    for r in RANKED_RULES:
        assert v.elect(p, r).winners == ("A",), r


@pytest.mark.parametrize("seed", range(10))
def test_score_rules_unanimous(seed: int) -> None:
    rng = random.Random(seed)
    ballots = []
    for _ in range(rng.randint(1, 10)):
        others = {o: rng.randint(0, 4) for o in "bcd"}
        ballots.append({"a": 5, **others})
    p = v.Profile.from_ballots("scores", "abcd", ballots, scale=(0, 5))
    for r in ("score", "star", "plurality", "irv", "condorcet", "schulze"):
        assert v.elect(p, r).winners == ("a",), r
    assert v.approval(p, threshold=5).winners == ("a",)


# --- schemas -------------------------------------------------------------------------------------

Candidate = Literal["Alvarez", "Brooks", "Chen"]


class Ratings(BaseModel):
    Alvarez: int = Field(ge=0, le=5)
    Brooks: int = Field(ge=0, le=5)
    Chen: int = Field(ge=0, le=5)


class Ballot(BaseModel):
    choice: Literal["Alvarez", "Brooks", "Chen", "abstain"]
    ranking: Annotated[list[Candidate], ep.Ranking()]
    full: Annotated[list[Candidate], ep.Ranking(complete=True)]
    approve: list[Candidate]
    scores: Annotated[Ratings, ep.Scores()]
    maybe: Annotated[list[Candidate], ep.Ranking()] | None = None
    note: str


def test_field_kinds() -> None:
    specs = ep.schema_specs(Ballot)
    assert specs["ranking"].kind == ep.Kind.RANKING
    assert specs["ranking"].levels == ("Alvarez", "Brooks", "Chen")
    assert not specs["ranking"].complete
    assert specs["full"].complete
    assert specs["maybe"].kind == ep.Kind.RANKING
    assert specs["maybe"].optional
    s = specs["scores"]
    assert s.kind == ep.Kind.SCORES
    assert s.levels == ("Alvarez", "Brooks", "Chen")
    assert (s.lo, s.hi, s.integer) == (0, 5, True)
    assert specs["approve"].kind == ep.Kind.MULTI_SELECT


def test_ranking_validation() -> None:
    good = {"Alvarez": 1, "Brooks": 2, "Chen": 3}
    base: dict[str, Any] = {"choice": "Chen", "approve": [], "scores": good, "note": ""}
    Ballot(ranking=["Chen"], full=["Chen", "Brooks", "Alvarez"], **base)
    with pytest.raises(ValidationError, match="more than once"):
        Ballot(ranking=["Chen", "Chen"], full=["Chen", "Brooks", "Alvarez"], **base)
    with pytest.raises(ValidationError, match="leaves out 'Alvarez'"):
        Ballot(ranking=["Chen"], full=["Chen", "Brooks"], **base)
    text = '{"choice": "Chen", "ranking": ["Chen", "Chen"], "full": ["Chen", "Brooks", "Alvarez"], '
    text += '"approve": [], "scores": {"Alvarez": 1, "Brooks": 1, "Chen": 1}, "note": ""}'
    with pytest.raises(InvalidOutputError):
        Client.validate(Ballot, text)


def test_ranking_json_schema() -> None:
    props = Ballot.model_json_schema()["properties"]
    assert "at most once" in props["ranking"]["description"]
    assert "every option exactly once" in props["full"]["description"]
    assert "uniqueItems" not in props["ranking"]
    assert "minItems" not in props["full"]


def test_marker_errors() -> None:
    with pytest.raises(TypeError, match="list of Literal"):

        class Bad(BaseModel):
            r: Annotated[str, ep.Ranking()]

    class Mixed(BaseModel):
        a: int = Field(ge=0, le=5)
        b: int = Field(ge=0, le=10)

    class Words(BaseModel):
        a: str

    class B1(BaseModel):
        s: Annotated[Mixed, ep.Scores()]

    class B2(BaseModel):
        s: Annotated[Words, ep.Scores()]

    class B3(BaseModel):
        s: Annotated[int, ep.Scores()]

    with pytest.raises(TypeError, match="same bounds"):
        ep.schema_specs(B1)
    with pytest.raises(TypeError, match="int or float"):
        ep.schema_specs(B2)
    with pytest.raises(TypeError, match="pydantic model"):
        ep.schema_specs(B3)


# --- end to end ----------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def rs() -> ep.ResultSet:
    task = ep.Task("You are $role. Who should be mayor?", Ballot)
    models = [ep.FakeClient("m1", error_rate=0.05), ep.FakeClient("m2")]
    return ep.run(task, models, n=30, grid={"role": ["a nurse", "a builder"]}, max_retries=0)


def test_end_to_end_every_ballot_type(rs: ep.ResultSet) -> None:
    out = rs["choice"].elect(exclude=["abstain"])
    assert out.rule == "plurality"
    assert out.missing == len(rs.errors)
    assert out.n + out.abstained + out.missing == len(rs)
    assert rs["ranking"].elect("irv").winners
    assert rs["full"].elect_all().winners.keys() == set(RANKED_RULES)
    assert rs["approve"].elect("approval").winners
    e = rs["scores"].elect_all(threshold=3)
    assert {"score", "star", "approval", "irv"} <= set(e)
    assert isinstance(rs["ranking"].pairwise(), ep.Pairwise)


def test_fake_rankings_are_valid(rs: ep.ResultSet) -> None:
    for b in rs["full"].values():
        assert sorted(b) == ["Alvarez", "Brooks", "Chen"]
    partial = [b for b in rs["ranking"].values() if len(b) < 3]
    assert partial  # the fake client truncates some optional rankings
    for b in rs["ranking"].values():
        assert len(set(b)) == len(b)


def test_kind_errors_for_votes(rs: ep.ResultSet) -> None:
    with pytest.raises(ep.KindError, match="single choice"):
        rs["choice"].elect("irv")
    with pytest.raises(ep.KindError, match="voting needs"):
        rs["note"].elect()
    with pytest.raises(ep.KindError):
        rs["approve"].elect("borda")
    with pytest.raises(ep.KindError):
        rs["choice"].first_choices()
    with pytest.raises(ep.KindError):
        rs["ranking"].freq()
    with pytest.raises(ValueError, match="unknown option"):
        rs["choice"].elect(exclude=["nobody"])


def test_candidates(rs: ep.ResultSet) -> None:
    out = rs["full"].elect("plurality", candidates=["Alvarez", "Brooks"])
    assert set(out.tally) == {"Alvarez", "Brooks"}
    assert out.abstained == 0  # complete rankings always rank one of them
    assert out.n == rs["full"].n


def test_grouped_elections(rs: ep.ResultSet) -> None:
    g = rs.group_by("model")["full"]
    table = g.elect_all()
    assert set(table) == {"m1", "m2"}
    assert "irv" in repr(table)
    one = g.elect("borda")
    assert isinstance(one["m1"], ep.Outcome)
    ws = g.win_shares("irv", reps=50)
    assert sum(ws["m1"].values()) == pytest.approx(1)
    assert isinstance(g.pairwise()["m2"], ep.Pairwise)
    assert set(g.first_choices()["m1"]) == {"Alvarez", "Brooks", "Chen"}
    assert set(rs.group_by("role")["scores"].mean_scores()["a nurse"]) == {
        "Alvarez",
        "Brooks",
        "Chen",
    }


def test_balance_by_model(rs: ep.ResultSet) -> None:
    p = rs["full"].ballots(balance="model")
    assert p.strata_labels == ("m1", "m2")
    assert p.n == pytest.approx(rs["full"].n)
    totals = p.weights * p.strata.sum(axis=1)
    assert totals[0] == pytest.approx(totals[1])
    ws = rs["full"].win_shares(["irv"], reps=30, balance="model")
    assert sum(ws["irv"].values()) == pytest.approx(1)


def test_summaries_and_arrays(rs: ep.ResultSet) -> None:
    fc = rs["full"].first_choices()
    assert sum(iv.value for iv in fc.values()) == pytest.approx(1)
    ms = rs["scores"].mean_scores()
    assert all(0 <= iv.value <= 5 for iv in ms.values())
    a = rs["full"].array()
    assert a.shape == (len(rs), 3)
    ok = ~np.isnan(a).any(axis=1)
    assert (np.sort(a[ok], axis=1) == [1, 2, 3]).all()
    s = rs["scores"].array()
    assert s.shape == (len(rs), 3)
    summary = rs.summary()
    assert "first_choice" in summary["full"]
    assert "mean_scores" in summary["scores"]
    assert "first choice" in repr(summary)
    d = rs.group_by("role")["full"].diff("a nurse", "a builder")
    assert isinstance(d, ep.Differences)
    assert set(d) == {"Alvarez", "Brooks", "Chen"}
    with pytest.raises(ep.KindError, match="scores"):
        rs["scores"].diff(rs["scores"])


def test_display(rs: ep.ResultSet) -> None:
    out = rs["full"].elect("irv")
    text = repr(out)
    assert text.startswith("irv: ")
    assert "round 1" in text or "votes" in text
    assert "<table>" in out._repr_html_()
    e = rs["full"].elect_all()
    assert "top of the count" in repr(e)
    pw = rs["full"].pairwise()
    assert "ballots ranking row over column" in repr(pw)
    assert "<table>" in pw._repr_html_()
    df = pw.to_pandas()
    assert list(df.columns) == ["Alvarez", "Brooks", "Chen"]
    assert len(rs.group_by("model")["full"].elect_all().to_pandas()) == 2


def test_cache_round_trip(tmp_path: Any) -> None:
    task = ep.Task("Who?", Ballot)
    cache = ep.DiskCache(tmp_path / "c.sqlite")
    a = ep.run(task, ep.FakeClient("m"), n=8, cache=cache)
    b = ep.run(task, ep.FakeClient("m"), n=8, cache=cache)
    assert b.usage()["cache_hits"] == 8
    assert a["full"].values() == b["full"].values()
    assert a["scores"].array().tolist() == b["scores"].array().tolist()


# --- regressions from review --------------------------------------------------------------


def test_approval_threshold_nobody_reaches() -> None:
    p = v.Profile.from_ballots("scores", "abc", [(1, 2, 3), (3, 2, 1)])
    out = v.approval(p, threshold=5)
    assert out.winners == ()
    assert out.abstained == 2
    assert out.notes == ("no ballot approves any option",)


def test_balance_survives_exclude() -> None:
    # Group x: one vote for a, three abstentions. Group y: four votes for b.
    ballots = ["a"] + ["abstain"] * 3 + ["b"] * 4
    groups = ["x"] * 4 + ["y"] * 4
    p = v.Profile.from_ballots(
        "choice", ("a", "b", "abstain"), ballots, groups=groups, balance=True
    )
    q = p.restrict(["a", "b"])
    assert v.plurality(q).tally == pytest.approx({"a": 2.5, "b": 2.5})
    assert q.n == pytest.approx(5)


def test_balance_with_exclude_end_to_end(rs: ep.ResultSet) -> None:
    p = rs["choice"].ballots(exclude=["abstain"], balance="model")
    totals = p.weights * p.strata.sum(axis=1)
    assert totals[0] == pytest.approx(totals[1])


def test_unknown_options_raise() -> None:
    p = ranked({"AB": 1})
    with pytest.raises(TypeError, match="tie"):
        v.elect(p, "irv", tie="all")
    with pytest.raises(TypeError, match="bogus"):
        v.elect_all(p, ["irv", "borda"], bogus=1)
    with pytest.raises(TypeError, match="bogus"):
        v.win_shares(p, ["irv"], reps=2, bogus=1)
    # An option one of the rules takes is fine.
    assert v.elect_all(p, ["irv", "borda"], ties="all")


def test_condorcet_note_names_the_top_tie_not_a_lower_cycle() -> None:
    # a and b tie head to head and beat everyone else; c, d, e cycle below them.
    ballots = [
        ["a", "b", "c", "d", "e"],
        ["b", "a", "d", "e", "c"],
        ["a", "b", "e", "c", "d"],
        ["b", "a", "c", "d", "e"],
        ["a", "b", "d", "e", "c"],
        ["b", "a", "e", "c", "d"],
    ]
    p = v.Profile.from_ballots("ranking", "abcde", ballots)
    pw = v.pairwise(p)
    assert pw.smith_set == ("a", "b")
    assert pw.has_cycle
    assert pw.top_cycles() == []
    assert v.condorcet(p).notes == ("tie at the top: a, b",)
    assert "tie at the top" in repr(pw)


def test_bad_hand_built_ballots() -> None:
    with pytest.raises(ValueError, match="not options"):
        v.Profile.from_ballots("ranking", "ab", [["a", "z"]])
    with pytest.raises(ValueError, match="not options"):
        v.Profile.from_ballots("choice", "ab", ["z"])
    with pytest.raises(ValueError, match="finite"):
        v.Profile.from_ballots("scores", "ab", [(1, float("nan"))])


def test_star_with_three_finalists_shows_head_to_head_wins() -> None:
    # All three tie on mean score and in a head-to-head cycle, so all go through.
    ballots = [{"a": 2, "b": 1, "c": 0}, {"a": 0, "b": 2, "c": 1}, {"a": 1, "b": 0, "c": 2}]
    out = v.star(v.Profile.from_ballots("scores", "abc", ballots))
    assert out.measure == "runoff head-to-head wins"
    assert out.tally == {"a": 1, "b": 1, "c": 1}
    assert out.winners == ("a", "b", "c")


class Mood(Enum):
    CALM = "calm"
    TENSE = "tense"
    GLAD = "glad"


def test_enum_options_by_value() -> None:
    p = v.Profile.from_ballots("ranking", tuple(Mood), [[Mood.CALM, Mood.GLAD], [Mood.TENSE]])
    q = p.restrict(["calm", Mood.GLAD])
    assert q.options == (Mood.CALM, Mood.GLAD)
    assert q.abstained == 1
    with pytest.raises(ValueError, match="unknown option"):
        p.restrict(["happy"])


def test_empty_candidates_is_an_error(rs: ep.ResultSet) -> None:
    with pytest.raises(ValueError, match="at least one candidate"):
        rs["full"].elect(candidates=[])


def test_tallies_are_plain_floats() -> None:
    p = v.Profile.from_ballots("choice", "ab", ["a", "b", "a"])
    assert all(type(x) is float for x in v.plurality(p).tally.values())
