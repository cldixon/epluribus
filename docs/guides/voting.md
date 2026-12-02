# Voting

Every answer in a run can be a ballot. Count the ballots with a voting rule, and you get an election result: a winner, the full count, and how it was reached.

Different rules can pick different winners from the same ballots. Sampling also lets you rerun an election many times on resampled ballots, so you can see how stable a winner is.

Simulated ballots show a model's tendencies. They are not real voters.

## Ballot types

The schema decides the ballot type. Each type supports different rules.

| Ballot | Schema | Rules |
|---|---|---|
| Single choice | `Literal[...]`, `Enum`, `bool` | `plurality`, `majority` |
| Ranking | `Annotated[list[Literal[...]], ep.Ranking()]` | the single-choice rules, plus `top_two`, `irv`, `borda`, `condorcet`, `copeland`, `schulze` |
| Approval | `list[Literal[...]]` | `approval` |
| Scores | `Annotated[Model, ep.Scores()]` | `score`, `star`, every ranking rule, and `approval` with a `threshold` |

This page uses one schema with all four:

```python
from typing import Annotated, Literal

from pydantic import BaseModel, Field

import epluribus as ep
from epluribus.clients.anthropic import AnthropicClient

Candidate = Literal["Alvarez", "Brooks", "Chen", "Diaz"]


class Ratings(BaseModel):
    """Rate every candidate from 0 (worst) to 5 (best)."""

    Alvarez: int = Field(ge=0, le=5)
    Brooks: int = Field(ge=0, le=5)
    Chen: int = Field(ge=0, le=5)
    Diaz: int = Field(ge=0, le=5)


class Ballot(BaseModel):
    choice: Literal["Alvarez", "Brooks", "Chen", "Diaz", "abstain"]
    ranking: Annotated[list[Candidate], ep.Ranking()]
    approve: list[Candidate] = Field(description="Every candidate you would accept.")
    scores: Annotated[Ratings, ep.Scores()]


task = ep.Task(
    "You are $role. Four candidates are running for mayor: Alvarez (transit), "
    "Brooks (low taxes), Chen (housing) and Diaz (schools). Fill in your ballot.",
    Ballot,
)
panel = [
    AnthropicClient("claude-sonnet-5-5", effort="low"),
    AnthropicClient("claude-haiku-5-5", effort="low"),
]
rs = ep.run(task, panel, n=25, grid={"role": ["a nurse", "a shop owner", "a student"]})
```

In practice you would ask for one ballot type per question. Asking for all four in one answer makes each one depend on the others.

### Rankings

`ep.Ranking()` marks a list of options as a ranking, most preferred first. A ballot may rank only some options. The options it leaves out count as tied below the ones it ranks. Pass `ep.Ranking(complete=True)` to require every option.

The model can't be forced to list each option once. A ranking that repeats an option fails validation. It becomes an `invalid_output` record, which is kept and not retried. Count them with `rs.usage()["error_kinds"]`.

### Scores

`ep.Scores()` marks a nested model as a score ballot. Its fields are the options. Every field must be an `int` or `float`, with the same bounds.

## Count one election

`elect(rule)` counts the ballots with one rule:

```python
rs["ranking"].elect("irv")
```

```text
irv: Chen (n=148, missing=2)
option   round 1  round 2  round 3
-------  -------  -------  -------
Alvarez  31
Brooks   37       41
Chen     44       55       80
Diaz     36       52       66
```

Alvarez has the fewest first choices, so Alvarez is out after round 1, and those ballots move to their next choice. Then Brooks is out. Two ballots rank neither Chen nor Diaz, so they are exhausted in round 3.

The result is an `ep.Outcome`:

```python
out = rs["ranking"].elect("irv")
out.winner  # one winner, or None on a tie or no winner
out.winners  # every winner: empty for no winner, several on a tie
out.tally  # the final count
out.rounds  # the count of each round
out.n, out.abstained, out.missing  # ballots counted, abstained, missing
out.notes  # how ties were handled
```

Failed calls and `None` answers are missing. They are left out of the count and reported on the outcome.

### Candidates and abstentions

Use `exclude` to strike an option that isn't a candidate, such as `"abstain"`. A ballot left with no candidate abstains, and the outcome counts it:

```python
rs["choice"].elect("plurality", exclude=["abstain"])
rs["choice"].elect("majority", exclude=["abstain"])  # no winner unless one has > 50%
```

Use `candidates` to hold an election among some options only. A ranked ballot then counts for the candidates it ranks, in its order:

```python
rs["ranking"].elect("irv", candidates=["Brooks", "Chen"])  # a head-to-head race
```

## Compare rules

`elect_all()` counts the same ballots with every rule that fits the field:

```python
election = rs["ranking"].elect_all()
election.agree  # True if every rule picked the same winner
election.winners  # {rule: winners}
```

```text
rule       winner     top of the count
---------  ---------  -----------------------------------------
plurality  Chen       votes: Chen 44, Brooks 37, Diaz 36
majority   no winner  votes: Chen 44, Brooks 37, Diaz 36
top_two    Chen       votes: Chen 79, Brooks 69
irv        Chen       votes: Chen 80, Diaz 66
borda      Diaz       points: Diaz 245, Chen 236, Alvarez 211
condorcet  Diaz       head-to-head wins: Diaz 3, Chen 2, Alvarez 1
copeland   Diaz       head-to-head wins: Diaz 3, Chen 2, Alvarez 1
schulze    Diaz       beatpath wins: Diaz 3, Chen 2, Alvarez 1
```

A split like this is a finding. A candidate with many first choices can lose to one that most voters rank second.

Pass `rules` to choose:

```python
rs["ranking"].elect_all(["plurality", "irv", "condorcet"])
```

## Head to head

`pairwise()` counts, for each pair of options, the ballots that rank one above the other:

```python
pw = rs["ranking"].pairwise()
pw["Chen", "Diaz"]  # ballots ranking Chen above Diaz
pw.condorcet_winner  # beats every other option head to head, or None
pw.condorcet_loser  # loses to every other option, or None
pw.has_cycle  # True if majorities go round in a circle
pw.cycles()  # the options caught in each cycle
pw.smith_set  # the smallest set that beats everyone outside it
```

A Condorcet cycle (a beats b, b beats c, c beats a) means no option beats all others. Then `condorcet` finds no winner, and the other rules settle it in different ways.

## How stable is the winner?

A winner from 150 ballots could change with another 150. `win_shares()` resamples the ballots with replacement, reruns every rule, and reports how often each option wins:

```python
rs["ranking"].win_shares(["plurality", "irv", "condorcet"], reps=500)
```

```text
win shares over 500 bootstrap resamples
rule       Alvarez  Brooks  Chen   Diaz   (no winner)
---------  -------  ------  -----  -----  -----------
plurality  0.024    0.214   0.552  0.210  0.000
irv        0.050    0.126   0.570  0.254  0.000
condorcet  0.014    0.026   0.262  0.566  0.132
```

A share near 1 means the winner holds up under sampling noise. A share near 0.5 means the result is close. A tie splits the win. Resamples where a rule finds no winner count under `(no winner)`; for `condorcet`, that is how often the resampled ballots have no Condorcet winner.

A win share is not the chance of winning a real election. It describes the ballots you sampled, the way an interval does.

## Elections by group

Group as usual. Each group holds its own election:

```python
rs.group_by("model")["ranking"].elect_all()
rs.group_by("role")["ranking"].elect("irv")
rs.group_by("model")["ranking"].win_shares("irv", reps=200)
```

```text
model              plurality  majority   top_two  irv   borda  condorcet  copeland  schulze
-----------------  ---------  ---------  -------  ----  -----  ---------  --------  -------
claude-sonnet-5-5  Chen       no winner  Chen     Chen  Chen   Chen       Chen      Chen
claude-haiku-5-5   Brooks     no winner  Diaz     Diaz  Diaz   Diaz       Diaz      Diaz
```

### One voice per model

Pooled ballots give each model as many votes as it has valid answers. A model that fails more often counts for less. Use `balance` to weight the ballots so that every group's counted ballots weigh the same in total. Abstentions, such as ballots struck by `exclude`, don't count toward a group's weight:

```python
rs["ranking"].elect("irv", balance="model")
rs["ranking"].win_shares(["irv"], balance="model", reps=200)  # resamples within each model
```

## Approval and score ballots

```python
rs["approve"].elect("approval")
rs["scores"].elect("score")  # highest mean score
rs["scores"].elect("star")  # the top two by score go to a head-to-head runoff
rs["scores"].elect("approval", threshold=4)  # a score of 4 or more counts as approval
rs["scores"].elect_all(threshold=4)
rs["scores"].mean_scores()  # mean score per option, with intervals
```

The ranked rules count score ballots as rankings: a higher score ranks higher, and equal scores tie. A tie for first place splits that ballot's first-choice vote.

## Single-choice ballots

A single choice says whom a voter wants most, but not whom they want next. So a choice field supports `plurality` and `majority` only. A runoff rule raises `ep.KindError`:

```python
try:
    rs["choice"].elect("irv")
except ep.KindError as e:
    print(e)
```

For a runoff, ask for a ranking. `top_two` on a ranking gives the two-round result in one question.

## Ties

Rules never pick a winner at random. A tie gives several `winners`, and `winner` is `None`.

IRV must choose which option to eliminate when several tie for fewest votes. Its `ties` option says how:

| `ties=` | Eliminates |
|---|---|
| `"previous"` (default) | the one with fewer votes in the latest earlier round where they differ; all of them if they never differ |
| `"all"` | all of them at once |
| `"random"` | one, by a draw seeded with `seed` |

```python
out = rs["ranking"].elect("irv", ties="all")
out.notes  # each tie-break, in plain words
```

## The rules

| Rule | Winner |
|---|---|
| `plurality` | Most first choices. |
| `majority` | More than half the first choices. Otherwise no winner. |
| `top_two` | A majority in round 1. Otherwise a runoff between the top two. |
| `irv` | Instant runoff, also called ranked choice: eliminate the last option until one has a majority of the remaining votes. |
| `borda` | Most points. A ballot gives an option one point per option ranked below it, and half a point per option tied with it. |
| `condorcet` | Beats every other option head to head. There may be none. |
| `copeland` | Most head-to-head wins. A tie counts a half. |
| `schulze` | Strongest beatpath. Picks the Condorcet winner when there is one. |
| `approval` | Most approvals. |
| `score` | Highest mean score. |
| `star` | The two highest mean scores go to a runoff. The finalist scored higher on more ballots wins. |

`"ranked_choice"` and `"instant_runoff"` also name `irv`.

## Count your own ballots

The rules work on any ballots. Build a `Profile`, then count it:

```python
from epluribus import voting

p = voting.Profile.from_ballots(
    "ranking",
    ["A", "B", "C"],
    [["A", "B", "C"], ["B", "C", "A"], ["C", "A", "B"]],
)
voting.condorcet(p).winners  # () : a Condorcet cycle
voting.pairwise(p).cycles()  # [('A', 'B', 'C')]
voting.elect_all(p)
```

A rule is a function from a profile to an `Outcome`, so you can pass your own:

```python
def plurality_loser(p: voting.Profile) -> voting.Outcome:
    tally, _ = p.first_preferences()
    low = min(tally.values())
    return voting.Outcome(
        "plurality_loser", tuple(o for o, n in tally.items() if n == low), tally, "votes"
    )


rs["ranking"].elect(plurality_loser)
```

## Not yet

Multi-winner and proportional rules, such as STV and D'Hondt, are not included.
