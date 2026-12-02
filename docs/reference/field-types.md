# Field types

epluribus reads each field's type in your schema and decides its **kind**. The kind decides which summaries apply.

| You write | Kind | Summaries |
|---|---|---|
| `Literal["a", "b"]`, `Enum` | categorical | `freq`, `counts`, `mode`, `entropy` |
| `Literal[1, 2, 3]`, `IntEnum`, `int` with both bounds (at most 21 levels), `Annotated[..., ep.Ordinal()]` | ordinal | the categorical ones, plus `mean`, `median`, `quantiles`, `std` |
| `bool` | boolean | `rate`, `freq`, `counts`, `mean` |
| `float`, `int` without both bounds | numeric | `mean`, `median`, `std`, `quantiles`, `mode` |
| `list[Literal[...]]`, `list[Enum]` | multi-select | `freq` (share selecting each option), `counts`, `mean_selected`; an approval ballot |
| `Annotated[list[Literal[...]], ep.Ranking()]` | ranking | `first_choices`, `pairwise`; a ranked ballot |
| `Annotated[Model, ep.Scores()]`, one number per option | scores | `mean_scores`; a score ballot |
| `str`, and anything else | text | `sample`, `values` |
| `X \| None` | the kind of `X` | `None` counts as missing |

Every field also has `values()`, `n`, `missing`, `array()`, `summary()` and `sample()`. Boolean, ordinal, numeric, categorical, multi-select and ranking fields also support `diff()`. For a ranking, it compares first-choice shares.

Categorical, ordinal, boolean, multi-select, ranking and score fields are also ballots. They support `elect`, `elect_all` and `win_shares`. Which voting rules apply depends on the kind; see [Voting](../guides/voting.md).

A summary that doesn't fit raises `ep.KindError`, for example `mean()` on a categorical field.

## Ordinal levels

For an ordinal field with text levels, such as `Literal["low", "medium", "high"]` with `ep.Ordinal()`, `mean` and `median` use ranks: 0, 1, 2 in declared order. Give a different order with `ep.Ordinal(levels=("low", "medium", "high"))`.

An `int` with both bounds is ordinal when it has at most 21 levels, as in `Field(ge=1, le=5)`. A wider range, such as `Field(ge=0, le=100)`, is numeric unless you mark it `ep.Ordinal()`.

## Markers

Add a marker with `Annotated` to override the inferred kind:

```python
from typing import Annotated, Literal
from pydantic import BaseModel, Field
import epluribus as ep


class Answer(BaseModel):
    urgency: Annotated[Literal["low", "medium", "high"], ep.Ordinal()]
    priority: Annotated[Literal[1, 2, 3], ep.Categorical()]  # numbers, but unordered
    score: Annotated[int, Field(ge=1, le=5), ep.Numeric()]  # bounded, but continuous
    code: Annotated[Literal["A1", "B2"], ep.Text()]  # never summarized


ep.schema_specs(Answer)
```

`ep.schema_specs(schema)` shows what epluribus inferred for each field.

## Rankings

`ep.Ranking()` marks a list of options as a ranking, most preferred first:

```python
class Ranked(BaseModel):
    order: Annotated[list[Literal["a", "b", "c"]], ep.Ranking()]  # may rank only some
    full: Annotated[list[Literal["a", "b", "c"]], ep.Ranking(complete=True)]  # must rank all
```

A ranking that lists an option twice, or a complete ranking that leaves one out, fails validation. The call becomes an `invalid_output` record. The schema sent to the model states the rule in the field's description. If you give the field a description of your own, yours replaces it, so say the rule there too.

## Scores

`ep.Scores()` marks a nested model as a score ballot. The model's fields are the options. Each must be an `int` or `float` with the same bounds:

```python
class Stars(BaseModel):
    a: int = Field(ge=0, le=5)
    b: int = Field(ge=0, le=5)


class Scored(BaseModel):
    stars: Annotated[Stars, ep.Scores()]


ep.schema_specs(Scored)
```

## Field names

Avoid answer fields named `model` or `variant`: epluribus uses those names for coords. If you need one, `Task` warns you, and `"coords.model"` still reaches the coord.
