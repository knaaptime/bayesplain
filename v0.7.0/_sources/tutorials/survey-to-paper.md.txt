---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
kernelspec:
  display_name: Python 3
  name: python3
---

# From a weighted survey to a results table

In this lesson you will take a household survey with weights, estimate a
share for the whole city and for each district, compare two groups, and end
with a table of results, a methods paragraph, and a bibliography. It takes
about twenty minutes.

## The survey

A city surveyed 1,200 households in four districts. Renters were sampled at
twice the rate of owners, so each case carries a weight that undoes that:

```{code-cell} ipython3
import numpy as np
import pandas as pd

import bayesplain as bp

bp.set_seed(12345)

rng = np.random.default_rng(2027)
n = 1200
renter = rng.random(n) < 0.5
district = rng.choice(["North", "South", "East", "West"], n, p=[0.3, 0.3, 0.2, 0.2])
burden = {"North": 0.30, "South": 0.45, "East": 0.38, "West": 0.25}
survey = pd.DataFrame(
    {
        "district": district,
        "renter": renter,
        "burdened": rng.random(n)
        < np.array([burden[d] for d in district]) + np.where(renter, 0.12, -0.12),
        "commute": rng.normal(np.where(renter, 28, 34), 10).round(1),
        "weight": np.where(renter, 0.6, 1.4),
    }
)
survey.head()
```

## A share for the whole city

```{code-cell} ipython3
city = bp.estimate_proportion("burdened", weights="weight", data=survey)
city.summary()
```

The summary's `Observations` and `Effective n` show the 1,200 households and
what they are worth once weighted. The test beside the posterior uses the same effective size.

## A share for each district

```{code-cell} ipython3
districts = bp.compare_proportions("burdened", by="district", weights="weight", data=survey)
districts.groups()
```

## Two groups compared

```{code-cell} ipython3
commute = bp.compare_means("commute", by="renter", weights="weight", data=survey)
commute.summary()
```

## A table of results

Every result turns into a row with `to_frame()`, so a table for the paper is
a concatenation:

```{code-cell} ipython3
table = pd.concat([city.to_frame(), commute.to_frame()], ignore_index=True)
table[["quantity", "point_median", "interval_low", "interval_high", "n", "n_effective", "p_value"]]
```

## The methods paragraph and the bibliography

```{code-cell} ipython3
city.report()
```

```{code-cell} ipython3
commute.cite()
```

You have estimated a weighted share, broken it out by district, compared two
groups, and assembled the table, the paragraph, and the citations a paper
needs. {doc}`../how-to/analyze-weighted-survey-data` says what the weights do
and do not cover.
