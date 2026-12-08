---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
kernelspec:
  display_name: Python 3
  name: python3
---

# How to compare ACS estimates

American Community Survey tables publish each estimate with a margin of
error. `compare_estimates` takes the two columns as they come.

The figures below are illustrative, not real tracts.

```{code-cell} ipython3
import pandas as pd
import bayesplain as bp

acs = pd.DataFrame({
    "tract": ["Tract 1", "Tract 2", "Tract 3", "Tract 4", "Tract 5"],
    "median_income": [61_250, 74_900, 58_000, 90_000, 66_000],
    "median_income_moe": [8_420, 9_130, 4_000, 20_000, 7_000],
})
```

## Two estimates

```{code-cell} ipython3
two = bp.compare_estimates(
    "median_income", moe="median_income_moe", labels="tract",
    data=acs.iloc[:2], unit="dollars",
)
print(two.summary())
```

The frequentist half is the z-test the Census Bureau's guidance prescribes
for comparing two ACS estimates.

## Many estimates

```{code-cell} ipython3
many = bp.compare_estimates(
    "median_income", moe="median_income_moe", labels="tract",
    data=acs, unit="dollars", pool=True,
)
print(many.groups())
```

With `pool=True`, estimates with wide margins, like Tract 4's, are pulled
furthest toward the others. Pairs come from `.pairwise()`, with the
uncorrected z-test p-value beside each.

## Margins at another level

The ACS publishes 90% margins, which is the default. For a source that
publishes 95% margins, say so:

```{code-cell} ipython3
bp.compare_estimates([12.1, 14.3], moe=[1.5, 1.8], level=0.95).interval()
```

## Ratios and percent change

```{code-cell} ipython3
print(two.effect_size())
```

## What this does not handle

Each estimate is treated as independent of the others. Estimates for a tract
and the county containing it, or for one place in overlapping five-year
periods, are positively correlated, and ignoring that makes the interval on
their difference too wide. Medians near the ACS top code, and estimates built
from very small counts, are poorly described by an estimate and a margin.
Margins published as negative codes, such as -555555555 for a value
controlled to an exact total, are refused with a message saying so.
