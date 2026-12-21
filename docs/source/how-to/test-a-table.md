---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
kernelspec:
  display_name: Python 3
  name: python3
---

# How to tell whether two categorical variables are related

```{code-cell} ipython3
import bayesplain as bp

crashes = bp.datasets.load_collisions()
```

## From one row per case

Name the outcome, and with `by=` the groups that become the rows:

```{code-cell} ipython3
res = bp.contingency("severity", by="road_surface", data=crashes)
print(res.summary())
```

The headline is Cramér's *V*, the strength of the association, from 0 for
none to 1. Its interval is what a chi-square test cannot give you.

## From a table you already have

A pandas crosstab works directly, labels included:

```{code-cell} ipython3
import pandas as pd

table = pd.crosstab(crashes.county, crashes.hit_and_run)
bp.contingency(table).sentence()
```

A 2×2 table reports the log odds ratio, where zero means no association. Its
effect sizes include the odds ratio itself:

```{code-cell} ipython3
print(bp.contingency(table).effect_size())
```

## How strong is strong enough

Cramér's *V* cannot be negative, so the probability it is above zero is always
one. The reported probability is measured against a bar instead, 0.1 by
default. Set one that matters for your decision:

```{code-cell} ipython3
bp.contingency("severity", by="road_surface", data=crashes, threshold=0.05).probability(">")
```

## Matching the Bayes factor to the study design

The Bayes factor depends on what the design fixed in advance. The default,
`scheme="independent_multinomial"`, fits a sample of a fixed size from each
row group. Use `"joint_multinomial"` when only the total was fixed, and
`"poisson"` when nothing was. The estimate is the same under all three; only
the Bayes factor changes. Its prior is `bf_prior=`, a Dirichlet concentration
that defaults to 1 and reaches nothing but the Bayes factor.

```{code-cell} ipython3
for scheme in ("poisson", "joint_multinomial", "independent_multinomial"):
    print(scheme, bp.contingency(table, scheme=scheme).bayes_factor().bf10)
```

## One variable against expected shares

To ask whether a single categorical variable splits the way you expected,
use `categories()`:

```{code-cell} ipython3
res = bp.categories("road_surface", data=crashes, expected={
    "dry": 0.88, "wet": 0.10, "slippery": 0.01, "snowy or icy": 0.01,
})
print(res.shares())
```
