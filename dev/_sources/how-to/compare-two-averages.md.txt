---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
kernelspec:
  display_name: Python 3
  name: python3
---

# How to compare two averages

```{code-cell} ipython3
import numpy as np
import bayesplain as bp

bp.set_seed(12345)

parcels = bp.datasets.load_parcels()
```

## From one row per case

```{code-cell} ipython3
res = bp.compare_means("assessed_value", by="rowhouse", data=parcels, unit="dollars")
res.summary()
```

The two groups may have different spreads; that is the default, and Welch's
*t*-test is printed beside it. Pass `equal_var=True` only if you have a reason
to believe the spreads are the same.

## Skewed values: compare typical values as a ratio

Prices and incomes are dragged around by a few large values. Work on the log
scale and the answer comes back as a ratio of typical (geometric-mean) values:

```{code-cell} ipython3
bp.compare_means("assessed_value", by="rowhouse", data=parcels, log=True).summary()
```

## Two measurements on the same units

Before and after, this year and last: pass the two columns side by side with
`paired=True`. The summary says how much pairing narrowed the interval.

```{code-cell} ipython3
before = np.array([41, 55, 38, 62, 47, 51, 36, 58, 44, 49, 53, 40.0])
after = before - np.array([3, 2, 4, 1, 3, 2, 5, 2, 3, 4, 2, 3.0])
res = bp.compare_means(before, after, paired=True, unit="seconds")
res.notes[0]
```

## One average against a benchmark

```{code-cell} ipython3
commutes = np.array([28, 35, 42, 31, 25, 38, 45, 33, 29, 40.0])
bp.estimate_mean(commutes, threshold=30, unit="minutes").summary()
```

## A standardized effect size

```{code-cell} ipython3
bp.compare_means("assessed_value", by="rowhouse", data=parcels).effect_size()
```
