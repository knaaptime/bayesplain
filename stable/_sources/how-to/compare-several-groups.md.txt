---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
kernelspec:
  display_name: Python 3
  name: python3
---

# How to compare several groups

```{code-cell} ipython3
import bayesplain as bp

bp.set_seed(12345)

parcels = bp.datasets.load_parcels()
```

## Averages

```{code-cell} ipython3
res = bp.compare_groups(
    "assessed_value", by="construction", data=parcels, unit="dollars", pool=True
)
res.groups()
```

Use `pool=True` whenever you will rank the groups or pick out pairs from a
table. Without it, the most extreme of several similar groups overstates how
far apart they are; {doc}`../explanation/pooling` explains why. Leave it off
only to report each group exactly as its own data describe it.

## Shares

The same, for a yes/no outcome:

```{code-cell} ipython3
crashes = bp.datasets.load_collisions()
shares = bp.compare_proportions("pedestrian", by="severity", data=crashes, pool=True)
shares.groups()
```

## Only the pairs that matter

```{code-cell} ipython3
res.pairwise(only=[("Siding", "Brick"), ("Frame", "Brick")])
```

## Which differences are big enough to act on

Give a region of practical equivalence, in the units of the data:

```{code-cell} ipython3
table = res.pairwise(only=[("Siding", "Brick"), ("Frame", "Brick")], rope=(-10_000, 10_000))
table[["difference", "interval_low", "interval_high", "rope_verdict"]]
```

## A chart

```{code-cell} ipython3
res.plot(kind="forest");
```

## What not to do

Do not run `compare_means` on every pair and correct the p-values. Pooled
estimates already allow for having looked at every pair, and there is no
single omnibus test here because the question "is there a difference
somewhere?" rarely decides anything.
