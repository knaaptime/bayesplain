---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
kernelspec:
  display_name: Python 3
  name: python3
---

# How to compare two rates

A rate here is either a share of cases, such as the share of collisions
involving a pedestrian, or a count of events over some exposure, such as
deaths per thousand collisions. The two need different functions.

```{code-cell} ipython3
import bayesplain as bp

bp.set_seed(12345)

crashes = bp.datasets.load_collisions()
```

## A share, from one row per case

Pass the yes/no column, the column naming the groups, and the data frame:

```{code-cell} ipython3
res = bp.compare_proportions("pedestrian", by="county", data=crashes)
res.summary()
```

Groups are taken in sorted order of their labels, and the difference is the
second minus the first.

## A share, from counts

When all you have is counts, pass the successes and the totals:

```{code-cell} ipython3
res = bp.compare_proportions([34, 51], [220, 240], labels=["District A", "District B"])
res.summary()
```

## A risk ratio or an odds ratio instead of a difference

```{code-cell} ipython3
bp.compare_proportions([34, 51], [220, 240], estimand="risk_ratio").summary()
```

To see all three at once, each with an interval:

```{code-cell} ipython3
res.effect_size()
```

## Events over an exposure

Use `compare_rates` when the groups were watched for different amounts of
time, distance, or population. Here each row is one collision, so the
exposure is the number of collisions; to report deaths per thousand, give the
exposure in thousands:

```{code-cell} ipython3
crashes["thousands"] = 1 / 1000
res = bp.compare_rates(
    "killed", exposure="thousands", by="county", data=crashes,
    unit="per 1,000 collisions",
)
res.summary()
```

With counts already in hand, pass two event counts and two exposures:
`bp.compare_rates([31, 9], [4, 2], labels=["before", "after"])`.

## One rate against a benchmark

```{code-cell} ipython3
bp.estimate_proportion("pedestrian", data=crashes, threshold=0.05).summary()
```

```{code-cell} ipython3
bp.estimate_rate(14, exposure=4, threshold=2.0, unit="per year").summary()
```

`estimate_rate()` requires `threshold=`, because a rate has no neutral default the
way a share has 50%.
