---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
kernelspec:
  display_name: Python 3
  name: python3
---

# How to plan a sample size

The question to plan around is not "how often would I detect an effect of a
size I had to guess at" but "how precisely will I know the answer". Give the
width of interval you need and a rough expectation.

```{code-cell} ipython3
import bayesplain as bp

bp.set_seed(12345)
```

## A share

To know an eviction-filing rate expected near 15% to within ten percentage
points, end to end:

```{code-cell} ipython3
bp.precision_planning_proportion(target_width=0.10, expected_rate=0.15).summary()
```

## An average

To know an average commute to within four minutes when commutes vary by about
twelve:

```{code-cell} ipython3
bp.precision_planning_mean(target_width=4, sd=12, unit="minutes").summary()
```

## A difference between two groups

```{code-cell} ipython3
bp.precision_planning_mean(target_width=4, sd=12, groups=2, unit="minutes").summary()
```

The figure is per group.

## With a prior

An informative prior can lower the number, but only when it agrees with the
rate you expect. One centered elsewhere raises it:

```{code-cell} ipython3
plans = [
    bp.precision_planning_proportion(0.10, expected_rate=0.15, prior=prior)
    for prior in ("uninformed", bp.priors.from_previous_study(15, 100), "skeptical")
]
{plan.prior.label: plan.required_n for plan in plans}
```
