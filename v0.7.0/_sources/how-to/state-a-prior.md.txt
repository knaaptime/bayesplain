---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
kernelspec:
  display_name: Python 3
  name: python3
---

# How to state a prior

Every analysis takes `prior=`. What it accepts depends on what is being
estimated; {doc}`../explanation/priors` explains the choices.

```{code-cell} ipython3
import bayesplain as bp

bp.set_seed(12345)
```

## A named preset

```{code-cell} ipython3
bp.priors.describe()
```

```{code-cell} ipython3
bp.estimate_proportion(34, 220, prior="skeptical").prior.label
```

## Your own numbers for a rate

Give a share's prior as `(a, b)`, read as prior successes and failures:

```{code-cell} ipython3
bp.estimate_proportion(34, 220, prior=(2, 18)).prior.label
```

## An earlier study

An earlier study counts for exactly as many cases as it had:

```{code-cell} ipython3
earlier = bp.priors.from_previous_study(successes=12, n=80)
bp.estimate_proportion(34, 220, prior=earlier).summary()
```

For a rate of events, use an earlier period:

```{code-cell} ipython3
last_year = bp.priors.from_previous_period(events=30, exposure=5)
bp.estimate_rate(14, exposure=4, threshold=6.0, prior=last_year).summary()
```

## A prior on an average, a difference, or a slope

Give a `(mean, sd)` pair in the units of the data. A regional survey put the
average commute near 30 minutes, give or take 3:

```{code-cell} ipython3
import numpy as np

commutes = np.array([28, 35, 42, 31, 25, 38, 45, 33, 29, 40.0])
bp.estimate_mean(commutes, prior=(30, 3), unit="minutes").summary()
```

On a difference, a prior centered on zero says how large a difference you
would have found surprising:

```{code-cell} ipython3
rng = np.random.default_rng(0)
before, after = rng.normal(40, 8, 15), rng.normal(36, 8, 15)
bp.compare_means(before, after, prior=(0, 5), unit="minutes").summary()
```

With `log=True` the pair is on the log scale: `(0, 0.2)` says ratios beyond
about 0.67 or 1.5 were unlikely.

## The Bayes factor's prior

For averages, differences, and slopes the Bayes factor has its own prior,
`bf_prior=`, a Cauchy on standardized effect size:

```{code-cell} ipython3
bp.compare_means(before, after, bf_prior="generous").bayes_factor()
```

The last of its notes names the prior that produced it:

```{code-cell} ipython3
bp.compare_means(before, after, bf_prior="generous").bayes_factor().attrs["notes"][-1]
```

## Check how much it mattered

```{code-cell} ipython3
bp.compare_means(before, after, unit="minutes").sensitivity()
```

To try priors of your own, pass them: `.sensitivity(priors=[(0, 2), (0, 5)])`.
