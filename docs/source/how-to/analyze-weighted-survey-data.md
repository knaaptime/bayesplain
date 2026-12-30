---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
kernelspec:
  display_name: Python 3
  name: python3
---

# How to analyze weighted survey data

Pass the weight column with `weights=`. Every analysis that reads cases one by
one accepts it: `estimate_proportion`, `compare_proportions`, `estimate_mean`,
`compare_means`, `compare_groups`, `compare_shares`, and `estimate_shares`.

## A survey that oversampled renters

Here is a survey of 600 households in which renters, a third of the
population, make up half the sample, so each carries a smaller weight:

```{code-cell} ipython3
import numpy as np
import pandas as pd

import bayesplain as bp

bp.set_seed(12345)

rng = np.random.default_rng(1)
renter = np.r_[np.ones(300, bool), np.zeros(300, bool)]
survey = pd.DataFrame(
    {
        "renter": renter,
        "burdened": rng.random(600) < np.where(renter, 0.48, 0.22),
        "commute": rng.normal(np.where(renter, 27, 33), 9),
        "weight": np.where(renter, (1 / 3) / 300, (2 / 3) / 300) * 600,
    }
)
```

## Estimate a share

```{code-cell} ipython3
res = bp.estimate_proportion("burdened", weights="weight", data=survey)
res.summary()
```

The summary's `Observations` gives the 600 cases and `Effective n` what they
are worth after weighting: Kish's effective sample size, which sets the width of the interval. The test
beside the posterior is computed at the same effective size. Leaving the
weights out would report the sample's share, pulled toward renters:

```{code-cell} ipython3
round(bp.estimate_proportion("burdened", data=survey).point(), 3), round(res.point(), 3)
```

## Compare groups

Comparisons take `by=` as usual; each group gets its own effective size.

```{code-cell} ipython3
bp.compare_means("commute", by="renter", weights="weight", data=survey).summary()
```

Within each group here every case carries the same weight, so each group keeps
its full size; the weights matter when a group's own cases are weighted
unequally, and when groups are pooled into one estimate, as for the share
above.

## Know what the weights do not cover

Weights carry the precision lost to unequal weighting and nothing more. If the
survey sampled clusters, such as blocks or schools, the intervals are too
narrow; if it sampled within strata, they are somewhat too wide.
{doc}`../explanation/weights` says why, and {doc}`../validation` measures it.
