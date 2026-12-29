---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
kernelspec:
  display_name: Python 3
  name: python3
---

# How to compare a share measured twice on the same cases

When the same households, parcels, or respondents are measured twice, the two
shares are not independent samples, and comparing them as if they were throws
away what the pairing knows. Pass both measurements with `paired=True`.

## Homeownership in two waves of a panel

```{code-cell} ipython3
import numpy as np
import pandas as pd

import bayesplain as bp

bp.set_seed(12345)

rng = np.random.default_rng(8)
owner_2020 = rng.random(400) < 0.30
owner_2024 = np.where(owner_2020, rng.random(400) < 0.85, rng.random(400) < 0.12)
panel = pd.DataFrame({"owner_2020": owner_2020, "owner_2024": owner_2024})

res = bp.compare_proportions("owner_2020", "owner_2024", paired=True, data=panel)
res.summary()
```

The estimate is the change in the share, second minus first, within the same
households. The conventional test beside it is McNemar's, which like the
posterior learns about the change only from the households whose answer
changed.

## Why not compare them as two groups

The same data analyzed as two independent samples give a wider interval,
because each household's tendency to own in both years counts as noise:

```{code-cell} ipython3
both = pd.DataFrame(
    {
        "owner": np.r_[owner_2020, owner_2024],
        "year": np.r_[np.full(400, 2020), np.full(400, 2024)],
    }
)
unpaired = bp.compare_proportions("owner", by="year", data=both)
{
    "paired": round(res.interval()[1] - res.interval()[0], 3),
    "unpaired": round(unpaired.interval()[1] - unpaired.interval()[0], 3),
}
```

## The Bayes factor

`.bayes_factor()` compares "the share changed" against "it did not", using
the cases that changed. Its prior is `bf_prior=`, a Normal on the log of the
ratio of changes from no to yes to changes from yes to no:

```{code-cell} ipython3
res.bayes_factor()
```

Its notes state the two hypotheses and the prior the number depends on:

```{code-cell} ipython3
res.bayes_factor().attrs["notes"]
```
