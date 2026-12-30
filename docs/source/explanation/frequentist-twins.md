---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
kernelspec:
  display_name: Python 3
  name: python3
---

# The frequentist twin

No result in this package appears without the conventional test that would
ordinarily have been run on the same data. The point is not even-handedness for
its own sake: a reader, and a referee, can see what the conventional test says
about the same data, and where the posterior says more.

| Analysis | Counterpart it prints |
| --- | --- |
| `estimate_proportion` | exact binomial test, Wilson score interval |
| `compare_proportions` | two-proportion *z* / chi-square, with a Wald interval on a difference or a log-scale interval on a ratio; chi-square test of equal proportions for three or more groups |
| `estimate_rate` | exact Poisson test, exact (Garwood) interval |
| `compare_rates` | exact conditional test for two Poisson rates |
| `compare_shares` | Pearson chi-square test of independence |
| `estimate_shares` | chi-square goodness-of-fit test |
| `estimate_mean` | one-sample *t*-test (on the log scale with `log=True`) |
| `compare_means` | Welch's *t*-test (or pooled Student's, or paired) |
| `estimate_correlation` | Pearson *r*, Fisher-*z* interval |
| `estimate_regression` | *t*-test on the least-squares slope |
| `compare_means` | one-way ANOVA |

## They usually agree on the numbers

```{code-cell} ipython3
import numpy as np
import bayesplain as bp

bp.set_seed(12345)

rng = np.random.default_rng(0)
x = rng.normal(50, 12, 40)

res = bp.estimate_mean(x)
{"credible": np.round(res.interval(method="eti"), 6), "confidence": np.round(res.frequentist.interval, 6)}
```

Identical to six decimal places, and not by luck: under the reference prior the
posterior for a mean is exactly the *t* distribution the confidence interval is
built from. The arithmetic is the same. What differs is the sentence you are
allowed to say afterwards.

```{code-cell} ipython3
bp.teach.translate(res)
```

## And sometimes they seem not to

```{code-cell} ipython3
res = bp.compare_proportions(
    [34, 51], [220, 240], labels=["District A", "District B"]
)
res.explain()
```

"Not significant" and "94% probability District B is higher" are both correct
statements about this data. They are answers to different questions. The test
asks how surprising the data would be in a world where the rates match; the
posterior asks how plausible each difference is given the data in hand. Only
the second is an input to a decision.

## What each one claims, in words

Every twin can state its own case:

```{code-cell} ipython3
twin = res.frequentist
twin.claims()
```

```{code-cell} ipython3
twin.disclaims()
```

```{code-cell} ipython3
twin.interval_claims()
```

That last one is the confidence-interval hook. Most people — including plenty
of published researchers — read a 95% CI as "95% chance the true value is in
here". That is wrong, and the error is durable because it is the sentence
people actually want to say. A credible interval is what finally lets them say
it correctly.

## Using the twins on their own

They are ordinary functions, usable without any Bayesian machinery:

```{code-cell} ipython3
from bayesplain import frequentist as fq

fq.two_proportions([34, 51], [220, 240])
```

```{code-cell} ipython3
rng = np.random.default_rng(1)
groups = [rng.normal(m, 3, 40) for m in (10, 12, 11)]
fq.one_way_anova(groups)
```

## Where the Bayesian version genuinely does more

Two places.

**Effect size with uncertainty.** A chi-square test gives you a statistic and a
p-value; ask how *strong* the association is and it offers a point estimate with
nothing attached. Drawing from the Dirichlet posterior gives that quantity a
full distribution.

```{code-cell} ipython3
import pandas as pd

parcels = bp.datasets.load_parcels()
table = pd.crosstab(parcels.construction, parcels.condition)

res = bp.compare_shares(table)
res.effect_size()
```

The chi-square test's own estimate of *V* is a single number with nothing
attached:

```{code-cell} ipython3
res.frequentist.estimate
```

**Sparse tables.** The chi-square approximation needs roughly five expected
cases per cell and misbehaves below that. The posterior does not degrade; it
simply widens, which is the honest response to thin data.

```{code-cell} ipython3
sparse = bp.compare_shares([[1, 20], [3, 18]])
sparse.notes
```
