---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
kernelspec:
  display_name: Python 3
  name: python3
---

# Why pooling works

Rank several groups by their averages and the smallest groups crowd the top
and the bottom of the list. They are not more extreme; they are noisier. A
group of six observations has room to land far from its true value, and a
group of six hundred does not. The ranking rewards that noise.

```{code-cell} ipython3
import numpy as np
import pandas as pd

import bayesplain as bp

bp.set_seed(12345)

true = {"North": 11.0, "South": 14.5, "East": 11.5, "West": 12.0, "Pilot": 12.5}
sizes = {"North": 52, "South": 47, "East": 61, "West": 44, "Pilot": 6}
rng = np.random.default_rng(30)
sites = {k: rng.normal(true[k], 4.0 if k == "Pilot" else 3.0, sizes[k]) for k in true}

raw = bp.compare_groups(sites, unit="days")
pooled = bp.compare_groups(sites, unit="days", pool=True)
pd.DataFrame(
    {
        "n": sizes,
        "true average": true,
        "unpooled": {k: np.median(raw.group_draws[k]) for k in sites},
        "pooled": {k: np.median(pooled.group_draws[k]) for k in sites},
    }
).round(2)
```

The columns are each site's size, its true average, its unpooled estimate, and
its pooled one. The pilot site, on six observations, looks highest before
pooling. Its true average is well below South's, and after pooling South
leads, as it should.

## What pooling does

Pooling treats the groups as members of a population: districts like these,
sites like these. Each group's average is evidence about that group and also
about how different such groups tend to be. If the groups turn out to be
alike, each estimate is pulled toward the overall average, and the noisier
the estimate, the further it is pulled. If they turn out to differ a great
deal, almost nothing is pulled at all.

How alike the groups are is not known in advance and is learned from the
data, with uncertainty. A shortcut would estimate that spread once and treat
it as known. With a handful of similar groups the estimate is often exactly
zero, which collapses every group onto one value with an interval of no width
at all. `bayesplain` instead weighs every plausible spread on a fine grid and
averages over them, so the uncertainty about the spread is carried into every
interval. No sampler is involved, and the intervals cover the truth at close
to their stated rate; {doc}`../validation` has the checks.

## Why pooled estimates need no correction for multiple comparisons

A table of fifteen pairwise differences invites one move above all: find the
biggest and report it. Among groups that are truly alike, the biggest
unpooled gap overstates the real one, and with six identical groups one or
more of the fifteen intervals excludes zero about a third of the time. The
conventional remedy widens every interval until that rate is acceptable,
which discards information about every pair to protect against the selection
of one.

Pooling attacks the cause instead. When the groups are alike, it pulls their
differences toward zero, so the largest gap is no longer inflated, and the
same six identical groups produce a misleading interval about one time in
twenty-five. That is why the pooled `.pairwise()` table can be read without a
correction and the unpooled one says to rerun with `pool=True`
(Gelman, Hill, and Yajima, 2012).

## When not to pool

Pool whenever the groups are members of some population you would generalize
to, and whenever you will rank them or pick pairs out of a table. Do not pool
groups that are not comparable, such as a treatment and a control that differ
by design, or when the purpose is to report each group exactly as its own data
describe it.
