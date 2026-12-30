---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
kernelspec:
  display_name: Python 3
  name: python3
---

# Priors, and how much they matter

Anyone should be able to state an assumption and be held to it without first
learning the shape parameters of a Beta distribution. So priors are addressed by name, with the
numbers they resolve to printed in every summary and one keystroke away for
anyone who wants them.

```{code-cell} ipython3
import bayesplain as bp

bp.set_seed(12345)

bp.priors.describe()
```

The names describe *what the assumption says*, not what family it belongs to.
None of them is neutral, and the summary output says so.

## One argument, several families

Each analysis takes `prior=`, and what it means depends on what is being
estimated.

| Analysis | Prior on | Presets |
| --- | --- | --- |
| `estimate_proportion`, `compare_proportions` | the rate, as `Beta(a, b)` | `uninformed`, `jeffreys`, `gentle`, `skeptical` |
| `compare_shares` | cell probabilities, as `Dirichlet(a)`, for the log odds ratio of a 2×2 table; Cramér's *V* learns its own | same four names |
| `estimate_mean`, `compare_means` | the average or the difference, as `Normal(mean, sd)` in the data's units | `reference` (flat, the default), or a `(mean, sd)` pair |
| `estimate_correlation` | the correlation, as a stretched beta | `concentrated`, `modest`, `uninformed`, `generous` |
| `estimate_rate`, `compare_rates` | the rate, as `Gamma(shape, exposure)` | `jeffreys` (default), `uninformed` |
| `estimate_regression` | the slope, as `Normal(mean, sd)` in the data's units | same as means |
| `estimate_shares` | none: the shares' prior is learned, centered on the expected shares | none; `bf_prior=` takes the four proportion presets |

Every analysis that computes a Bayes factor also takes `bf_prior=`, the prior
under the alternative, which the Bayes factor uses and nothing else does. For
`estimate_mean`, `compare_means`, and `estimate_regression` it is a Cauchy
prior on standardized effect size with the presets `modest`, `conventional`
(the default), `uninformed`, and `generous`. For `compare_proportions` it is a
Normal prior on the log odds ratio with the same four names (standard
deviations 0.5, 1, 1.5, and 2; the default of 1 is that of JASP's A/B test
{cite:p}`gronau2021`). For `compare_shares` it is the Dirichlet concentration
of the Gunel–Dickey Bayes factor, with the four table presets and
`uninformed`, Dirichlet(1), as the default, and for `estimate_shares` the
Dirichlet concentration centered on the expected shares, since the
intervals' prior is learned from the data. For a single proportion, a rate,
two rates, and a correlation, `bf_prior=` takes the forms `prior=` takes and
defaults to `prior=`.

The rate presets carry no exposure, so neither says anything about how large a
rate is — only how much to lean when events are rare. To say something about
size, use an earlier period:
`bp.priors.from_previous_period(events=30, exposure=5)`.

The first two line up exactly rather than by analogy: for a 2×2 table of
successes and failures, concentration `a` on the columns *is* a `Beta(a, a)`
prior on each group's rate.

```{code-cell} ipython3
bp.priors.resolve_proportion("gentle"), bp.priors.resolve_table("gentle")
```

## Saying it in your own numbers

```{code-cell} ipython3
bp.estimate_proportion(34, 220, prior=(2, 5)).prior.label
```

```{code-cell} ipython3
prior = bp.priors.from_previous_study(successes=12, n=80)
prior, prior.prior_mean, prior.prior_weight
```

An earlier study is treated as data observed under a flat prior, which makes
the strength of the assumption legible: 80 prior cases are worth 80 cases, no
more.

## Watching the prior stop mattering

```{code-cell} ipython3
import pandas as pd

rows = []
for n in (20, 100, 500, 2000):
    for name in bp.priors.SENSITIVITY_LADDER:
        res = bp.estimate_proportion(int(0.3 * n), n, prior=name)
        rows.append({"n": n, "prior": name, "estimate": round(res.point(), 4)})

pd.DataFrame(rows).pivot(index="n", columns="prior", values="estimate")
```

At *n* = 20 the choice moves the answer in the second decimal place. By
*n* = 2000 the columns are indistinguishable. This is the week-3 lesson in one
table: the prior matters exactly when the data are thin, which is exactly when
you should be saying so out loud.

## Reporting it honestly

`.sensitivity()` is a first-class method rather than an advanced footnote,
because prior sensitivity is the strongest legitimate objection to canned
Bayesian analysis, and a table that varies the prior answers it with evidence
rather than argument.

```{code-cell} ipython3
res = bp.compare_proportions([34, 51], [220, 240], labels=["A", "B"])
res.sensitivity()
```

The interval barely moves under the priors on each rate, so this conclusion is
driven by the data. In those rows the Bayes factor stays put, because it does
not use the prior on the rates. It has its own, `bf_prior=`: how large a
difference to expect if there is one. The last four rows vary that one. The
interval does not move at all, and the Bayes factor falls by about a factor of
three, crossing 1 on the way: the wider the alternative, the more of its
belief it spends on differences far larger than the one observed. Both
facts are true, and reporting only the second would be misleading in one
direction while reporting only the first would be misleading in the other.

The Bayes factor gets its own prior for a reason. A prior on each rate would
also move it, but mostly through where it puts the rates. `skeptical`,
`Beta(10, 10)`, centers both rates on 50%; applied to two rates near 10%, it
disagrees with the data about their level, and a Bayes factor built on it
falls a thousandfold for that reason alone, which says nothing about whether
the rates differ.

## The cleanest demonstration

Means split the two priors the same way. `bf_prior=` enters only the Bayes
factor. Vary it across its whole range:

```{code-cell} ipython3
import numpy as np

rng = np.random.default_rng(0)
x, y = rng.normal(0, 1, 50), rng.normal(0.4, 1, 50)

rows = []
for name in bp.priors.EFFECT_SENSITIVITY_LADDER:
    res = bp.compare_means(x, y, bf_prior=name)
    lo, hi = res.interval()
    rows.append({
        "bf_prior": name,
        "interval": f"{lo:.4f} to {hi:.4f}",
        "BF10": round(float(np.exp(res.log_bf10)), 3),
    })

pd.DataFrame(rows)
```

Identical intervals to four decimal places; a Bayes factor that moves by half
again. Locating a value is a question the data can mostly answer on its own.
Grading the evidence for one model against another cannot be separated from
what you assumed the alternative looked like.

## A prior on the estimate itself

`prior=` is the other kind: what was known about the difference before these
data, in the data's own units. A skeptical prior that puts differences beyond
about half a unit out of reach pulls the estimate in and narrows the interval,
and leaves the Bayes factor alone:

```{code-cell} ipython3
flat = bp.compare_means(x, y)
skeptical = bp.compare_means(x, y, prior=(0, 0.25))
pd.DataFrame({
    "prior": [flat.prior.label, skeptical.prior.label],
    "estimate": [round(flat.point(), 3), round(skeptical.point(), 3)],
    "interval": [
        "{:.3f} to {:.3f}".format(*flat.interval()),
        "{:.3f} to {:.3f}".format(*skeptical.interval()),
    ],
    "BF10": [round(flat.bayes_factor().bf10, 3), round(skeptical.bayes_factor().bf10, 3)],
})
```

`.sensitivity()` walks a ladder of such priors, from flat to skeptical, so the
question "how much did the assumption matter" has an answer for averages too:

```{code-cell} ipython3
flat.sensitivity()
```
