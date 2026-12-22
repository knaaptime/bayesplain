---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
kernelspec:
  display_name: Python 3
  name: python3
---

# Why estimates come before Bayes factors

Every result leads with an estimate: a best value, a credible interval, and
the probability that the quantity clears a threshold you name. The Bayes
factor, which grades the evidence for one hypothesis against another, follows
in the summary's header with the prior it depends on. The order reflects what
each number can tell you.

## They answer different questions

An estimate locates a value: given the data, where is the difference likely
to be? A Bayes factor compares two models: how much better did "there is a
difference" predict these data than "there is exactly none"? The second
depends on what the first model said the difference would be before any data
arrived, which is its prior, and the data cannot overrule that choice the way
they overrule a prior on an estimate.

```{code-cell} ipython3
import pandas as pd

import bayesplain as bp

res = bp.compare_proportions([34, 51], [220, 240], labels=["District A", "District B"])
res.sensitivity()[["interval_low", "interval_high", "bf10"]]
```

Across the priors on each rate, the interval's ends move by about half a point
and the Bayes factor not at all, because it has a prior of its own. Vary that
one instead:

```{code-cell} ipython3
pd.DataFrame(
    [
        {
            "bf_prior": name,
            "interval_low": fit.interval()[0],
            "interval_high": fit.interval()[1],
            "bf10": fit.bayes_factor().bf10,
        }
        for name in ("modest", "conventional", "uninformed", "generous")
        for fit in [bp.compare_proportions([34, 51], [220, 240], bf_prior=name)]
    ]
).set_index("bf_prior")
```

Now the interval does not move at all, and the Bayes factor runs from 1.2 to
0.42, a factor of almost three, from slightly favoring a difference to
slightly favoring none. Both are correct, and they are correct about different
things.

## A planner's question is an estimation question

"How large is the gap, and how sure are we?" is the question a recommendation
turns on, so the estimate is the summary's table. The Bayes factor answers a
different question, whether a point hypothesis predicts the data worse than
its alternative, and the summary reports it in the header, as statsmodels
reports R² beside its coefficients.

## The two priors are separate arguments

For `estimate_mean`, `compare_means`, and `regression`, `prior=` is the prior
on the estimate itself, flat by default, and `bf_prior=` is the Cauchy prior the
Bayes factor uses. `compare_proportions` splits them the same way: `prior=` on
each rate, `bf_prior=` on the log odds ratio. Separating them makes the asymmetry above impossible to
miss: vary `bf_prior=` and the interval does not move at all, while the Bayes
factor does. {doc}`priors` works through it.

## A decision rule without a test

When the question is whether to act, name the range of values too small to
matter, a region of practical equivalence, and compare the interval with it.
`.decide(rope=(lo, hi))` reports whether the difference is practically
different, practically equivalent, or undecided. It refers to
consequences, which "reject the null" does not.
