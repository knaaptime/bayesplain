---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
kernelspec:
  display_name: Python 3
  name: python3
---

# How to report a result in a paper

A reader needs the quantity, the model and its prior, the estimate with its
interval, the Bayes factor and what it implies for the hypotheses, whether the
prior mattered, whether the model fits the data, and the software and seed
that computed it. `bayesplain` produces each of them, the items the Bayesian
analysis reporting guidelines of {cite:t}`kruschke2021` ask of a report.

```{code-cell} ipython3
import bayesplain as bp

bp.set_seed(12345)

crashes = bp.datasets.load_collisions()
res = bp.compare_proportions("alcohol_involved", by="county", data=crashes)
```

## The paragraph

```{code-cell} ipython3
res.report()
```

Edit it rather than pasting it unread. It gets every number and every
assumption right; it is not written for your paper. It reports the Bayes
factor with its prior, as a paper reports R² or a *p*-value;
`res.report(bayes_factor=False)` leaves it out.

## The Bayes factor and the hypotheses

A Bayes factor converts the prior odds of the two hypotheses into their
posterior odds, so on its own it assumes they were equally likely beforehand.
`.model_probabilities()` gives the posterior probability of each over a range
of prior probabilities, and, in its notes, the least prior probability of each
that a decision at 0.95 requires:

```{code-cell} ipython3
probabilities = res.model_probabilities()
probabilities
```

```{code-cell} ipython3
probabilities.attrs["notes"]
```

Here a reader would need to have been almost certain of no difference
beforehand to remain unconvinced: H1 reaches 0.95 from any prior probability
above 0.002.

## The prior's influence

State the prior you used and how much it mattered. The sensitivity table
varies the prior on each rate, and then the Bayes factor's own prior,
`bf_prior=`, which moves the Bayes factor and leaves the interval where it
was. One sentence for each is enough:

```{code-cell} ipython3
res.sensitivity()
```

> The estimate was robust to the prior: across four priors from Beta(0.5, 0.5)
> to Beta(10, 10), the ends of the 95% interval for the difference moved by
> at most 0.3 percentage points. Across its own four priors, from Normal(0,
> 0.5) to Normal(0, 2) on the log odds ratio, the Bayes factor ran from 5,600
> to 16,900.

`rope=` adds each row's verdict, so a decision can be reported with whether
it survives the priors:

```{code-cell} ipython3
res.sensitivity(rope=(-0.01, 0.01))["verdict"]
```

## Whether the model fits

A model can give a precise answer to the wrong question. `.predictive_check()`
draws data sets from the posterior and compares them with the data: if the
model is right, the data should look like one more of them
{cite:p}`gelman1996`. A proportion's
model reproduces its counts by construction, so the check is for analyses that
see individual observations: averages, a line, and counts per period.

```{code-cell} ipython3
tracts = bp.datasets.load_tracts()
income = bp.estimate_mean("median_income", data=tracts)
income.predictive_check()
```

A normal model for tract incomes replicates data with negative incomes and no
skew; the observed minimum, maximum, and skewness lie outside what it
produces.
The picture says the same:

```{code-cell} ipython3
income.plot("predictive_check");
```

On the log scale the skew is reproduced, and what remains is the tails:
the ACS top-codes median income at $250,001, so the largest tract income is
smaller than a lognormal model expects.

```{code-cell} ipython3
logged = bp.estimate_mean("median_income", data=tracts, log=True, threshold=60_000)
logged.predictive_check().attrs["notes"]
```

## Every posterior at once

`.plot_posterior()` draws each posterior the result holds, one panel each, as
ArviZ's `plot_posterior` does: the difference, each group's own rate, and each
effect size, with the median and the interval's limits, and on the first panel
the share on each side of the threshold and inside a ROPE.

```{code-cell} ipython3
res.plot_posterior(rope=(-0.01, 0.01));
```

## Effect sizes

```{code-cell} ipython3
res.effect_size()
```

## A table of several results

Every result converts to one row, so several analyses stack into a table:

```{code-cell} ipython3
import pandas as pd

outcomes = ["alcohol_involved", "pedestrian", "bicycle", "hit_and_run"]
rows = [
    bp.compare_proportions(o, by="county", data=crashes).to_frame().assign(outcome=o)
    for o in outcomes
]
table = pd.concat(rows, ignore_index=True)
table[["outcome", "point_median", "interval_low", "interval_high", "p_value"]]
```

## The software and the seed

Cite the version you used, and the methods behind the numbers. `.cite()`
writes both as BibTeX, with the version you have installed:

```{code-cell} ipython3
res.cite()
```

The concept DOI covers every release; each release also has its own.
{doc}`cite` saves the entries to a `.bib` file.

Every result records the seed its draws used: the summary prints it beside
the draws, `.report()` states it, and `res.seed` returns it. Set the seed in
the first lines of the script, where a reader sees it, and pin the version in
your environment; anyone who reruns the analysis then gets the same digits.
