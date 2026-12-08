# bayesplain

**Bayesian answers to the questions frequentist tests are usually asked.**

`bayesplain` gives the Bayesian version of the analyses an introductory
statistics course is built around — proportions, rates, means, contingency
tables, goodness of fit, correlation, a line with one predictor, comparisons
of several groups, and published estimates with margins of error — and prints
the conventional test beside every result. It is written for two readers at
once: a student learning what each number means, and an analyst who needs the
numbers in a paper.

It fills a gap. [`pingouin`](https://pingouin-stats.org) reports Bayes factors
for *t*-tests, correlations, and binomial tests, but no posteriors;
[`PyMC`](https://www.pymc.io) and [`Bambi`](https://bambinos.github.io/bambi/)
fit general models with a sampler. Nothing covered the middle: posterior
estimates for tables, proportions, rates, and group comparisons, with one
interface, from a data frame, in output written to be explained and to be
reported.

```python
import bayesplain as bp

crashes = bp.datasets.load_collisions()
res = bp.compare_proportions("alcohol_involved", by="county", data=crashes)
print(res.summary())     # the posterior, then the conventional test
res.sentence()           # one sentence for a memo
res.report()             # a paragraph for a paper
res.to_frame()           # one row for a table
```

## Three commitments

**Estimates first, Bayes factors second.** The headline is a posterior, a
credible interval, and the probability of clearing a threshold you name. The
Bayes factor is a method call; {doc}`explanation/estimates-first` says why.

**Every result carries its frequentist twin.** The chi-square, the *t*, the
p-value, and the confidence interval are computed and printed beside the
posterior, each with a plain statement of what it does and does not claim.

**No sampler.** numpy and scipy only, with matplotlib and pandas optional.
Everything is a conjugate posterior, a closed-form Bayes factor, or an
integral over a small fixed grid. It installs in seconds and never prints a
convergence warning. Questions that need a sampler go to Bambi.

## How these pages are organized

- **Tutorials** are lessons: start here if you are new.
- **How-to guides** each do one task, for when you know what you need.
- **Explanation** says why the package works the way it does.
- **Reference** describes every function and every output.
- **Validation** shows the evidence that the numbers are right.

```{toctree}
:maxdepth: 1
:caption: Getting started

installation
tutorials/first-analysis
tutorials/table-to-memo
```

```{toctree}
:maxdepth: 1
:caption: How-to guides

how-to/compare-two-rates
how-to/compare-two-averages
how-to/compare-several-groups
how-to/test-a-table
how-to/compare-acs-estimates
how-to/state-a-prior
how-to/plan-a-sample-size
how-to/forecast
how-to/report-a-result
how-to/move-to-bambi
```

```{toctree}
:maxdepth: 1
:caption: Explanation

explanation/estimates-first
explanation/frequentist-twins
explanation/priors
explanation/pooling
explanation/scope
explanation/teaching
```

```{toctree}
:maxdepth: 1
:caption: Reference

reference/choosing
api
reference/output
reference/datasets
reference/references
```

```{toctree}
:maxdepth: 1
:caption: Validation

validation
```
