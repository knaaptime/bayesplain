# bayesplain

**Bayesian answers to the questions frequentist tests are usually asked.**

`bayesplain` gives the Bayesian version of the analyses most applied work runs
on: proportions, rates, averages, contingency tables, goodness of fit,
correlation, a line with one predictor, comparisons of several groups, and
published estimates with margins of error. Each result leads with a posterior
estimate and its credible interval and reports the conventional test on the
same data beside it. It reads a data frame, returns tidy tables, and writes the
methods paragraph.

Each analysis is named for the question it answers rather than the test it
runs, so {doc}`reference/choosing` starts from the question. The package began
as the software for a course and still serves one; {doc}`how-to/teach-a-course`
sets it up for a class.

It fills a gap. [`pingouin`](https://pingouin-stats.org) reports Bayes factors
for *t*-tests, correlations, and binomial tests, but no posteriors;
[`PyMC`](https://www.pymc.io) and [`Bambi`](https://bambinos.github.io/bambi/)
fit general models with a sampler. Nothing covered the middle: posterior
estimates for tables, proportions, rates, and group comparisons, with one
interface, from a data frame, in output written to be explained and to be
reported.

```python
import bayesplain as bp

bp.set_seed(12345)

crashes = bp.datasets.load_collisions()
res = bp.compare_proportions("alcohol_involved", by="county", data=crashes)
res.summary()            # the posterior, then the conventional test
res.explain()            # the same numbers, each read in a sentence
res.report()             # a paragraph for a paper
res.to_frame()           # one row for a table
```

## Three commitments

**Estimates first, Bayes factors second.** The headline is a posterior, a
credible interval, and the probability of clearing a threshold you name; the
Bayes factor is reported beside it, with its prior.
{doc}`explanation/estimates-first` says why the estimate comes first.

**Every result carries its frequentist twin.** The chi-square, the *t*, the
p-value, and the confidence interval are computed and printed beside the
posterior, each with a plain statement of what it does and does not claim.

**No sampler.** numpy, scipy, and pandas, with matplotlib optional.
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
tutorials/survey-to-paper
tutorials/table-to-memo
```

```{toctree}
:maxdepth: 1
:caption: How-to guides

how-to/compare-two-rates
how-to/compare-two-averages
how-to/compare-several-groups
how-to/compare-paired-proportions
how-to/estimate-many-units
how-to/test-a-table
how-to/compare-acs-estimates
how-to/state-a-prior
how-to/plan-a-sample-size
how-to/forecast
how-to/report-a-result
how-to/cite
how-to/handle-missing-values
how-to/analyze-weighted-survey-data
how-to/move-to-bambi
how-to/teach-a-course
```

```{toctree}
:maxdepth: 1
:caption: Explanation

explanation/estimates-first
explanation/frequentist-twins
explanation/priors
explanation/pooling
explanation/weights
explanation/scope
explanation/teaching
```

```{toctree}
:maxdepth: 1
:caption: Reference

reference/choosing
api
reference/output
reference/promises
reference/datasets
reference/references
```

```{toctree}
:maxdepth: 1
:caption: Validation

validation
```
