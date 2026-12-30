# bayesplain

[![Continuous Integration](https://github.com/knaaptime/bayesplain/actions/workflows/unittests.yml/badge.svg)](https://github.com/knaaptime/bayesplain/actions/workflows/unittests.yml)
[![codecov](https://codecov.io/gh/knaaptime/bayesplain/branch/main/graph/badge.svg?token=XO4SilfBEb)](https://codecov.io/gh/knaaptime/bayesplain)
[![DOI](https://zenodo.org/badge/1337661857.svg)](https://doi.org/10.5281/zenodo.22801019)

**Bayesian answers to the questions frequentist tests are usually asked.**

`bayesplain` gives the Bayesian version of the analyses most applied work runs
on: proportions, rates, averages, contingency tables, goodness of fit,
correlation, a line with one predictor, comparisons of several groups, and
published estimates with margins of error. Each result leads with a posterior
estimate and its credible interval and reports the conventional test on the
same data beside it, so a paper can give both and a reader can see where they
agree. It reads a data frame, returns tidy tables, writes the methods
paragraph, and installs with numpy, scipy, and pandas alone.

Each analysis is named for the question it answers rather than for the test it
runs: `compare_proportions`, not a chi-square; `compare_means`, not a *t*-test.
A function that estimates one quantity starts with `estimate_` and one that
compares two or more with `compare_`, and every one puts the outcome first.
It began as the software for a course that teaches statistics through
Bayesian estimation, and it still serves one: `.explain()` reads each number
of any result in a sentence.

**Documentation:** <https://knaaptime.com/bayesplain/stable/>

It exists because there is a real hole in the Python ecosystem. `pingouin`
reports Bayes factors for t-tests, correlations, and binomial tests, but no
posteriors; `PyMC` and `Bambi` own the modeling end. Nothing covers the middle:
posterior estimates for tables, proportions, rates, and group comparisons, with
one consistent interface, read from a data frame, in output written both to be
*explained* and to be reported. This fills that middle, and it is not a port of
R's `BayesFactor`: it leads with estimates, where `BayesFactor` leads with
tests.

## Three design commitments

**1. Estimation first, Bayes factors second.** The headline output is a
posterior, a credible interval, and the probability of clearing a threshold you
name. The summary reports the Bayes factor beside them, with the prior it
depends on, as statsmodels reports R² beside its coefficients.

**2. Every result carries its frequentist twin.** The chi-square statistic, the
t, the p-value, the confidence interval — computed and printed next to the
posterior, with a plain-English note on what each does and does not claim. You
cannot use this package without seeing both numbers for every analysis you run.

**3. No sampler in the dependency chain.** numpy, scipy, and pandas, with
matplotlib optional. Everything is a conjugate posterior, a closed-form Bayes
factor, or an integral over a small fixed grid. It installs in a Colab cell in
seconds, with no compiler and no convergence warnings, ever. This constraint is
also the
scope police: anything that would need MCMC is out of scope by construction, and
the docs hand you off to `Bambi` at that boundary.

## Install

```bash
pip install bayesplain          # numpy, scipy, and pandas
pip install bayesplain[plot]    # adds matplotlib
```

## The example the whole thing is built around

Two districts' eviction filing rates. The Bayesian answer is actionable; the
frequentist answer is "not significant"; both come from the same four numbers.

```python
import bayesplain as bp

bp.set_seed(12345)

res = bp.compare_proportions(
    successes=[34, 51],
    n=[220, 240],
    labels=["District A", "District B"],
)
res.summary()
```

```text
                               compare_proportions
==================================================================================
Quantity: difference in rate (District B − District A)
Units:                percentage points    Observations:                       460
Estimate:              posterior median    Interval:           95% highest-density
P(District B higher):             0.945    Draws:                          100,000
Seed:                             12345    MC error, median:                 0.015
MC error, limits:                 0.096    Prior:           uninformed, Beta(1, 1)
BF prior: conventional, Normal(0, 1) on the log odds ratio
==================================================================================
              estimate        sd     lower     upper statistic   p-value      BF10
----------------------------------------------------------------------------------
posterior         5.72      3.58     -1.23     12.86                         0.778
frequentist       5.80               -1.25     12.84     2.559    0.1096
==================================================================================
Test: two-proportion z-test (equivalently chi-square, 1 df); statistic: chi-square
      (1 df); interval: Wald.
```

The two intervals nearly coincide: the numbers agree, and only what may be said
about them differs. The test finds the gap "not significant"; the posterior puts
a 94.5% probability on District B's rate being the higher one. `res.explain()`
prints the same numbers with each one read in a sentence, what the test does
and does not claim, and why the two answers can look as if they disagree.

## What you do with a Result

Every analysis returns the same object with the same methods, so what works on
one analysis works on all of them. Every analysis also reads a data frame
directly, in one argument order:

```python
bp.compare_proportions("evicted", by="district", data=df)
bp.compare_means("rent", by="district", data=df)
bp.compare_shares("severity", by="road_surface", data=df)
bp.compare_estimates("median_income", moe="median_income_moe", labels="tract", data=acs)
```

Tables — `.pairwise()`, `.groups()`, `.sensitivity()`, `.effect_size()` — are
pandas data frames, with what to read them by in `.attrs["notes"]`.

```python
res.probability(">", 0.05)     # P(the gap exceeds 5 points)
res.interval(0.95, method="hdi") # or method="eti" to line up with a CI
res.decide(rope=(-0.02, 0.02)) # HDI + ROPE, in place of "reject the null"
res.summary().to_frame()       # the summary's table, as a data frame
res.explain()                  # each number read in a sentence
res.translate()                # what the p-value claims vs the posterior
res.sensitivity()              # the result under each prior; .attrs["notes"] says what moved
res.predict(n=100)             # forecast the next 100 cases, uncertainty included
res.plot()                     # the posterior, with its interval and threshold
res.plot_posteriors()          # every posterior the result holds, one panel each
res.plot_components()          # where the difference came from
res.effect_size()              # standardized effects, each with an interval
res.report()                   # a methods-and-results paragraph to edit
res.to_frame()                 # one tidy row, for pandas.concat and export
res.to_dict()                  # autograding hook
res.draws                      # ndarray, so you can compute anything
res.bayes_factor()             # bf10, bf01, log_bf10, with the hypotheses in notes
```

`.sensitivity()` is a first-class method, not an advanced footnote. Prior
sensitivity is the strongest legitimate objection to canned Bayesian analysis,
and a table that varies the prior answers it with evidence. On the example
above, the interval's ends move by about half a point across the priors on
each rate, while varying the Bayes factor's own prior, `bf_prior=`, leaves the
interval exactly where it is and moves the Bayes factor by a factor of almost
three. That asymmetry is the reason this package leads with the estimate.

## Priors have names

Nobody should have to type a shape parameter to get started, and nobody should
be able to hide which assumption they used.

```python
bp.priors.describe()                                  # what each preset assumes
bp.estimate_proportion(34, 220, prior="skeptical")             # named preset
bp.estimate_proportion(34, 220, prior=(2, 5))                  # explicit (a, b)
bp.priors.from_previous_study(successes=12, n=80)     # an earlier study as a prior
bp.estimate_mean(commutes, prior=(30, 3))                      # a prior on an average
bp.compare_means(a, b, bf_prior="generous")           # the Bayes factor's own prior
```

For averages, differences, and slopes, `prior=` is the prior on the estimate,
flat unless you give a `(mean, sd)` pair in the data's units, and `bf_prior=`
is the separate Cauchy prior the Bayes factor uses.

The resolved prior and its parameters print in every summary.

## Reproducibility

The package sets no seed by default. A script sets one in its first lines,
`bp.set_seed(12345)`, where a reader sees it; without one, each analysis draws
a fresh seed. Either way the result records the seed it used: the summary
prints it beside the draws, `.report()` states it, and passing `res.seed` back
as `seed=` reproduces the run. The Monte Carlo noise is reported, not hidden:
every sampled quantity prints the Monte Carlo error of its median and of its
interval's limits. Many quantities are closed form and carry no Monte Carlo
error at all.

## The analyses

All built, tested, and documented.

| Function | Frequentist counterpart printed alongside | Method |
| --- | --- | --- |
| `estimate_proportion` | exact binomial test, Wilson interval | Beta-Binomial, exact |
| `compare_proportions` | two-proportion z / chi-square; chi-square of equal proportions for 3+ groups | two Betas, exact draws; pairwise with optional beta-binomial partial pooling for 3+, its spread integrated on a grid |
| `estimate_rate` | exact Poisson test, Garwood interval | Gamma-Poisson, exact; flags overdispersed periods |
| `compare_rates` | exact conditional test for two Poisson rates | exact beta-prime posterior for the rate ratio |
| `compare_shares` | Pearson chi-square test of independence | Gunel-Dickey, all four sampling schemes; posterior over the log odds ratio, or over Cramér's V centered on independence |
| `estimate_shares` | chi-square goodness-of-fit test | shares centered on the expected ones, pulled by a learned amount; Cohen's w |
| `estimate_mean` | one-sample t-test | closed-form Student-t posterior, or a normal prior on a grid; `log=True` for geometric means |
| `compare_means` | Welch's t-test (or pooled, or paired) | Student-t per group; Behrens-Fisher by draws; a normal prior on a grid; `paired=True`, `log=True` |
| `estimate_correlation` | Pearson r, Fisher-z interval | exact sampling density, grid + inverse CDF |
| `estimate_regression` | t-test on the slope | closed-form Student-t posterior, or a normal prior on a grid; Zellner-Siow Bayes factor |
| `compare_means` | one-way ANOVA | pairwise-first, optional partial pooling with its spread integrated on a grid |
| `compare_estimates` | the Census Bureau's z-test | published estimates with margins of error, as from the ACS; pairwise and pooled for 3+ |

`estimate_proportion`, `estimate_rate`, `estimate_mean`, and `estimate_regression` also
forecast the next observation with `.predict()`, next to the plug-in forecast
that ignores the uncertainty in the estimate.

Out of scope: generalized linear models such as logistic and Poisson
regression, overdispersed counts, and mixed models beyond one level of pooling,
all of which need a sampler; for those, go to `Bambi`, and the docs include a
worked handoff. Linear regression with several predictors needs no sampler and
is planned; until it ships, Bambi fits it too. There is also deliberately no *omnibus* Bayes factor for
`compare_means`; `.pairwise()` reports a validated one per pair instead, and
the method explains why when you ask for the omnibus version.

## Bundled datasets

Four small, real, pre-cleaned planning datasets ship inside the package, so
examples and exercises do not depend on an open-data portal staying put.

```python
bp.datasets.describe()             # one line each
bp.datasets.load_collisions()      # LA and San Diego collisions, 2019-2023
bp.datasets.load_tracts()          # LA County ACS tracts
bp.datasets.load_blockgroups()     # the same variables, finer geography
bp.datasets.load_parcels()         # Baltimore residential parcels
```

The tract/block-group pair exists for one purpose: identical variables,
identical county, two aggregations, and non-overlapping credible intervals for
the same correlation (0.781 vs 0.695). The modifiable areal unit problem, with
the arithmetic to show it is not sampling noise.

## Validation

Nothing is asserted on the strength of having been transcribed carefully.

**Published reference values.** The contingency Bayes factors reproduce the
worked examples in Jamil et al. (2017) under all four Gunel-Dickey schemes:
log BF₁₀ = 23.0337 against a published 23.03 for the doll-preference study,
BF₁₀ = 9.194 against 9.19 (Poisson), 3.043 against 3.04 (hypergeometric), and
the posterior log odds ratio at 2.47 with a 95% interval of (1.73, 3.26) against
a published (1.73, 3.26).

**Independent implementations.** The JZS t-test Bayes factor matches
`pingouin.bayesfactor_ttest` to six significant figures across one-sample,
two-sample, and every prior width; the correlation Bayes factor matches
`pingouin.bayesfactor_pearson` to seven. `pingouin` is a validation-only
dependency, never required at runtime.

**Self-validation.** Marginal likelihoods are checked against brute-force
quadrature of the same integral and against summing to 1 over all outcomes. The
exact correlation sampling density is checked against its own normalization over
(−1, 1), which pins the hypergeometric transcription without reference to
anyone's code.

**Behavioral properties.** Posterior means fall between the prior mean and the
MLE; interval widths shrink as 1/√n; wider priors weaken the Bayes factor for a
small effect; swapping group order flips the sign and nothing else; results are
invariant to relabelling categories.

**Pedagogical regression tests** (marked `pedagogy`). The numbers a lecture
depends on are pinned as assertions. If a refactor breaks a lecture, CI says so
rather than a student.

Two notes on the contingency Bayes factor, since the earlier version of this
README flagged it as unverified. It is now validated against the published
values above. It is computed in a form that differs algebraically from Jamil et
al.'s Equation 10 — each row drawing its own column distribution rather than
their successive conditioning — and the two agree exactly once expanded in gamma
functions; the advantage of this form is that it accepts a per-column
concentration vector, so a `Beta(a, b)` prior on a rate carries into the Bayes
factor unchanged. Separately, `bayesplain` evaluates the correlation marginal
likelihood in log space, which means it returns a finite answer where `pingouin`
returns `inf` for strongly correlated large samples — including the ~2,400-tract
case in the bundled data.

## Documentation

```bash
pip install -e ".[docs]"
cd docs && make html
```

Sphinx with `sphinx-immaterial` and executed notebooks, organized as
tutorials, how-to guides, explanation, reference, and validation. Every code
cell runs on every build.

## Development

```bash
pip install -e ".[tests,plot,data,validate]"
pytest                  # fast suite, including doctests
pytest -m ''            # add the slow Monte Carlo validation runs
pytest -m validation    # only the cross-implementation checks
pytest -m pedagogy      # only the numbers a lecture depends on
ruff check . && ruff format --check .
```

## License

BSD 3-Clause.
