# Scope, and what is deliberately missing

A package that names its limits is more trustworthy than one that quietly
degrades. Here is what `bayesplain` does not do, and why.

## Not implemented, on purpose

**Generalized linear models.** Logistic and Poisson regression have no
closed-form posterior and no small grid to integrate over, so they need a
sampler, and a sampler in the dependency chain would break the constraint the
whole package is organized around. Use
[Bambi](https://bambinos.github.io/bambi/), which reads much like `statsmodels`
and is built for exactly this:

```python
import bambi as bmb

model = bmb.Model("assessed_value ~ sqft + construction", data)
fitted = model.fit()
```

**Linear regression with several predictors, for now.** `estimate_regression()` fits a
line with one predictor. More predictors sit inside the no-sampler line:
under the reference prior the coefficients have an exact multivariate
Student-*t* posterior, and the Zellner–Siow Bayes factor for any number of
predictors is a one-dimensional integral {cite:p}`liang2008,rouder2012`. That
regression, with adjustment for covariates, categorical predictors, and
interactions, is planned; until it ships, Bambi fits it with a sampler.

**Mixed models and anything with random effects beyond one level of pooling.**
`compare_groups(..., pool=True)` gives you partial pooling across a single
grouping. Anything nested or crossed belongs in a real modeling
framework.

**An omnibus Bayes factor for `compare_groups`.** This one is a judgment call
rather than a technical limit. The omnibus question — "is there a difference
somewhere among these groups?" — is one a planner almost never needs answered,
and grading the evidence for it requires a prior over every pattern of group
differences at once. `.pairwise()` reports a validated Bayes factor for each
pair you actually care about, which is both more useful and better grounded.

**The hypergeometric contingency scheme for tables larger than 2×2.** The sum
runs over every table sharing the observed margins, which is rarely what a
study design justifies anyway. The error message says so and points at the
independent-multinomial scheme.

**Causal inference of any kind.** Nothing in this package makes a finding
causal, and the correlation analysis attaches a note saying so to every result.

## Known limitations of what is implemented

**Partial pooling has one level, and its spread is integrated on a grid.**
`compare_groups(pool=True)` and `compare_proportions(..., pool=True)` learn how
much the groups differ and carry the uncertainty in that into every interval,
by weighing each candidate spread on a small grid rather than plugging in one
estimate. Before 0.3.0 they plugged one in, and with a handful of similar
groups that estimate was often exactly zero, which gave every group the same
value with an interval of zero width. For averages, each group's standard error
is treated as known once widened for small samples; with groups of five or six
observations the pooled intervals cover the truth 92–97% of the time rather
than 95%.

**Means assume roughly normal data.** The Student-t posterior comes from a
normal likelihood. For small samples the package adds a note telling you to
look at a histogram. For heavy-tailed or strongly skewed data — house prices,
for instance — consider working on a log scale and reporting the result as a
ratio.

**Rates assume a steady Poisson process.** Events that cluster vary more than
that allows, and the interval comes out too narrow. `estimate_rate()` checks
per-period counts for this and says so, but a single total cannot be checked. Overdispersed
counts need a negative-binomial model, which is outside the one-dimensional
line.

**Effect sizes that cannot be negative sit on a boundary.** Cohen's *w* and
Cramér's *V* add up the uncertainty in every cell or category without letting
any of it cancel, so under a flat prior a small sample reports a departure even
when there is none. Their posteriors are therefore centered on no departure --
on independence for a table, on the expected shares for `estimate_shares()` -- with
the strength of that pull learned from the data. When there truly is no
departure, the effect size is exactly zero and no interval of a positive
quantity can contain it; read the probability of clearing a bar such as 0.1
instead.

**The correlation posterior is grid-based.** Accurate to the resolution of the
grid, which is adaptive and fine enough that the error is far below anything
that would change a conclusion. It is not a closed form, and the documentation
does not pretend otherwise.

**Bayes factors are prior-sensitive, always.** This is not a limitation of the
implementation but of the quantity. `.sensitivity()` exists to make it visible
rather than to make it go away, and its output frequently shows the interval
barely moving while the Bayes factor moves by an order of magnitude. That is the
honest picture.

## Where the line sits

The rule is simple enough to apply without arguing about it: if a question can
be answered by a conjugate update, a closed-form Bayes factor, or an integral
over a small fixed grid, it belongs here. Otherwise it belongs in a modeling
framework, and the documentation should hand you over cleanly rather than
growing a worse version of one.
