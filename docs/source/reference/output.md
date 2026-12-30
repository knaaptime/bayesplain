# What a result contains

## The summary

`res.summary()` returns a {class}`~bayesplain.Summary`, laid out the way a
statsmodels summary is: a title, a header of facts in two columns, a table
with one row for the posterior and one for its frequentist twin, the test,
and numbered notes. It prints as 82-column text, displays as HTML tables in a
notebook, and converts to data frames.

| Header | What it reports |
| --- | --- |
| `Quantity` | what was estimated, in words |
| `Units` | the units of the table's estimate and interval columns, where there are any |
| `Observations` | the observations used; absent when the input is a total with no count of cases, such as events over an exposure |
| `Effective n` | Kish's effective sample size, for weighted data |
| `Dropped` | the cases dropped for a missing value, when there were any |
| `Estimate` | the point estimate in the `posterior` row, the posterior median |
| `Interval` | the level and kind of the interval columns: highest-density by default; `level=` sets the level and `kind="eti"` gives the equal-tailed credible interval |
| `P(... higher)`, `P(above ...)` | for a comparison, the probability of the more likely direction; for one quantity, the probability of exceeding `threshold=` |
| `Draws`, `Seed` | `exact` for a closed-form posterior; otherwise the number of independent draws and the seed that reproduces them |
| `MC error, median`, `MC error, limits` | for sampled posteriors, the Monte Carlo standard error of the median and the larger of the two limits' errors, in the table's units, from 50 batches of the draws; the limits of a highest-density interval settle only as the cube root of the number of draws |
| `Prior` | the prior on the estimate, by name and parameters |
| `BF prior` | the Bayes factor's prior, when it differs from the estimate's: a separate `bf_prior=`, or a `prior=` that reaches only the Bayes factor because the estimate's prior is learned from the data |

| Column | `posterior` row | `frequentist` row |
| --- | --- | --- |
| `estimate` | posterior median | the conventional estimate, where the test has one |
| `sd` | posterior standard deviation | blank |
| `lower`, `upper` | credible interval | confidence interval, where the test has one |
| `statistic`, `p-value` | blank | the test statistic and its *p*-value |
| `BF10` | the Bayes factor for the alternative, printed from its log so that none overflows; the column appears where the analysis computes one | blank |

Under the table, `Test:` names the conventional test, its statistic's degrees
of freedom, and the confidence interval's method; `Notes:` carries caveats
about this data, such as a small sample or sparse cells.
{meth}`~bayesplain.Result.bayes_factor` returns the Bayes factor as a Series,
with its hypotheses in the notes. A *p*-value too small to represent prints as
`< 1e-300`.

`res.summary().to_frame()` is the table as a data frame, unrounded, indexed by
`posterior` and `frequentist`, with columns `estimate`, `sd`, `lower`,
`upper`, `statistic`, `p_value`, `bf10`, and `log_bf10`, which carries a Bayes
factor too large for a float; its `attrs` hold the header as `info`,
and the `test`, `notes`, `unit`, and `level`. `.tables` gives the header and
the table as two data frames.

`res.explain()` prints the same numbers with each one read in a sentence,
what the conventional test does and does not claim, why the two answers can
look as if they disagree, and the methods to try next. Under
`bp.set_style("teaching")`, `summary()` prints that document instead, and a
notebook shows a result in its one-line form; `bp.teach.sentence(res)` gives
the one-sentence reading. A forecast's summary has the same layout, with rows for
the forecast, the plug-in interval that treats the estimate as exact, and the
textbook prediction interval.

## `to_dict()` and `to_frame()`

`to_dict()` returns a flat dictionary, and `to_frame()` the same numbers as a
one-row data frame. The keys below are stable across releases; values can
change when a method is corrected.

| Key | Meaning |
| --- | --- |
| `analysis` | the function that produced the result |
| `quantity` | what was estimated, in words |
| `point_median`, `point_mean` | posterior median and mean |
| `interval_low`, `interval_high` | the credible interval, highest-density by default |
| `interval_level` | its level |
| `probability_of_direction` | posterior probability of the more likely side of `threshold=` |
| `probability_above_reference` | posterior probability of exceeding `threshold=`; the key keeps its older name |
| `exact` | whether the posterior is closed form |
| `n`, `n_dropped` | the observations used, or `None` for a total with no count of cases; and the cases dropped for a missing value |
| `n_effective` | Kish's effective sample size, for a weighted analysis; otherwise `None` |
| `n_draws`, `monte_carlo_se` | the draws used, and the Monte Carlo error of the mean |
| `seed` | the seed that reproduces the draws, or `None` for a closed-form posterior |
| `prior` | the prior on the estimate, by name and parameters |
| `bf_prior` | the Bayes factor's own prior, where it has one |
| `log_bf10`, `bf10` | the Bayes factor, where the analysis defines one |
| `frequentist_test`, `frequentist_statistic`, `p_value` | the conventional test |
| `ci_low`, `ci_high` | its confidence interval, where it has one |

`to_frame()` adds `interval_method`.

## Tables

`.pairwise()`, `.groups()`, `.sensitivity()`, `.effect_size()`,
`.model_probabilities()`, `.predictive_check()`, and, for `estimate_shares()`,
`.shares()` each return a pandas data frame, unrounded,
indexed by what each row describes. What a reader needs to read it right, such
as why pooled pairs need no correction for multiple comparisons, is in
`.attrs["notes"]`; for `.sensitivity()` the notes state what changed across
the priors. `.sensitivity()` also carries `.attrs["quantity"]` and
`.attrs["unit"]`.

`.bayes_factor()` returns a pandas Series named `Bayes factor`, holding
`bf10`, `bf01`, and `log_bf10`; its `.attrs["notes"]` state the two
hypotheses and the prior under the alternative.
Past about 1e308 `bf10` overflows to infinity, and `log_bf10` carries the
value. Under `bp.set_style("teaching")` it returns a
{class}`~bayesplain.BayesFactor` instead, which prints both numbers with the
grade and the caveat, and whose `.to_series()` gives the Series.

With `by=`, `estimate_proportion`, `estimate_mean`, and `estimate_rate`
return the quantity over all units as the headline, and `.groups()` gives one
row per unit: `unit`, `n`, `estimate` (the posterior median), `interval_low`
and `interval_high` (equal-tailed), `interval_level`, and, when pooled,
`weight`, the share of its own estimate the unit keeps, indexed by `unit`.

| Table | Index | Columns |
| --- | --- | --- |
| `.pairwise()` | `comparison` | `first`, `second`, `difference`, `interval_low`, `interval_high`, `interval_level`, `probability_first_higher`, and `bf10`, `log_bf10`, `rope_verdict`, or `z_test_p_value` where they apply |
| `.groups()` | `group` or `unit` | `n`, `estimate`, `interval_low`, `interval_high`, `interval_level`, and `weight` when pooled |
| `.sensitivity()` | `prior` | `varied` (`prior` or `bf_prior`), `interval_low`, `interval_high`, `probability_of_direction`, `probability_above_reference`, the probabilities as in `to_dict()`, `bf10`, `log_bf10`, `least_prior_h1`, `least_prior_h0`, and with `rope=` the `verdict` |
| `.model_probabilities()` | `prior_h1` | `posterior_h1`, `posterior_h0`; `attrs` holds `criterion`, `least_prior_h1`, `least_prior_h0` |
| `.predictive_check()` | `statistic` | `observed`, `replicated_median`, `replicated_low`, `replicated_high`, `posterior_predictive_p` |
| `.effect_size()` | `effect` | `estimate`, `interval_low`, `interval_high`, `interval_level` |
| `.shares()` | `category` | `observed`, `observed_share`, `expected_share`, `share_median`, `interval_low`, `interval_high`, `probability_above_expected`, `excludes_expected` |

## The draws

`res.draws` holds the posterior draws of the headline quantity as a numpy
array, so anything not reported directly can be computed from them.
