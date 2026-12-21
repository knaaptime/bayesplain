# What a result contains

## The printed summary

`res.summary()` shows one line for each number a paper reports.

| Line | What it reports |
| --- | --- |
| first line | the analysis and the quantity it estimated |
| `estimate (median)` | the posterior median, in the quantity's units |
| `95% credible (HDI)` | the credible interval; `level=` sets the level and `kind="eti"` gives the equal-tailed interval |
| `P(... higher)`, `P(above ...)` | for a comparison, the probability of the more likely direction; for one quantity, the probability of exceeding `threshold=` |
| `test` | the conventional test on the same data, its statistic, and its *p*-value |
| `95% confidence (...)` | the conventional confidence interval and its method, where the test has one |
| `n` | the observations used, how many were dropped for a missing value, and for weighted data the effective sample size; absent when the input is a total with no count of cases, such as events over an exposure |
| `prior` | the prior on the estimate, by name and parameters |
| `Bayes factor prior` | the prior `prior=` set, when it reaches only the Bayes factor and the estimate has a prior of its own |
| `precision` | `exact` for a closed-form posterior; otherwise the number of independent draws and the Monte Carlo error of the mean |
| `note:` | caveats about this data, such as a small sample or sparse cells |

The Bayes factor is not printed; {meth}`~bayesplain.Result.bayes_factor`
reports it. A *p*-value too small to represent prints as `p < 1e-300`.

`res.explain()` prints the same numbers with each one read in a sentence,
what the conventional test does and does not claim, why the two answers can
look as if they disagree, and the methods to try next. Under
`bp.set_style("teaching")`, `summary()` prints that document instead. In a
notebook a result displays as the summary's table, or under the teaching style
as its one-line form. `res.sentence()` gives the one-sentence reading.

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
| `prior` | the prior on the estimate, by name and parameters |
| `bf_prior` | the Bayes factor's own prior, where it has one |
| `log_bf10`, `bf10` | the Bayes factor, where the analysis defines one |
| `frequentist_test`, `frequentist_statistic`, `p_value` | the conventional test |
| `ci_low`, `ci_high` | its confidence interval, where it has one |

`to_frame()` adds `interval_kind`.

## Tables

`.pairwise()`, `.groups()`, `.sensitivity()`, `.effect_size()`, and, for
`categories()`, `.shares()` each return a pandas data frame, unrounded,
indexed by what each row describes. What a reader needs to read it right, such
as why pooled pairs need no correction for multiple comparisons, is in
`.attrs["notes"]`. `.sensitivity()` also carries `.attrs["verdict"]`, which
`res.sensitivity_verdict()` prints on its own, and `.attrs["quantity"]` and
`.attrs["unit"]`.

With `by=`, `estimate_proportion`, `estimate_mean`, and `estimate_rate`
return the quantity over all units as the headline, and `.groups()` gives one
row per unit: `unit`, `n`, `estimate` (the posterior median), `interval_low`
and `interval_high` (equal-tailed), `interval_level`, and, when pooled,
`weight`, the share of its own estimate the unit keeps, indexed by `unit`.

| Table | Index | Columns |
| --- | --- | --- |
| `.pairwise()` | `comparison` | `first`, `second`, `difference`, `interval_low`, `interval_high`, `interval_level`, `probability_first_higher`, and `bf10`, `log_bf10`, `bf_verdict`, `rope_verdict`, or `z_test_p_value` where they apply |
| `.groups()` | `group` or `unit` | `n`, `estimate`, `interval_low`, `interval_high`, `interval_level`, and `weight` when pooled |
| `.sensitivity()` | `prior` | `interval_low`, `interval_high`, `probability_of_direction`, `bf10`, `log_bf10` |
| `.effect_size()` | `effect` | `estimate`, `interval_low`, `interval_high`, `interval_level` |
| `.shares()` | `category` | `observed`, `observed_share`, `expected_share`, `share_median`, `interval_low`, `interval_high`, `probability_above_expected`, `excludes_expected` |

## The draws

`res.draws` holds the posterior draws of the headline quantity as a numpy
array, so anything not reported directly can be computed from them.
