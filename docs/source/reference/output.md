# What a result contains

## The printed summary

`print(res.summary())` gives the posterior first and its frequentist twin
second, then the prior, how the posterior was computed, and any notes about
this particular data. `res.sentence()` gives the one-sentence reading.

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
| `probability_of_direction` | posterior probability of the more likely side of the reference |
| `probability_above_reference` | posterior probability of exceeding the reference |
| `exact` | whether the posterior is closed form |
| `n_draws`, `monte_carlo_se` | the draws used, and the Monte Carlo error of the mean |
| `prior` | the prior on the estimate, by name and parameters |
| `bf_prior` | the Bayes factor's own prior, where it has one |
| `log_bf10`, `bf10` | the Bayes factor, where the analysis defines one |
| `frequentist_test`, `frequentist_statistic`, `p_value` | the conventional test |
| `ci_low`, `ci_high` | its confidence interval, where it has one |

`to_frame()` adds `interval_kind`.

## Tables

`.pairwise()`, `.groups()`, `.sensitivity()`, `.effect_size()`, and, for
`categories()`, `.shares()` each return a {class}`~bayesplain.Table`. It prints
as text; `.to_frame()` gives one row per line, unrounded, and `.rows` the same
as a list of dictionaries.

| Table | Columns |
| --- | --- |
| `.pairwise()` | `first`, `second`, `difference`, `interval_low`, `interval_high`, `interval_level`, `probability_first_higher`, and `bf10`, `rope_verdict`, or `z_test_p_value` where they apply |
| `.groups()` | `group`, `n`, `estimate`, `interval_low`, `interval_high`, `interval_level`, and `weight` when pooled |
| `.sensitivity()` | `prior`, `interval_low`, `interval_high`, `probability_of_direction`, `bf10` |
| `.effect_size()` | `effect`, `estimate`, `interval_low`, `interval_high`, `interval_level` |
| `.shares()` | `category`, `observed`, `observed_share`, `expected_share`, `share_median`, `interval_low`, `interval_high`, `probability_above_expected` |

## The draws

`res.draws` holds the posterior draws of the headline quantity as a numpy
array, so anything not reported directly can be computed from them.
