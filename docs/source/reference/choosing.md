# Which function answers which question

| Question | Function | Frequentist test printed beside it |
| --- | --- | --- |
| What share of cases has some attribute? | {func}`~bayesplain.estimate_proportion` | exact binomial test, Wilson interval |
| Do two or more groups' shares differ? | {func}`~bayesplain.compare_proportions` | two-proportion *z*; chi-square of equal proportions for three or more |
| What is the share, average, or rate in each of many units, such as tracts? | {func}`~bayesplain.estimate_proportion`, {func}`~bayesplain.estimate_mean`, {func}`~bayesplain.estimate_rate` with `by=`; `pool=True` to pool | the test on the units together |
| Did a share change between two measurements on the same cases? | {func}`~bayesplain.compare_proportions` with `paired=True` | McNemar's test |
| How often do events happen, per unit of exposure? | {func}`~bayesplain.estimate_rate` | exact Poisson test |
| Do two groups' event rates differ? | {func}`~bayesplain.compare_rates` | exact conditional test for two Poisson rates |
| Are two categorical variables related? | {func}`~bayesplain.compare_shares` | Pearson chi-square test of independence |
| Does one categorical variable split as expected? | {func}`~bayesplain.estimate_shares` | chi-square goodness of fit |
| What is the average? | {func}`~bayesplain.estimate_mean` | one-sample *t*-test |
| Do two averages differ? | {func}`~bayesplain.compare_means` | Welch's *t*-test, or pooled, or paired |
| Do several averages differ, and which? | {func}`~bayesplain.compare_groups` | one-way ANOVA |
| Do two variables move together? | {func}`~bayesplain.estimate_correlation` | Pearson *r*, Fisher-*z* interval |
| How much does one variable change with another? | {func}`~bayesplain.estimate_regression` | *t*-test on the slope |
| Do published estimates with margins of error differ? | {func}`~bayesplain.compare_estimates` | the Census Bureau's *z*-test |
| How much data will it take to know the answer? | {func}`~bayesplain.precision_planning_proportion`, {func}`~bayesplain.precision_planning_mean` | none: the power calculation it replaces is a different question |

Every function takes a data frame with `data=` and column names, in the order
`analysis(outcome, by=group, data=df)`, and returns a {class}`~bayesplain.Result`.

Questions that need more than one predictor, an interaction, or more than one
level of grouping go to Bambi; see {doc}`../how-to/move-to-bambi` and
{doc}`../explanation/scope`.
