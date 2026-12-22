# Survey weights and the effective sample size

A survey that oversamples some households and undersamples others hands back
weights, one per case, that undo the imbalance. Weighting moves the estimate
to where the population is. It also costs precision, because a few heavily
weighted cases now carry much of the answer, and an analysis that ignores the
cost reports intervals that are too narrow.

## What `weights=` does

Every analysis that takes `weights=` computes the weighted share, mean, or
table, and passes it to the same conjugate posterior it uses for unweighted
data, with one change: the number of cases is replaced by Kish's effective
sample size {cite:p}`kish1965`,

$$
n_{\text{eff}} = \frac{\left(\sum_i w_i\right)^2}{\sum_i w_i^2}.
$$

Equal weights give $n_{\text{eff}} = n$ and leave every result unchanged;
weights that vary give a smaller $n_{\text{eff}}$ and wider intervals. In the
language of the survey literature this is a sampling-weighted pseudo-posterior
{cite:p}`savitsky2016` with the weights scaled to sum to the effective sample
size rather than to $n$, so that its spread reflects the information the
weighted sample actually holds. The conventional test beside it is computed at
the same effective size, and says so in its name.

## What it leaves out

A vector of weights is all the design information the analysis receives, and
the effective sample size carries only one consequence of the design: the
loss of precision from unequal weights. Two others are not represented.

**Clusters** make the intervals too narrow. When a survey samples blocks and
then households within them, neighbors resemble one another, and the sample
holds less information than its size suggests. The weights do not record the
clusters, so nothing here can widen the interval for them.

**Strata** make the intervals too wide. When a survey samples within groups
that differ, the stratified estimate is more precise than the effective sample
size implies; in the simulation on {doc}`../validation`, the interval covered
the truth 97% of the time rather than 95%.

**Replicate weights**, such as the 80 the ACS publishes with its microdata,
carry the full design and are not used. For a design whose clusters or strata
matter, a design-based variance estimate is the right tool, and the summary's
note says as much on every weighted result.
