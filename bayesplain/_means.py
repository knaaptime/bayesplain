"""Estimating an average, and comparing averages between two groups.

The frequentist counterparts are the one-sample t-test (week 5) and the
two-sample t-test with its confidence interval, which is where the
confidence-interval misreading gets its lecture.

Two priors appear here, and they do different jobs. ``prior=`` is the prior on
the average itself, flat by default, which makes the credible interval match
the t interval digit for digit; give it a ``(mean, sd)`` pair to say what was
already known. ``bf_prior=`` is the Cauchy prior on standardized effect size
that the Bayes factor alone uses. A student can vary ``bf_prior=`` across its
entire documented range, watch the credible interval not move by a single
digit, and watch the Bayes factor move a lot. The two numbers are answering
different questions, and this is the cleanest place in the course to see that
without argument.

Two options change what is being estimated rather than how. ``paired=True``
compares two measurements on the same units -- before and after, this year and
last -- by analyzing the within-pair differences, which is the paired t-test's
model. ``log=True`` works on the log scale and reports the answer as a ratio of
typical (geometric-mean) values, which is the honest way to handle skewed data
like prices and incomes.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy import stats

from . import frequentist, priors
from ._config import get_draws, make_rng, records_seed
from ._frame import (
    check_nan_policy,
    column,
    enforce_nan_policy,
    n_missing,
    read_weights,
    split_by,
)
from ._groups import compare_several_means
from .core import hierarchical, normal_t
from .core import weights as weights_core
from .result import (
    OWN_PRIOR,
    Prediction,
    Result,
    _missing_note,
    _prior_phrase,
    _weighting_note,
)

__all__ = ["estimate_mean", "compare_means"]


def _is_group_collection(x) -> bool:
    """Whether ``x`` holds several samples: a mapping, or a sequence of them."""
    if isinstance(x, str) or hasattr(x, "ndim"):
        return False
    if hasattr(x, "items"):
        return True
    if isinstance(x, (list, tuple)) and x:
        return all(np.ndim(group) >= 1 for group in x)
    return False


def _several_groups(x, y, by, data) -> int:
    """Count the groups when there are three or more; otherwise return 0."""
    if y is not None:
        return 0
    if by is not None:
        if isinstance(x, str) or isinstance(by, str) or data is not None:
            keys, by_name = column(by, data, "by")
            names, _ = split_by(np.arange(np.size(keys)), keys, by_name)
            count = len(names)
        else:
            keys = np.asarray(getattr(by, "to_numpy", lambda: by)(), dtype=object)
            count = len({k for k in keys.ravel().tolist() if k == k and k is not None})
        return count if count >= 3 else 0
    if _is_group_collection(x):
        return len(x) if len(x) >= 3 else 0
    return 0


def _comparison_reference(threshold, log: bool) -> float:
    """Settle what a comparison of averages measures against: none by default."""
    if threshold is None:
        return 1.0 if log else 0.0
    if log and not threshold > 0:
        raise ValueError(
            f"with log=True the threshold is a ratio and must be positive, got "
            f"{threshold}."
        )
    return float(threshold)


def _positive(arr: np.ndarray, name: str) -> np.ndarray:
    """Log-transform a sample, refusing values a logarithm cannot take."""
    if (arr <= 0).any():
        bad = int((arr <= 0).sum())
        raise ValueError(
            f"log=True requires positive values; {name} has {bad} zero or negative."
        )
    return np.log(arr)


def _finite(values) -> np.ndarray:
    arr = np.asarray(values, dtype=float).ravel()
    return arr[np.isfinite(arr)]


def _safe_log(value: float) -> float:
    return float(np.log(value)) if value > 0 else -np.inf


def _spread(dist) -> float:
    """Half the width of the central 68% of a distribution: its scale.

    Unlike a standard deviation, this exists for a Student-t with one or two
    degrees of freedom.
    """
    lo, hi = dist.ppf([0.15865525393145707, 0.8413447460685429])
    return float((hi - lo) / 2.0)


def _draw(posterior, log_likelihood, centre, scale, prior, n_draws, rng):
    """Draw the quantity under ``prior``, returning the exact posterior if flat.

    The flat case draws exactly as before 0.3.0, so the same seed gives the
    same digits.
    """
    if prior.flat and posterior is not None:
        return posterior.rvs(size=n_draws, random_state=rng), posterior
    draws = normal_t.informed_draws(
        log_likelihood,
        centre,
        scale,
        prior.mean,
        prior.sd,
        size=n_draws,
        rng=rng,
    )
    return draws, None


@dataclass(frozen=True, repr=False)
class _LogScalePrior(priors.NormalPrior):
    """A prior given on the log scale, shown on the original one."""

    @property
    def label(self) -> str:
        if self.flat:
            return f"{self.name}, flat"
        centre, sd = priors._short(self.mean), priors._short(self.sd)
        return f"{self.name}, Normal({centre}, {sd}) on the log scale"

    def dist(self):
        if self.flat:
            return None
        return stats.lognorm(s=self.sd, scale=np.exp(self.mean))


def _log_view(prior):
    return _LogScalePrior(prior.mean, prior.sd, prior.name, prior.rationale)


_NO_INFORMED_FORECAST = "forecasts require the flat reference prior, prior='reference'."


def _mean_and_spread(n, centre, sd, size, rng):
    """Joint draws of an average and its spread under the reference prior."""
    sigma = sd * np.sqrt((n - 1) / rng.chisquare(n - 1, size=size))
    return rng.normal(centre, sigma / np.sqrt(n)), sigma


def _under_prior(values, prior, rng, size):
    """Pick the indices that turn flat-prior draws into draws under ``prior``.

    Importance resampling: each draw is weighted by the prior's density at its
    value. Exact as the number of draws grows; refused when too few draws
    carry the weight, which happens only for a prior far from the data.
    """
    if prior.flat:
        return np.arange(size)
    log_weight = stats.norm.logpdf(values, prior.mean, prior.sd)
    weight = np.exp(log_weight - log_weight.max())
    weight /= weight.sum()
    if 1.0 / (weight**2).sum() < 500:
        raise ValueError(
            "the prior is too far from the data to compute the standardized "
            "effect reliably under it."
        )
    return rng.choice(values.size, size=size, p=weight)


#: Why a weighted analysis has no posterior predictive check.
_NO_WEIGHTED_CHECK = (
    "predictive_check() does not take weights=; a replicated data set cannot "
    "reproduce a weighted sample's design."
)


def _normal_check(observed, summaries, prior, *, log, pooled=False, target=None):
    """Build a posterior predictive model for normal data, one group or two.

    ``summaries`` holds each group's (n, mean, sd) on the model's scale. The
    averages and spreads are drawn jointly under the reference prior, then
    resampled by ``prior`` on ``target`` (the average, or the difference of
    two), the same importance step the standardized effects use.
    """
    from ._checks import PredictiveModel, continuous_statistics

    labels = list(observed)
    sizes = [int(n) for n, _, _ in summaries]

    def replicate(size, rng):
        k = _effect_draws(prior, size)
        if pooled:
            dof = sum(sizes) - len(sizes)
            ss = sum((n - 1) * sd**2 for n, _, sd in summaries)
            sigma = np.sqrt(ss / rng.chisquare(dof, size=k))
            mus = [rng.normal(m, sigma / np.sqrt(n)) for n, m, _ in summaries]
            sigmas = [sigma] * len(summaries)
        else:
            pairs = [_mean_and_spread(n, m, sd, k, rng) for n, m, sd in summaries]
            mus, sigmas = [mu for mu, _ in pairs], [sg for _, sg in pairs]
        value = mus[0] if target is None else target(mus)
        keep = _under_prior(value, prior, rng, size)
        out = {}
        for label, n, mu, sigma in zip(labels, sizes, mus, sigmas, strict=True):
            data = rng.normal(mu[keep, None], sigma[keep, None], size=(size, n))
            out[label] = np.exp(data) if log else data
        return out

    return PredictiveModel(
        observed={k: np.asarray(v, dtype=float) for k, v in observed.items()},
        replicate=replicate,
        statistics=continuous_statistics(),
    )


def _effect_draws(prior, size: int) -> int:
    """How many flat-prior draws to make, so resampling has room."""
    return size if prior.flat else 4 * size


def _model(subject: str, prior, log: bool) -> str:
    """Describe a means model in words, for Result.report()."""
    logged = " of the logged values" if log else ""
    if prior.flat:
        return (
            f"a normal likelihood{logged} and the reference prior on the "
            f"{subject} and the standard deviation"
        )
    return (
        f"a normal likelihood{logged}, {_prior_phrase(prior)} on the "
        f"{subject}, and the reference prior on the standard deviation"
    )


def _bf_caveat(prior, hypotheses: str, welch: bool = False) -> str:
    """Write the note under a JZS Bayes factor, naming its own prior."""
    text = (
        f"{hypotheses}, with a Cauchy({prior.scale:g}) prior on the "
        f"standardized effect size (bf_prior={prior.name!r})"
    )
    if welch:
        text += "; approximate when the spreads differ, since it assumes one"
    return text + "."


def _exp_twin(twin, test_suffix: str, null_statement: str):
    """Carry a log-scale t-test back to the original scale for printing."""
    return replace(
        twin,
        test=twin.test + test_suffix,
        estimate=float(np.exp(twin.estimate)),
        interval=(
            None
            if twin.interval is None
            else (float(np.exp(twin.interval[0])), float(np.exp(twin.interval[1])))
        ),
        null_statement=null_statement,
    )


@records_seed
def estimate_mean(
    x,
    *,
    prior="reference",
    threshold: float | None = None,
    label: str = "",
    unit: str = "",
    log: bool = False,
    bf_prior="conventional",
    weights=None,
    by=None,
    pool: bool = False,
    nan_policy: str = "omit",
    n_draws: int | None = None,
    seed="unset",
    data=None,
) -> Result:
    """Estimate one unknown average from a sample, or one for each of many units.

    With the default reference prior the posterior is exact: the mean of a
    normal sample has a scaled Student-t posterior with ``n - 1`` degrees of
    freedom, and its interval matches the t interval. With a normal prior on
    the average it is computed on a fine grid instead. No sampler either way.

    Parameters
    ----------
    x : array_like or str
        Observations, or the name of a column in ``data``. Non-finite values
        are dropped, and the summary says how many.
    prior : 'reference', tuple, or NormalPrior, default 'reference'
        Prior on the average. ``'reference'`` is flat. A ``(mean, sd)`` pair,
        in the units of the data, is a normal prior: ``(30, 5)`` says the
        average was probably between 20 and 40 before these data. With
        ``log=True`` the pair is on the log scale.
    threshold : float, optional
        The value to compare against: the null for the t-test, the threshold
        for the reported probability, and the point null for the Bayes factor.
        Defaults to 0. With ``log=True`` it is required, on the original
        scale, since zero has no logarithm.
    label : str, optional
        What the quantity is, for output, e.g. ``"commute time"``.
    unit : str, optional
        Display unit, e.g. ``"minutes"``.
    log : bool, default False
        Work on the log scale and report the typical (geometric-mean) value
        on the original scale. For skewed, strictly positive data -- prices,
        incomes -- where the arithmetic mean is dragged around by a few large
        values. ``threshold`` stays on the original scale.
    bf_prior : str, float, or EffectSizePrior, default 'conventional'
        Cauchy prior on standardized effect size, used by the Bayes factor
        only.
    weights : array_like or str, optional
        Survey weights, one per observation, or the name of a column of them
        in ``data``. The weighted mean and spread enter the posterior with
        Kish's effective sample size in place of the number of observations.
        See :mod:`bayesplain.core.weights`.
    by : array_like or str, optional
        Each observation's unit, to estimate the average for every unit at
        once. The headline is then the average over all units together, and
        ``.groups()`` holds one row per unit.
    pool : bool, default False
        With ``by=`` and three or more units, partially pool the units'
        averages toward the typical unit, by an amount learned from all of
        them.
    nan_policy : {'omit', 'raise'}, default 'omit'
        Whether to drop missing values, which the result reports, or to raise
        an error.
    n_draws : int, optional
        Number of draws for derived quantities. Defaults to the package
        setting.
    seed : int or None, optional
        Seed for those draws.
    data : data frame, optional
        Where to look ``x`` up when it is a column name. The column name
        becomes the label unless ``label`` is given.

    Returns
    -------
    Result
        Call ``.summary()`` for the full report, and ``.predict()`` for a
        forecast of the next observation.

    Examples
    --------
    >>> import numpy as np, bayesplain as bp
    >>> commutes = np.array([28, 35, 42, 31, 25, 38, 45, 33, 29, 40.0])
    >>> res = bp.estimate_mean(
    ...     commutes, threshold=30, label="commute time", unit="minutes"
    ... )
    >>> round(res.point("mean"), 2)
    34.6
    >>> res.exact
    True

    A regional survey put the average near 30 minutes, give or take 3. Taking
    it as the prior pulls this small sample's estimate toward it:

    >>> informed = bp.estimate_mean(commutes, prior=(30, 3), unit="minutes")
    >>> bool(30 < informed.point() < res.point())
    True
    """
    if by is not None:
        return _estimate_mean_by(
            x,
            by=by,
            pool=pool,
            prior=prior,
            threshold=threshold,
            label=label,
            unit=unit,
            log=log,
            bf_prior=bf_prior,
            weights=weights,
            nan_policy=nan_policy,
            n_draws=n_draws,
            seed=seed,
            data=data,
        )
    if pool:
        raise ValueError("pool=True needs by=, naming the units to pool across.")
    x, name = column(x, data, "x")
    label = label or name or ""
    w_full = read_weights(weights, data, int(np.size(x)))
    if w_full is None:
        values, w = _finite(x), None
        dropped = np.asarray(x, dtype=float).size - values.size
    else:
        raw = np.asarray(x, dtype=float).ravel()
        keep = np.isfinite(raw) & np.isfinite(w_full)
        values, w = raw[keep], w_full[keep]
        dropped = int((~keep).sum())
    enforce_nan_policy(nan_policy, dropped)
    cases = int(values.size)
    threshold_given = threshold is not None
    if log:
        if threshold is None:
            raise ValueError(
                "log=True requires threshold=, a positive value on the original "
                "scale; the default of 0 has no logarithm."
            )
        if not threshold > 0:
            raise ValueError(
                f"with log=True the threshold must be positive, got {threshold}."
            )
        values = _positive(values, "x")
    elif threshold is None:
        threshold = 0.0
    if w is None:
        n, sample_mean, sd = normal_t.summarise(values, "x")
    else:
        n, sample_mean, sd = weights_core.weighted_mean_sd(values, w)
    resolved = priors.resolve_location(prior)
    bf_resolved = priors.resolve_effect_size(bf_prior)
    n_draws = get_draws() if n_draws is None else int(n_draws)
    rng = make_rng(seed)

    flat_post = normal_t.mean_posterior(n, sample_mean, sd)
    draws, post = _draw(
        flat_post,
        flat_post.logpdf,
        sample_mean,
        _spread(flat_post),
        resolved,
        n_draws,
        rng,
    )

    if log:
        twin = _exp_twin(
            frequentist.one_mean(values, mu0=np.log(threshold))
            if w is None
            else frequentist.weighted_one_mean(values, w, mu0=np.log(threshold)),
            " on the log scale",
            f"the true typical value were exactly {threshold:g}",
        )
        # Back on the original scale the posterior is exp of a Student-t,
        # which has no finite mean; the draws carry everything that is
        # reported.
        draws, post = np.exp(draws), None
    else:
        twin = (
            frequentist.one_mean(values, mu0=threshold)
            if w is None
            else frequentist.weighted_one_mean(values, w, mu0=threshold)
        )
    log_bf10 = normal_t.log_bayes_factor_ttest(
        twin.statistic, n_effective=n, df=n - 1, scale=bf_resolved.scale
    )

    if log:
        subject = f"typical {label}".strip() if label else "typical value"
        quantity = f"{subject} (geometric mean, from {cases} observations)"
    else:
        subject = label or "average"
        quantity = f"average {label}".strip() + f" (from {cases} observations)"
    if w is not None:
        quantity = "weighted " + quantity
    notes = [note for note in [_missing_note(dropped, cases)] if note]
    if w is not None:
        notes.append(_weighting_note(cases, n))
    if n < 15:
        shown = f"{n}" if w is None else f"{n:,.1f} effective"
        notes.append(
            f"Only {shown} observations; the interval assumes roughly normal "
            f"{'logged ' if log else ''}values."
        )

    def _predictor() -> Prediction:
        scale = sd * np.sqrt(1.0 + 1.0 / n)
        forecast = stats.t(df=n - 1, loc=sample_mean, scale=scale)
        crit = stats.t.ppf(0.975, n - 1)
        textbook = (sample_mean - crit * scale, sample_mean + crit * scale)
        if log:
            textbook = (float(np.exp(textbook[0])), float(np.exp(textbook[1])))
        return Prediction(
            what=f"next {label or 'observation'}",
            dist=forecast,
            plug_in=stats.norm(loc=sample_mean, scale=sd),
            frequentist_interval=textbook,
            frequentist_method="t prediction interval, 95%",
            unit=unit,
            decimals=2,
            transform=np.exp if log else None,
            inverse=_safe_log if log else None,
        )

    def _refit(spec, bf_spec=None):
        return estimate_mean(
            x,
            weights=w_full,
            prior=prior if spec is OWN_PRIOR else spec,
            threshold=threshold,
            label=label,
            unit=unit,
            log=log,
            bf_prior=bf_resolved if bf_spec is None else bf_spec,
            n_draws=n_draws,
            seed=seed,
        )

    centre = np.log(threshold) if log else threshold
    ladder = (
        priors.location_ladder(centre, sd, "" if log else unit)
        if threshold_given
        else ()
    )

    def _effects():
        rng_effect = make_rng(seed)
        size = _effect_draws(resolved, n_draws)
        mu, sigma = _mean_and_spread(n, sample_mean, sd, size, rng_effect)
        keep = _under_prior(mu, resolved, rng_effect, n_draws)
        name = f"standardized difference from {threshold:g}"
        name += " (log scale)" if log else ""
        return [(name, ((mu - centre) / sigma)[keep])]

    return Result(
        quantity=quantity,
        draws=draws,
        posterior=post,
        prior=_log_view(resolved) if log else resolved,
        subject=subject,
        analysis="estimate_mean",
        frequentist=twin,
        log_bf10=log_bf10,
        bf_alternative=f"a real difference from {threshold:g}",
        bf_caveat=_bf_caveat(
            bf_resolved,
            f"H0: {'typical value' if log else 'average'} = {threshold:g}; "
            f"H1: {'typical value' if log else 'average'} ≠ {threshold:g}",
        ),
        unit=unit,
        display_scale=1.0,
        decimals=2,
        direction_reference=threshold,
        threshold=threshold if threshold_given else None,
        components={subject: post if post is not None else draws},
        component_axis=f"{subject} ({unit})" if unit else subject,
        predictor=_predictor if resolved.flat else None,
        no_predict_reason="" if resolved.flat else _NO_INFORMED_FORECAST,
        refit=_refit,
        prior_ladder=ladder,
        bf_prior=bf_resolved,
        bf_prior_ladder=priors.EFFECT_SENSITIVITY_LADDER,
        no_sensitivity_reason=(
            "estimate_mean() without threshold= has no center for its prior "
            "ladder; .sensitivity(priors=...) takes explicit priors."
        ),
        model=_model("mean", resolved, log),
        predictive=None
        if w is not None
        else _normal_check(
            {label or "observations": np.exp(values) if log else values},
            [(n, sample_mean, sd)],
            resolved,
            log=log,
        ),
        no_check_reason=_NO_WEIGHTED_CHECK,
        effects=_effects,
        n_draws=n_draws,
        n=cases,
        n_dropped=dropped,
        n_effective=None if w is None else n,
        notes=notes,
    )


@records_seed
def compare_means(
    x,
    y=None,
    *,
    prior="reference",
    labels=None,
    equal_var: bool = False,
    paired: bool = False,
    log: bool = False,
    unit: str = "",
    threshold: float | None = None,
    pool: bool = False,
    bf_prior="conventional",
    weights=None,
    nan_policy: str = "omit",
    n_draws: int | None = None,
    seed="unset",
    by=None,
    data=None,
) -> Result:
    """Compare the averages of two or more groups.

    With ``equal_var=False`` (the default) this is the Behrens-Fisher problem:
    each group's mean has an exact Student-t posterior, and their difference is
    obtained by drawing from both and subtracting. Welch's test already makes
    the same unequal-variance assumption on the frequentist side, so the two
    halves of the output are answering questions about the same model.

    With ``equal_var=True`` the difference itself has a closed-form Student-t
    posterior and no sampling is needed at all.

    A normal prior on the difference, ``prior=(mean, sd)``, is combined with
    the data on a fine grid.

    With ``paired=True`` the two samples are two measurements on the same
    units, and the analysis is of the within-pair differences: an exact
    Student-t posterior for their average, paired with the paired t-test.

    Parameters
    ----------
    x, y : array_like, mapping, sequence of array_like, or str
        The two samples, or the names of two columns in ``data``. The
        difference is oriented as ``y - x``. Leave ``y`` out and pass ``by=``
        instead for data in long format, or pass ``x`` alone as a
        ``{name: values}`` mapping or a sequence of samples, one per group.
        With three or more groups the headline is the spread between the
        highest and the lowest average, and ``.pairwise()`` compares every
        pair; the two-group options (``paired``, ``equal_var``, ``log``,
        ``prior``, ``bf_prior``) do not apply.
    prior : 'reference', tuple, or NormalPrior, default 'reference'
        Prior on the difference, ``y - x``. ``'reference'`` is flat. A
        ``(mean, sd)`` pair, in the units of the data, is a normal prior:
        ``(0, 5)`` says a difference beyond about ten either way was
        unlikely. With ``log=True`` the pair is on the log scale, so
        ``(0, 0.2)`` says a ratio beyond about 0.67 or 1.5 was unlikely.
    labels : sequence of str, optional
        Group names. Defaults to the column names or group labels when there
        are any, otherwise ``('group 1', 'group 2')``.
    equal_var : bool, default False
        Pool the variances. Off by default, because assuming two groups have
        identical spread is an assumption people make out of habit rather than
        belief. Has no meaning for paired data.
    paired : bool, default False
        Treat ``x[i]`` and ``y[i]`` as two measurements on the same unit --
        the same intersection before and after, the same tract in two years.
        Pairs with either value missing are dropped. Pairing removes the
        variation between units that both measurements share, and the summary
        says how much narrower that makes the interval.
    log : bool, default False
        Compare on the log scale and report the ratio of typical
        (geometric-mean) values, ``y`` over ``x``. For skewed, strictly
        positive data such as prices or incomes, where "B is 1.3 times A" is
        both the better-behaved analysis and the better sentence.
    unit : str, optional
        Display unit for the difference. Ignored with ``log=True``, where the
        answer is a ratio.
    threshold : float, optional
        The value the reported probability is measured against. With two
        groups it is also the null for the t-test and the Bayes factor, and
        defaults to no difference: 0, or a ratio of 1 with ``log=True``. With
        three or more groups it is the spread, defaulting to 0.
    pool : bool, default False
        With three or more groups, partially pool the group averages, pulling
        each toward the overall average in proportion to how noisy it is. How
        far to pull is learned from the groups, with its uncertainty carried
        into every interval.
    bf_prior : str, float, or EffectSizePrior, default 'conventional'
        Cauchy prior on standardized effect size, used by the Bayes factor
        only.
    weights : array_like, str, or pair, optional
        Survey weights. With ``by=`` or ``paired=True``, one weight per row,
        or the name of a column of them in ``data``; with ``x`` and ``y`` as
        two samples, a pair ``(x_weights, y_weights)``. Each group's weighted
        mean and spread enter its posterior with its effective sample size.
        See :mod:`bayesplain.core.weights`.
    nan_policy : {'omit', 'raise'}, default 'omit'
        Whether to drop missing values and rows missing a group, which the
        result reports, or to raise an error.
    n_draws : int, optional
        Number of draws. Defaults to the package setting.
    seed : int or None, optional
        Seed for the draws.
    by : array_like or str, optional
        Group labels splitting ``x`` into two or more groups, for data in long
        format, e.g. ``compare_means("value", by="district", data=df)``. The
        groups are taken in sorted order of their labels, so with two groups
        the difference is second minus first.
    data : data frame, optional
        Where to look up ``x``, ``y`` and ``by`` when they are column names.

    Returns
    -------
    Result
        Call ``.summary()`` for the full report.

    Examples
    --------
    >>> import numpy as np, bayesplain as bp
    >>> rng = np.random.default_rng(0)
    >>> a, b = rng.normal(30, 8, 60), rng.normal(34, 11, 55)
    >>> res = bp.compare_means(a, b, labels=["Route A", "Route B"], unit="minutes")
    >>> res.probability(">", 0) > 0.9
    True

    The same twelve intersections, measured before and after a signal
    retiming. Every one improved a little, but the intersections differ from
    each other far more than that, so only the paired analysis can see it:

    >>> before = np.array([41, 55, 38, 62, 47, 51, 36, 58, 44, 49, 53, 40.0])
    >>> after = before - np.array([3, 2, 4, 1, 3, 2, 5, 2, 3, 4, 2, 3.0])
    >>> paired = bp.compare_means(before, after, paired=True)
    >>> round(paired.probability("<", 0), 3)
    1.0
    >>> round(bp.compare_means(before, after).probability("<", 0), 2)
    0.77
    """
    groups = _several_groups(x, y, by, data)
    if groups:
        two_only = {
            "prior": not (isinstance(prior, str) and prior == "reference"),
            "equal_var": equal_var,
            "paired": paired,
            "log": log,
            "bf_prior": not (isinstance(bf_prior, str) and bf_prior == "conventional"),
        }
        given = [name for name, on in two_only.items() if on]
        if given:
            raise ValueError(
                f"{', '.join(given)} applies to two groups, but the data have "
                f"{groups} groups."
            )
        return compare_several_means(
            x,
            by,
            labels=labels,
            pool=pool,
            threshold=0.0 if threshold is None else threshold,
            unit=unit,
            weights=weights,
            nan_policy=nan_policy,
            n_draws=n_draws,
            seed=seed,
            data=data,
        )
    if pool:
        raise ValueError("pool=True needs three or more groups, but the data have two.")
    if y is None and by is None and _is_group_collection(x):
        if hasattr(x, "items"):
            if labels is None:
                labels = [str(key) for key in x]
            x, y = list(x.values())
        else:
            x, y = x
    x, x_name = column(x, data, "x")
    check_nan_policy(nan_policy)
    unlabeled = 0
    wx = wy = wp = None
    if by is not None:
        if y is not None:
            raise ValueError("pass either y or by=, not both.")
        if paired:
            raise ValueError(
                "paired=True needs the two measurements side by side, as x and "
                "y columns; by= splits one column into independent groups."
            )
        keys, by_name = column(by, data, "by")
        unlabeled = n_missing(keys)
        if weights is None:
            names, samples = split_by(x, keys, by_name)
        else:
            w_all = read_weights(weights, data, int(np.size(x)))
            names, index = split_by(np.arange(np.size(x)), keys, by_name)
            values = np.asarray(x, dtype=float).ravel()
            samples = [values[i] for i in index]
            weight_split = [w_all[i] for i in index]
        if len(names) != 2:
            raise ValueError(
                f"by= must split the data into two or more groups, but it gives "
                f"{len(names)}: {', '.join(names[:8])}."
            )
        x, y = samples
        if weights is not None:
            wx, wy = weight_split
        if labels is None:
            labels = names
    else:
        if y is None:
            raise ValueError(
                "compare_means needs a second sample y, by= to split x into "
                "groups, or x as a mapping or sequence of groups."
            )
        y, y_name = column(y, data, "y")
        if labels is None and x_name and y_name:
            labels = (x_name, y_name)
        if weights is not None and paired:
            wp = read_weights(weights, data, int(np.size(x)))
        elif weights is not None:
            if not (isinstance(weights, (tuple, list)) and len(weights) == 2):
                raise ValueError(
                    "weights= for two samples must be a pair, (x_weights, y_weights)."
                )
            wx = read_weights(weights[0], data, int(np.size(x)))
            wy = read_weights(weights[1], data, int(np.size(y)))
    if paired and equal_var:
        raise ValueError(
            "equal_var does not apply to paired=True, which analyzes the "
            "within-pair differences as one sample."
        )
    if labels is None:
        labels = ("group 1", "group 2")
    labels = tuple(str(item) for item in labels)
    if len(labels) != 2:
        raise ValueError(f"labels needs exactly two names, got {len(labels)}.")

    if paired:
        a = np.asarray(x, dtype=float).ravel()
        b = np.asarray(y, dtype=float).ravel()
        if a.size != b.size:
            raise ValueError(
                f"paired=True needs one y for every x, but x has {a.size} values "
                f"and y has {b.size}."
            )
        keep = np.isfinite(a) & np.isfinite(b)
        if wp is not None:
            keep &= np.isfinite(wp)
            wp = wp[keep]
        dropped = int((~keep).sum())
        a, b = a[keep], b[keep]
    elif wx is None:
        a, b = _finite(x), _finite(y)
        dropped = (
            np.asarray(x, dtype=float).size
            + np.asarray(y, dtype=float).size
            - a.size
            - b.size
        )
    else:
        raw_a = np.asarray(x, dtype=float).ravel()
        raw_b = np.asarray(y, dtype=float).ravel()
        keep_a = np.isfinite(raw_a) & np.isfinite(wx)
        keep_b = np.isfinite(raw_b) & np.isfinite(wy)
        a, b, wa, wb = raw_a[keep_a], raw_b[keep_b], wx[keep_a], wy[keep_b]
        dropped = int((~keep_a).sum() + (~keep_b).sum())
    dropped += unlabeled
    enforce_nan_policy(nan_policy, dropped)
    if log:
        a, b = _positive(a, "x"), _positive(b, "y")
    reference = _comparison_reference(threshold, log)
    delta0 = float(np.log(reference)) if log else reference

    resolved = priors.resolve_location(prior)
    bf_resolved = priors.resolve_effect_size(bf_prior)
    n_draws = get_draws() if n_draws is None else int(n_draws)
    rng = make_rng(seed)

    if paired:
        return _compare_paired(
            a,
            b,
            resolved,
            bf_resolved,
            labels,
            log,
            unit,
            n_draws,
            seed,
            rng,
            dropped=dropped,
            weights=wp,
            reference=reference,
        )

    weighted = wx is not None
    cases = int(a.size + b.size)
    if weighted:
        n1, mean1, sd1 = weights_core.weighted_mean_sd(a, wa)
        n2, mean2, sd2 = weights_core.weighted_mean_sd(b, wb)
    else:
        n1, mean1, sd1 = normal_t.summarise(a, "x")
        n2, mean2, sd2 = normal_t.summarise(b, "y")
    post1 = normal_t.mean_posterior(n1, mean1, sd1)
    post2 = normal_t.mean_posterior(n2, mean2, sd2)
    check = (
        None
        if weighted
        else _normal_check(
            {labels[0]: np.exp(a) if log else a, labels[1]: np.exp(b) if log else b},
            [(n1, mean1, sd1), (n2, mean2, sd2)],
            resolved,
            log=log,
            pooled=equal_var,
            target=lambda mus: mus[1] - mus[0],
        )
    )

    if equal_var:
        posterior = normal_t.pooled_difference_posterior(n1, mean1, sd1, n2, mean2, sd2)
        draws, posterior = _draw(
            posterior,
            posterior.logpdf,
            mean2 - mean1,
            _spread(posterior),
            resolved,
            n_draws,
            rng,
        )
    elif resolved.flat:
        posterior = None  # difference of two Student-t has no closed form
        draws = normal_t.difference_draws(
            n1, mean1, sd1, n2, mean2, sd2, size=n_draws, rng=rng
        )
    else:
        draws, posterior = _draw(
            None,
            normal_t.difference_log_density(post1, post2),
            mean2 - mean1,
            float(np.hypot(_spread(post1), _spread(post2))),
            resolved,
            n_draws,
            rng,
        )

    twin = (
        frequentist.weighted_two_means(a, wa, b, wb, equal_var=equal_var, delta0=delta0)
        if weighted
        else frequentist.two_means(a, b, equal_var=equal_var, delta0=delta0)
    )
    n_effective = n1 * n2 / (n1 + n2)
    log_bf10 = normal_t.log_bayes_factor_ttest(
        twin.statistic,
        n_effective=n_effective,
        df=n1 + n2 - 2,
        scale=bf_resolved.scale,
    )

    notes = [note for note in [_missing_note(dropped, cases)] if note]
    if weighted:
        notes.append(_weighting_note(cases, n1 + n2))
    if min(n1, n2) < 15:
        notes.append(
            f"The smaller group has {min(n1, n2)} observations; the interval "
            f"assumes roughly normal {'logged ' if log else ''}data."
        )
    spread_ratio = max(sd1, sd2) / min(sd1, sd2)
    if equal_var and spread_ratio > 2:
        notes.append(
            f"The groups' standard deviations differ by a factor of "
            f"{spread_ratio:.1f}, which equal_var=True ignores."
        )

    def _refit(spec, bf_spec=None):
        return compare_means(
            x,
            y,
            weights=(wx, wy) if weighted else None,
            prior=prior if spec is OWN_PRIOR else spec,
            labels=labels,
            equal_var=equal_var,
            log=log,
            unit=unit,
            threshold=threshold,
            bf_prior=bf_resolved if bf_spec is None else bf_spec,
            n_draws=n_draws,
            seed=seed,
        )

    ladder = priors.location_ladder(
        delta0, float(np.sqrt((sd1**2 + sd2**2) / 2.0)), "" if log else unit
    )

    def _effects():
        rng_effect = make_rng(seed)
        size = _effect_draws(resolved, n_draws)
        if equal_var:
            df = n1 + n2 - 2
            pooled = np.sqrt(((n1 - 1) * sd1**2 + (n2 - 1) * sd2**2) / df)
            scale = pooled * np.sqrt(df / rng_effect.chisquare(df, size=size))
            mu1 = rng_effect.normal(mean1, scale / np.sqrt(n1))
            mu2 = rng_effect.normal(mean2, scale / np.sqrt(n2))
        else:
            mu1, s1 = _mean_and_spread(n1, mean1, sd1, size, rng_effect)
            mu2, s2 = _mean_and_spread(n2, mean2, sd2, size, rng_effect)
            scale = np.sqrt((s1**2 + s2**2) / 2.0)
        delta = mu2 - mu1
        keep = _under_prior(delta, resolved, rng_effect, n_draws)
        name = "standardized difference (Cohen's d)"
        name += " (log scale)" if log else ""
        return [(name, (delta / scale)[keep])]

    if equal_var:
        model = (
            "normal likelihoods for the two groups with one shared standard "
            "deviation, and the reference prior on the averages and that "
            "standard deviation"
        )
    else:
        model = (
            "independent normal likelihoods for the two groups, each with its "
            "own standard deviation, and the reference prior on each group's "
            "average and standard deviation"
        )
    if log:
        model = model.replace("the two groups", "the two groups' logged values")
    if not resolved.flat:
        model += f", with {_prior_phrase(resolved)} on the difference"
    components = {
        f"{labels[0]} (n={n1})": post1,
        f"{labels[1]} (n={n2})": post2,
    }
    if log:
        return _ratio_result(
            draws=np.exp(draws),
            twin=_exp_twin(
                twin,
                " on the log scale",
                "the two groups' typical values were identical"
                if reference == 1
                else f"the ratio of typical values were exactly {reference:g}",
            ),
            log_bf10=log_bf10,
            resolved=resolved,
            bf_resolved=bf_resolved,
            ladder=ladder,
            labels=labels,
            unit=unit,
            components={
                name: np.exp(post.rvs(size=n_draws, random_state=rng))
                for name, post in components.items()
            },
            refit=_refit,
            n_draws=n_draws,
            n=cases,
            n_dropped=dropped,
            n_effective=n1 + n2 if weighted else None,
            notes=notes,
            welch=not equal_var,
            model=model,
            effects=_effects,
            predictive=check,
            no_check_reason=_NO_WEIGHTED_CHECK,
            reference=reference,
        )

    return Result(
        quantity=f"difference in average ({labels[1]} − {labels[0]})",
        draws=draws,
        posterior=posterior,
        prior=resolved,
        subject="difference in averages",
        analysis="compare_means",
        frequentist=twin,
        log_bf10=log_bf10,
        bf_alternative="a difference",
        bf_caveat=_bf_caveat(
            bf_resolved,
            "H0: equal averages; H1: different averages"
            if reference == 0
            else f"H0: difference = {reference:g}; H1: difference ≠ {reference:g}",
            welch=not equal_var,
        ),
        unit=unit,
        display_scale=1.0,
        decimals=2,
        direction_reference=reference,
        higher_label=labels[1],
        lower_label=labels[0],
        components=components,
        component_axis=f"average for each group ({unit})" if unit else "group average",
        refit=_refit,
        prior_ladder=ladder,
        bf_prior=bf_resolved,
        bf_prior_ladder=priors.EFFECT_SENSITIVITY_LADDER,
        model=model,
        effects=_effects,
        predictive=check,
        no_check_reason=_NO_WEIGHTED_CHECK,
        n_draws=n_draws,
        n=cases,
        n_dropped=dropped,
        n_effective=n1 + n2 if weighted else None,
        notes=notes,
    )


def _compare_paired(
    a,
    b,
    resolved,
    bf_resolved,
    labels,
    log,
    unit,
    n_draws,
    seed,
    rng,
    dropped: int = 0,
    weights=None,
    reference: float = 0.0,
):
    """Paired comparison: one posterior for the average difference."""
    delta0 = float(np.log(reference)) if log else reference
    differences = b - a
    cases = int(differences.size)
    if weights is None:
        n, mean_d, sd_d = normal_t.summarise(
            differences, "the within-pair differences (y − x)"
        )
    else:
        n, mean_d, sd_d = weights_core.weighted_mean_sd(differences, weights)
    posterior = normal_t.mean_posterior(n, mean_d, sd_d)
    check = (
        None
        if weights is not None
        else _normal_check(
            {"difference (log scale)" if log else "difference": differences},
            [(n, mean_d, sd_d)],
            resolved,
            log=False,
        )
    )
    draws, posterior = _draw(
        posterior,
        posterior.logpdf,
        mean_d,
        _spread(posterior),
        resolved,
        n_draws,
        rng,
    )
    if weights is None:
        twin = frequentist.paired_means(a, b, delta0=delta0)
    else:
        twin = replace(
            frequentist.weighted_one_mean(differences, weights, mu0=delta0),
            test="paired t-test at Kish's effective sample size",
            null_statement="the average within-pair difference were exactly "
            + ("zero" if delta0 == 0 else f"{delta0:g}"),
        )
    log_bf10 = normal_t.log_bayes_factor_ttest(
        twin.statistic, n_effective=n, df=n - 1, scale=bf_resolved.scale
    )

    notes = [_pairing_note(a, b, twin, log)]
    missing = _missing_note(dropped, cases, "incomplete pairs")
    if missing:
        notes.append(missing)
    if weights is not None:
        notes.append(_weighting_note(cases, n))
    if n < 15:
        shown = f"{n}" if weights is None else f"{n:,.1f} effective"
        notes.append(
            f"Only {shown} pairs; the interval assumes roughly normal "
            "within-pair differences."
        )

    # Each group's own average, for the components plot. These are wide and
    # overlapping whenever units differ a lot from each other, which is the
    # picture that shows why pairing matters.
    components = {}
    for name, sample in zip(labels, (a, b), strict=True):
        if sample.size >= 2 and np.ptp(sample) > 0:
            m, sd = float(sample.mean()), float(sample.std(ddof=1))
            components[f"{name} (n={n})"] = normal_t.mean_posterior(n, m, sd)

    def _refit(spec, bf_spec=None):
        return _compare_paired(
            a,
            b,
            resolved if spec is OWN_PRIOR else priors.resolve_location(spec),
            bf_resolved if bf_spec is None else priors.resolve_effect_size(bf_spec),
            labels,
            log,
            unit,
            n_draws,
            seed,
            make_rng(seed),
            weights=weights,
            reference=reference,
        )

    ladder = priors.location_ladder(delta0, sd_d, "" if log else unit)

    def _effects():
        rng_effect = make_rng(seed)
        size = _effect_draws(resolved, n_draws)
        mu, sigma = _mean_and_spread(n, mean_d, sd_d, size, rng_effect)
        keep = _under_prior(mu, resolved, rng_effect, n_draws)
        name = "standardized within-pair difference (d_z)"
        name += " (log scale)" if log else ""
        return [(name, (mu / sigma)[keep])]

    model = _model("average within-pair difference", resolved, log).replace(
        "a normal likelihood", "a normal likelihood for the within-pair differences"
    )
    if log:
        return _ratio_result(
            draws=np.exp(draws),
            twin=_exp_twin(
                twin,
                " on the log scale",
                f"the typical within-pair ratio were exactly {reference:g}",
            ),
            log_bf10=log_bf10,
            resolved=resolved,
            bf_resolved=bf_resolved,
            ladder=ladder,
            labels=labels,
            unit=unit,
            components={
                name: np.exp(post.rvs(size=n_draws, random_state=rng))
                for name, post in components.items()
            },
            refit=_refit,
            n_draws=n_draws,
            n=cases,
            n_dropped=dropped,
            n_effective=None if weights is None else n,
            notes=notes,
            paired=True,
            model=model,
            effects=_effects,
            predictive=check,
            no_check_reason=_NO_WEIGHTED_CHECK,
            reference=reference,
        )

    return Result(
        quantity=f"average within-pair difference ({labels[1]} − {labels[0]})",
        draws=draws,
        posterior=posterior,
        prior=resolved,
        subject="average difference",
        analysis="compare_means",
        frequentist=twin,
        log_bf10=log_bf10,
        bf_alternative="a difference",
        bf_caveat=_bf_caveat(
            bf_resolved,
            f"H0: average within-pair difference = {reference:g}; "
            f"H1: difference ≠ {reference:g}",
        ),
        unit=unit,
        display_scale=1.0,
        decimals=2,
        direction_reference=reference,
        higher_label=labels[1],
        lower_label=labels[0],
        components=components,
        component_axis=f"average for each group ({unit})" if unit else "group average",
        refit=_refit,
        prior_ladder=ladder,
        bf_prior=bf_resolved,
        bf_prior_ladder=priors.EFFECT_SENSITIVITY_LADDER,
        model=model,
        effects=_effects,
        predictive=check,
        no_check_reason=_NO_WEIGHTED_CHECK,
        n_draws=n_draws,
        n=cases,
        n_dropped=dropped,
        n_effective=None if weights is None else n,
        notes=notes,
    )


def _pairing_note(a, b, paired_twin, log) -> str:
    """Say how much the pairing bought, against an unpaired analysis."""
    unpaired = frequentist.two_means(a, b)
    width_paired = paired_twin.interval[1] - paired_twin.interval[0]
    width_unpaired = unpaired.interval[1] - unpaired.interval[0]
    scale = "log-scale " if log else ""
    if width_paired < width_unpaired:
        return (
            f"Pairing narrows the {scale}interval by a factor of "
            f"{width_unpaired / width_paired:.1f} relative to an unpaired analysis."
        )
    return (
        "Pairing does not narrow the interval; the paired measurements are not "
        "positively correlated."
    )


def _ratio_result(
    *,
    draws,
    twin,
    log_bf10,
    resolved,
    bf_resolved,
    ladder,
    labels,
    unit,
    components,
    refit,
    n_draws,
    notes,
    n=None,
    n_dropped=0,
    n_effective=None,
    paired=False,
    welch=False,
    model="",
    effects=None,
    predictive=None,
    no_check_reason="",
    reference: float = 1.0,
):
    """Assemble a log-scale comparison, reported as a ratio of typical values."""
    what = "typical within-pair ratio" if paired else "ratio of typical values"
    return Result(
        quantity=f"{what} ({labels[1]} ÷ {labels[0]}, geometric means)",
        draws=draws,
        posterior=None,
        prior=_log_view(resolved),
        subject=what,
        analysis="compare_means",
        frequentist=twin,
        log_bf10=log_bf10,
        bf_alternative="a difference",
        bf_caveat=_bf_caveat(
            bf_resolved,
            "On the log scale, H0: equal typical values; H1: different typical values"
            if reference == 1
            else f"H0: ratio = {reference:g}; H1: ratio ≠ {reference:g}",
            welch=welch,
        ),
        unit="times",
        display_scale=1.0,
        decimals=2,
        direction_reference=reference,
        higher_label=labels[1],
        lower_label=labels[0],
        components=components,
        component_axis=(
            f"typical value for each group ({unit})" if unit else "typical value"
        ),
        refit=refit,
        prior_ladder=ladder,
        bf_prior=bf_resolved,
        bf_prior_ladder=priors.EFFECT_SENSITIVITY_LADDER,
        model=model,
        effects=effects,
        predictive=predictive,
        no_check_reason=no_check_reason,
        n_draws=n_draws,
        n=n,
        n_dropped=n_dropped,
        n_effective=n_effective,
        notes=notes,
    )


def _estimate_mean_by(
    x,
    *,
    by,
    pool,
    prior,
    threshold,
    label,
    unit,
    log,
    bf_prior,
    weights,
    nan_policy,
    n_draws,
    seed,
    data,
):
    """Estimate an average for every unit, and the average over all of them."""
    from ._units import mean_quantiles, unit_table

    if weights is not None or log:
        raise ValueError(
            "by= estimates each unit's average on the original scale without "
            "weights; weights= and log=True are not available with it."
        )
    check_nan_policy(nan_policy)
    values, name = column(x, data, "x")
    keys, by_name = column(by, data, "by")
    values = np.asarray(values, dtype=float).ravel()
    dropped = n_missing(np.where(np.isfinite(values), values, np.nan), keys)
    enforce_nan_policy(nan_policy, dropped)
    names, samples = split_by(values, keys, by_name)
    samples = [s[np.isfinite(s)] for s in samples]
    small = [
        nm for nm, s in zip(names, samples, strict=True) if s.size < 2 or np.ptp(s) == 0
    ]
    if small:
        raise ValueError(
            f"{len(small)} unit(s) have fewer than two distinct values, so "
            f"their spread cannot be estimated: {', '.join(small[:5])}"
            + (", ..." if len(small) > 5 else "")
            + "."
        )
    k = len(names)
    if k < 2:
        raise ValueError(f"by= gives {k} unit; estimate_mean() alone does that.")
    if pool and k < 3:
        raise ValueError("pool=True needs at least three units.")
    summaries = [
        normal_t.summarise(s, nm) for s, nm in zip(samples, names, strict=True)
    ]
    sizes = np.array([item[0] for item in summaries], dtype=float)
    means = np.array([item[1] for item in summaries], dtype=float)
    sds = np.array([item[2] for item in summaries], dtype=float)
    pooling = (
        hierarchical.shrink(means, sds / np.sqrt(sizes), df=sizes - 1) if pool else None
    )
    every = np.concatenate(samples)
    result = estimate_mean(
        every,
        prior=prior,
        threshold=threshold,
        label=label or name or "",
        unit=unit,
        bf_prior=bf_prior,
        n_draws=n_draws,
        seed=seed,
    )
    subject = f"average {label or name or ''}".strip()
    result.quantity = (
        f"{subject} over all {k:,} units (from {every.size:,} observations)"
    )
    result.n_dropped = dropped
    notes = [note for note in [_missing_note(dropped, every.size)] if note]
    notes.append(f"One estimate for each of {k:,} units, in .groups().")
    if pooling is not None:
        notes.append(
            "Partially pooled toward the typical unit, noisier units further; "
            f"the median unit keeps {np.median(pooling['weights']):.0%} of its "
            "own average."
        )
    result.notes = tuple(notes) + tuple(result.notes)
    result.pooling = pooling
    result.group_names = names
    result.groups = unit_table(
        names,
        sizes,
        lambda level: mean_quantiles(
            sizes, means, sds, pooling, level, lambda: make_rng(seed)
        ),
        None if pooling is None else pooling["weights"],
        "Equal-tailed intervals"
        + (", from 10,000 draws per unit." if pooling is not None else "; exact."),
    )
    return result
