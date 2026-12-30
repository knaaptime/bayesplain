"""Estimating rates, and comparing rates between two groups.

These two functions cover a large share of what an introductory course
actually needs, and they are the mathematically easiest part of the package:
everything here is closed form, and the only sampling is drawing from two
exactly-known distributions in order to subtract them.

The frequentist counterparts are the sample proportion with its standard error
(week 2) and the two-proportion z / chi-square test (week 4).
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from scipy import stats

from . import frequentist, priors
from ._config import get_draws, make_rng, records_seed
from ._frame import (
    _present,
    binary,
    binary_by,
    check_nan_policy,
    column,
    enforce_nan_policy,
    levels,
    n_missing,
    read_weights,
)
from ._sequence import attach_sequence
from .core import beta_binomial, hierarchical, two_rates
from .core import weights as weights_core
from .result import (
    OWN_PRIOR,
    Prediction,
    Result,
    _missing_note,
    _prior_phrase,
    _weighting_note,
)

__all__ = ["estimate_proportion", "compare_proportions"]

_ESTIMANDS = {
    "difference": (0.0, 100.0, "percentage points", 1),
    "risk_ratio": (1.0, 1.0, "times", 2),
    "odds_ratio": (1.0, 1.0, "times", 2),
}


# ---------------------------------------------------------------------------
# One rate
# ---------------------------------------------------------------------------


@records_seed
def estimate_proportion(
    successes,
    n=None,
    *,
    prior="uninformed",
    threshold: float | None = None,
    bf_prior=None,
    label: str = "",
    step: int | None = None,
    weights=None,
    by=None,
    pool: bool = False,
    nan_policy: str = "omit",
    n_draws: int | None = None,
    seed="unset",
    data=None,
) -> Result:
    """Estimate one unknown rate from counts, or one for each of many units.

    The posterior is exact. With a ``Beta(a, b)`` prior and ``successes`` out of
    ``n``, it is ``Beta(a + successes, b + n - successes)`` -- conjugacy means
    observing data just adds counts to the two shape parameters, so there is
    nothing to approximate and nothing to converge.

    Parameters
    ----------
    successes : int, array_like, or str
        Number of cases with the attribute of interest. Or leave out ``n`` and
        pass the yes/no outcomes themselves, one per case, or the name of a
        column of them in ``data``; missing values are dropped.
    n : int, optional
        Number of cases examined.
    prior : str, tuple, or BetaPrior, default 'uninformed'
        A preset name, an ``(a, b)`` pair, or the result of
        ``bayesplain.priors.from_previous_study(...)``. See
        :func:`bayesplain.priors.describe`.
    threshold : float, optional
        The rate to compare against: the null value for the frequentist test,
        the threshold for the reported probability, and the point null for
        the Bayes factor. Defaults to 0.5; set a policy-relevant number
        whenever one exists. A plot marks it only when it is given.
    bf_prior : str, tuple, or BetaPrior, optional
        The Beta prior on the rate under the alternative, used by the Bayes
        factor only, in the forms ``prior`` takes. Defaults to ``prior``.
    label : str, optional
        What is being counted, e.g. ``"collisions involving alcohol"``.
        Defaults to the column name when ``successes`` names one.
    step : int, optional
        With the yes/no outcomes in the order observed, also estimate the
        rate after every ``step`` of them: ``.sequence()`` tabulates each
        estimate and interval, and ``.plot_sequence()`` draws the interval
        narrowing as the outcomes accumulate.
    weights : array_like or str, optional
        Survey weights, one per case, or the name of a column of them in
        ``data``; the outcomes must then be given case by case. The weighted
        share enters the posterior with Kish's effective sample size in place
        of the number of cases. See :mod:`bayesplain.core.weights`.
    by : array_like or str, optional
        Units to estimate the rate for, one at a time: with yes/no outcomes,
        each case's unit; with ``successes`` and ``n`` as counts, each count's
        unit. The headline is then the rate over all units together, and
        ``.groups()`` holds one row per unit.
    pool : bool, default False
        With ``by=`` and three or more units, partially pool the units'
        rates: learn how much units like these differ, and pull each toward
        the typical unit in proportion to how little data it rests on. The
        small-area estimate for a set of tracts.
    nan_policy : {'omit', 'raise'}, default 'omit'
        For outcomes given case by case, whether to drop missing ones, which
        the result reports, or to raise an error.
    n_draws : int, optional
        Draws to take for derived quantities. Defaults to the package setting.
    seed : int or None, optional
        Seed for those draws. Defaults to the package seed, so that a whole
        class sees identical digits.
    data : data frame, optional
        Where to look ``successes`` up when it is a column name.

    Returns
    -------
    Result
        Call ``.summary()`` for the full report, and ``.predict(n=...)`` for a
        forecast of the successes among the next ``n`` cases.

    Examples
    --------
    >>> import bayesplain as bp
    >>> res = bp.estimate_proportion(successes=34, n=220, threshold=0.10)
    >>> round(res.point(), 4)
    0.1566
    >>> round(res.probability(">", 0.10), 3)
    0.996

    From the yes/no outcomes themselves, missing ones dropped:

    >>> bp.estimate_proportion([True, False, None, True, True]).quantity
    'rate (3 of 4)'

    Notes
    -----
    The 95% equal-tailed credible interval here will land very close to a
    Wilson score confidence interval on the same data. That is worth showing
    students explicitly: the two frameworks often produce nearly the same
    *numbers* while licensing very different *sentences*, so the choice between
    them is rarely about arithmetic.
    """
    given = threshold
    threshold = 0.5 if threshold is None else threshold
    if by is not None and bf_prior is not None:
        raise ValueError("bf_prior applies to a single rate, not to one rate per unit.")
    if step is not None and (n is not None or weights is not None or by is not None):
        raise ValueError(
            "step needs the yes/no outcomes in the order observed, without n, "
            "weights, or by."
        )
    if by is not None:
        return _estimate_proportion_by(
            successes,
            n,
            by=by,
            pool=pool,
            prior=prior,
            threshold=threshold,
            weights=weights,
            nan_policy=nan_policy,
            n_draws=n_draws,
            seed=seed,
            data=data,
        )
    if pool:
        raise ValueError("pool=True needs by=, naming the units to pool across.")
    successes, name = column(successes, data, "successes")
    name = label or name
    check_nan_policy(nan_policy)
    dropped = 0
    if weights is not None and n is not None:
        raise ValueError(
            "weights= needs one outcome per case: pass the yes/no outcomes, "
            "not a count and n."
        )
    w = read_weights(weights, data, int(np.size(successes)))
    cases = share = None
    if w is not None:
        raw = np.asarray(successes, dtype=object).ravel()
        keep = _present(raw) & np.isfinite(w)
        dropped = int((~keep).sum())
        enforce_nan_policy(nan_policy, dropped)
        outcomes, w = binary(raw[keep]), w[keep]
        share, n_effective = weights_core.weighted_share(outcomes, w)
        cases = int(outcomes.size)
        successes, n = share * n_effective, n_effective
    elif n is None:
        if np.ndim(successes) == 0:
            raise ValueError(
                "estimate_proportion() needs n, the number of cases, or the yes/no "
                "outcomes themselves in place of a count."
            )
        raw = np.size(successes)
        outcomes = binary(successes)
        dropped = raw - outcomes.size
        enforce_nan_policy(nan_policy, dropped)
        successes, n = int(outcomes.sum()), int(outcomes.size)
    whole = w is None
    successes, n = beta_binomial.validate_counts(successes, n, whole=whole)
    resolved = priors.resolve_proportion(prior)
    bf_resolved = resolved if bf_prior is None else priors.resolve_proportion(bf_prior)
    n_draws = get_draws() if n_draws is None else int(n_draws)
    rng = make_rng(seed)

    post = beta_binomial.posterior(successes, n, resolved.a, resolved.b, whole=whole)
    draws = post.rvs(size=n_draws, random_state=rng)

    if not 0.0 < threshold < 1.0:
        raise ValueError(
            f"threshold must be strictly between 0 and 1, got {threshold}. It "
            "is a rate to compare against, e.g. 0.10 for 10%."
        )

    log_bf10 = beta_binomial.log_bayes_factor_point_null(
        successes, n, p0=threshold, a=bf_resolved.a, b=bf_resolved.b, whole=whole
    )
    if whole:
        twin = frequentist.one_proportion(successes, n, p0=threshold)
    else:
        twin = frequentist.weighted_one_proportion(share, n, p0=threshold)

    total = n
    shown = f"{n:,}" if whole else f"{n:,.1f} effective"
    notes = [note for note in [_missing_note(dropped, cases or n)] if note]
    if not whole:
        notes.append(_weighting_note(cases, n))
    if n < 30:
        notes.append(f"Only {shown} observations, so the prior carries visible weight.")
    if successes in (0, n):
        notes.append(
            f"All {shown} observations fall in one category; a Wald interval "
            "would have zero width."
        )

    def _predictor(n: int = 100) -> Prediction:
        n_new = int(n)
        if n_new < 1 or n_new != n:
            raise ValueError(f"n must be a positive whole number of cases, got {n}.")
        forecast = stats.betabinom(
            n_new, resolved.a + successes, resolved.b + total - successes
        )
        return Prediction(
            what=f"number of successes in the next {n_new:,} cases",
            dist=forecast,
            plug_in=stats.binom(n_new, successes / total),
            discrete=True,
        )

    def _refit(spec):
        if not whole:
            return estimate_proportion(
                outcomes,
                weights=w,
                prior=spec,
                threshold=threshold,
                bf_prior=bf_prior,
                label=name or "",
                n_draws=n_draws,
                seed=seed,
            )
        return estimate_proportion(
            successes,
            n,
            prior=spec,
            threshold=threshold,
            bf_prior=bf_prior,
            label=name or "",
            n_draws=n_draws,
            seed=seed,
        )

    result = Result(
        quantity=(
            (f"weighted rate of {name}" if name else "weighted rate")
            + f" ({cases:,} cases)"
            if not whole
            else f"rate of {name} ({successes:,} of {n:,})"
            if name
            else f"rate ({successes:,} of {n:,})"
        ),
        draws=draws,
        posterior=post,
        prior=resolved,
        subject="rate",
        analysis="estimate_proportion",
        frequentist=twin,
        log_bf10=log_bf10,
        bf_caveat=(
            f"H0: rate = {threshold:.4g}; H1: rate \u2260 {threshold:.4g}, "
            f"under {_prior_phrase(bf_resolved)} "
            f"({'prior' if bf_prior is None else 'bf_prior'}={bf_resolved.name!r})."
        ),
        bf_prior=None if bf_prior is None else bf_resolved,
        unit="%",
        display_scale=100.0,
        decimals=1,
        direction_reference=threshold,
        threshold=given,
        components={f"rate ({successes}/{n})" if whole else "weighted rate": post},
        component_axis="rate (%)",
        component_scale=100.0,
        predictor=_predictor,
        refit=_refit,
        prior_ladder=priors.SENSITIVITY_LADDER,
        model=(f"a binomial likelihood and {_prior_phrase(resolved)} on the rate"),
        effects=lambda: [
            ("difference from the threshold (points)", (draws - threshold) * 100),
            ("ratio to the threshold", draws / threshold),
        ],
        n_draws=n_draws,
        n=n if whole else cases,
        n_dropped=dropped,
        n_effective=None if whole else n,
        notes=notes,
    )
    if step is not None:
        attach_sequence(result, outcomes, step, resolved, name or "rate")
    return result


# ---------------------------------------------------------------------------
# Two rates
# ---------------------------------------------------------------------------


@records_seed
def compare_proportions(
    successes,
    n=None,
    *,
    prior="uninformed",
    labels=None,
    estimand: str = "difference",
    pool: bool = False,
    paired: bool = False,
    threshold: float = 0.0,
    bf_prior="conventional",
    weights=None,
    nan_policy: str = "omit",
    n_draws: int | None = None,
    seed="unset",
    by=None,
    data=None,
) -> Result:
    """Compare a rate between two groups, or across several.

    Each group gets its own exact Beta posterior. The quantity of interest --
    the difference, the risk ratio, or the odds ratio -- is then obtained by
    drawing from both and combining draw by draw.

    Those draws are independent samples from distributions known in closed
    form, the same operation as rolling dice. They are not MCMC: there is no
    chain, no burn-in, nothing to check for convergence. The distinction is
    worth making explicitly, because "simulation" and "MCMC" get used
    interchangeably and are not the same idea.

    With three or more groups the headline becomes the spread between the
    highest and lowest rate, and the analysis is really about ``.pairwise()``
    -- the same shape as :func:`bayesplain.compare_means`, for rates.

    Parameters
    ----------
    successes : array_like or str
        Success counts, one per group: ``[x1, x2]``, or more. Or, with
        ``by=``, the yes/no outcomes themselves, one per case, or the name of
        a column of them in ``data``.
    n : array_like or str, optional
        Trial counts, one per group. Not used with ``by=``. With
        ``paired=True``, the second yes/no measurement on each case.
    prior : str, tuple, or BetaPrior, default 'uninformed'
        Prior applied to each group's rate independently. It gives the
        interval, and it does not enter the Bayes factor.
    labels : sequence of str, optional
        Group names, used in output and in the plain-English sentence.
        Defaults to ``('group 1', 'group 2', ...)``.
    estimand : {'difference', 'risk_ratio', 'odds_ratio'}, default 'difference'
        Which comparison to report, for two groups. Always oriented as group 2
        relative to group 1.
    pool : bool, default False
        With three or more groups, partially pool the rates: learn how much
        groups like these typically differ, and pull each rate toward the
        typical one in proportion to how little data it rests on. Stops the
        smallest district from topping the ranking on noise alone, and lets
        the table from ``.pairwise()`` be read without a correction for
        multiple comparisons.
    paired : bool, default False
        The first two arguments are two yes/no measurements on the same
        cases, such as the same households in two years: the analysis is of
        the change in the rate, from the cases that changed. The posterior is
        an exact Dirichlet on the four combinations of answers, with
        ``prior=`` a preset for tables, and McNemar's exact test is the twin.
    threshold : float, default 0.0
        With three or more groups, the spread between the highest and lowest
        rate that the reported probability is measured against, as a
        proportion (0.05 for five points).
    bf_prior : str, float, or OddsRatioPrior, default 'conventional'
        Prior on the size of the difference that the Bayes factor alone uses:
        a Normal(0, scale) on the log odds ratio, with the presets
        ``'modest'`` (0.5), ``'conventional'`` (1), ``'uninformed'`` (1.5), and
        ``'generous'`` (2). It never moves the estimate. See
        :func:`bayesplain.core.two_rates.log_bayes_factor`.
    weights : array_like or str, optional
        Survey weights, one per case, or the name of a column of them in
        ``data``; needs ``by=``, with one outcome per case. Each group's
        weighted share enters its posterior with that group's effective
        sample size. See :mod:`bayesplain.core.weights`.
    nan_policy : {'omit', 'raise'}, default 'omit'
        With ``by=``, whether to drop cases missing an outcome or a group,
        which the result reports, or to raise an error.
    n_draws : int, optional
        Number of draws. Defaults to the package setting.
    seed : int or None, optional
        Seed for the draws.
    by : array_like or str, optional
        Group labels splitting the outcomes into groups, for data with one row
        per case: ``compare_proportions("evicted", by="district", data=df)``.
        Groups are taken in sorted order of their labels, so a difference is
        second minus first.
    data : data frame, optional
        Where to look up ``successes`` and ``by`` when they are column names.

    Returns
    -------
    Result
        Call ``.summary()`` for the full report.

    Examples
    --------
    Two districts' eviction filing rates -- the case where the two frameworks
    give the same numbers and very different advice:

    >>> import bayesplain as bp
    >>> res = bp.compare_proportions(
    ...     successes=[34, 51],
    ...     n=[220, 240],
    ...     labels=["District A", "District B"],
    ... )
    >>> round(res.probability(">", 0), 2)
    0.94
    >>> res.frequentist.pvalue > 0.05
    True
    """
    check_nan_policy(nan_policy)
    if paired:
        if by is not None or pool or weights is not None or estimand != "difference":
            raise ValueError(
                "paired=True takes the two measurements as x and y and does not "
                "accept by=, pool=, weights=, or an estimand other than "
                "'difference'."
            )
        return _compare_paired(
            successes,
            n,
            prior=prior,
            labels=labels,
            threshold=threshold,
            bf_prior=bf_prior,
            nan_policy=nan_policy,
            n_draws=n_draws,
            seed=seed,
            data=data,
        )
    dropped = 0
    whole, cases, weighted = weights is None, None, None
    if weights is not None and by is None:
        raise ValueError(
            "weights= needs one outcome per case: compare_proportions("
            "'outcome', by='group', weights='weight', data=df)."
        )
    if by is not None:
        if n is not None:
            raise ValueError(
                "pass either n, with counts, or by=, with one outcome per "
                "case, not both."
            )
        outcomes, _ = column(successes, data, "successes")
        keys, by_name = column(by, data, "by")
        if whole:
            dropped = n_missing(outcomes, keys)
            enforce_nan_policy(nan_policy, dropped)
            names, successes, n = binary_by(outcomes, keys, by_name)
        else:
            raw = np.asarray(outcomes, dtype=object).ravel()
            w = read_weights(weights, data, raw.size)
            labels_in = np.asarray(keys, dtype=object).ravel()
            n_missing(raw, labels_in)  # refuses columns that do not line up
            keep = _present(raw) & _present(labels_in) & np.isfinite(w)
            dropped = int((~keep).sum())
            enforce_nan_policy(nan_policy, dropped)
            ys, ks, ws = binary(raw[keep]), labels_in[keep], w[keep]
            found, names = levels(ks, by_name)
            shares = [
                weights_core.weighted_share(ys[ks == g], ws[ks == g]) for g in found
            ]
            successes = [share * size for share, size in shares]
            n = [size for _, size in shares]
            cases = int(keep.sum())
            weighted = (ys, ks, ws)
        if labels is None:
            labels = names
    elif n is None:
        raise ValueError(
            "compare_proportions() needs n, the number of cases in each group, "
            "or by=, naming the groups for one outcome per case."
        )
    successes = np.asarray(successes)
    n = np.asarray(n)
    if successes.ndim != 1 or successes.shape != n.shape or successes.shape[0] < 2:
        raise ValueError(
            f"compare_proportions needs one success count and one trial count "
            f"per group for two or more groups, got {successes.size} success "
            f"counts and {n.size} trial counts; compare_shares() takes tables."
        )
    if successes.shape[0] > 2:
        if estimand != "difference":
            raise ValueError(
                "with three or more groups every comparison is a difference in "
                "rates; estimand= applies to two groups only."
            )
        return _compare_several(
            successes,
            n,
            prior,
            labels,
            pool,
            threshold,
            n_draws,
            seed,
            bf_prior,
            n_dropped=dropped,
            whole=whole,
            cases=cases,
        )
    if pool:
        raise ValueError(
            "pool=True needs at least three groups: with two, the spread "
            "between groups would be estimated from a single difference."
        )
    pairs = [
        beta_binomial.validate_counts(s, t, whole=whole)
        for s, t in zip(successes, n, strict=True)
    ]
    (x1, n1), (x2, n2) = pairs

    if estimand not in _ESTIMANDS:
        raise ValueError(
            f"estimand must be one of {sorted(_ESTIMANDS)}, got {estimand!r}."
        )
    reference, scale, unit, decimals = _ESTIMANDS[estimand]

    if labels is None:
        labels = ("group 1", "group 2")
    labels = tuple(str(item) for item in labels)
    if len(labels) != 2:
        raise ValueError(f"labels needs exactly two names, got {len(labels)}.")

    resolved = priors.resolve_proportion(prior)
    bf_resolved = priors.resolve_odds_ratio(bf_prior)
    n_draws = get_draws() if n_draws is None else int(n_draws)
    rng = make_rng(seed)

    post1 = beta_binomial.posterior(x1, n1, resolved.a, resolved.b, whole=whole)
    post2 = beta_binomial.posterior(x2, n2, resolved.a, resolved.b, whole=whole)
    draws1 = post1.rvs(size=n_draws, random_state=rng)
    draws2 = post2.rvs(size=n_draws, random_state=rng)

    draws = _estimand_draws(draws1, draws2, estimand)
    if estimand == "difference":
        quantity = f"difference in rate ({labels[1]} − {labels[0]})"
    elif estimand == "risk_ratio":
        quantity = f"risk ratio ({labels[1]} ÷ {labels[0]})"
    else:
        quantity = f"odds ratio ({labels[1]} ÷ {labels[0]})"

    def _prior_draws(size, rng):
        # The prior is on each group's rate; the plotted quantity's prior is
        # what those two priors imply for the estimand.
        prior1 = resolved.dist().rvs(size=size, random_state=rng)
        prior2 = resolved.dist().rvs(size=size, random_state=rng)
        return _estimand_draws(prior1, prior2, estimand)

    # The Bayes factor has its own prior, on the log odds ratio. A Beta prior
    # on each rate would also move it, but mostly through where it put the
    # rates: Beta(10, 10) on two rates near 10% cuts the Bayes factor a
    # thousandfold by disagreeing with the data about their level, which says
    # nothing about whether they differ.
    log_bf10 = two_rates.log_bayes_factor(x1, n1, x2, n2, scale=bf_resolved.scale)
    twin = frequentist.two_proportions(
        [x1, x2], [n1, n2], estimand=estimand, effective=not whole
    )

    notes = [note for note in [_missing_note(dropped, cases or n1 + n2)] if note]
    if not whole:
        notes.append(_weighting_note(cases, n1 + n2))
    if min(x1, x2, n1 - x1, n2 - x2) < 5:
        notes.append(
            "A cell holds fewer than 5 cases; the chi-square approximation is "
            "unreliable there, the exact posterior is not."
        )

    def _refit(spec, bf_spec=None):
        own = prior if spec is OWN_PRIOR else spec
        bf = bf_resolved if bf_spec is None else bf_spec
        if weighted is not None:
            ys, ks, ws = weighted
            return compare_proportions(
                ys,
                by=ks,
                weights=ws,
                prior=own,
                labels=labels,
                estimand=estimand,
                bf_prior=bf,
                n_draws=n_draws,
                seed=seed,
            )
        return compare_proportions(
            [x1, x2],
            [n1, n2],
            prior=own,
            labels=labels,
            estimand=estimand,
            bf_prior=bf,
            n_draws=n_draws,
            seed=seed,
        )

    return Result(
        quantity=quantity,
        draws=draws,
        posterior=None,  # difference of two Betas has no tidy closed form
        prior=resolved,
        prior_draws=_prior_draws,
        analysis="compare_proportions",
        frequentist=twin,
        log_bf10=log_bf10,
        bf_prior=bf_resolved,
        bf_caveat=(
            "H0: equal rates; H1: different rates, under "
            f"{_prior_phrase(bf_resolved)} (bf_prior={bf_resolved.name!r}) and "
            "Normal(0, 1) on the log odds between the groups."
        ),
        unit=unit,
        display_scale=scale,
        decimals=decimals,
        direction_reference=reference,
        higher_label=labels[1],
        lower_label=labels[0],
        components={
            f"{labels[0]} ({x1}/{n1})": post1,
            f"{labels[1]} ({x2}/{n2})": post2,
        },
        # The components are each group's rate, always a percentage, whether
        # the headline estimand is their difference or their ratio.
        component_axis="rate for each group (%)",
        component_scale=100.0,
        refit=_refit,
        prior_ladder=priors.SENSITIVITY_LADDER,
        bf_prior_ladder=priors.ODDS_RATIO_SENSITIVITY_LADDER,
        model=(
            "independent binomial likelihoods and "
            f"{_prior_phrase(resolved)} on each group's rate"
        ),
        effects=lambda: _two_rate_effects(post1, post2, n_draws, seed),
        n_draws=n_draws,
        n=n1 + n2 if whole else cases,
        n_dropped=dropped,
        n_effective=None if whole else n1 + n2,
        notes=notes,
    )


def _estimand_draws(rate1, rate2, estimand):
    """Combine draws of two rates, draw by draw, into the estimand."""
    if estimand == "difference":
        return rate2 - rate1
    if estimand == "risk_ratio":
        return rate2 / rate1
    odds1 = rate1 / (1.0 - rate1)
    odds2 = rate2 / (1.0 - rate2)
    return odds2 / odds1


def _two_rate_effects(post1, post2, n_draws, seed):
    """Difference, risk ratio, and odds ratio, from fresh draws of both rates."""
    rng = make_rng(seed)
    p1 = post1.rvs(size=n_draws, random_state=rng)
    p2 = post2.rvs(size=n_draws, random_state=rng)
    return [
        ("difference in rate (percentage points)", (p2 - p1) * 100),
        ("risk ratio", p2 / p1),
        ("odds ratio", (p2 / (1 - p2)) / (p1 / (1 - p1))),
    ]


# ---------------------------------------------------------------------------
# Three or more rates
# ---------------------------------------------------------------------------


def _compare_several(
    successes,
    n,
    prior,
    labels,
    pool,
    threshold,
    n_draws,
    seed,
    bf_prior="conventional",
    n_dropped=0,
    whole=True,
    cases=None,
):
    """Compare three or more rates, optionally with partial pooling."""
    from ._groups import _forest_plot, _make_groups_table, _pairwise_plot

    counts = [
        beta_binomial.validate_counts(s, t, whole=whole)
        for s, t in zip(successes, n, strict=True)
    ]
    x = np.array([c[0] for c in counts], dtype=float)
    t = np.array([c[1] for c in counts], dtype=float)
    k = x.size
    if labels is None:
        labels = [f"group {i + 1}" for i in range(k)]
    names = [str(item) for item in labels]
    if len(names) != k:
        raise ValueError(f"labels has {len(names)} names but there are {k} groups.")
    if len(set(names)) != k:
        raise ValueError("group labels must be distinct.")

    resolved = priors.resolve_proportion(prior)
    bf_resolved = priors.resolve_odds_ratio(bf_prior)
    n_draws = get_draws() if n_draws is None else int(n_draws)
    rng = make_rng(seed)

    if pool:
        pooling = hierarchical.shrink_proportions(x, t)
        # Joint draws: each one shares a typical rate and a concentration
        # across the groups, which keeps pairwise differences correct.
        joint = hierarchical.shrink_proportions_draws(pooling, size=n_draws, rng=rng)
        group_draws = {name: joint[:, i] for i, name in enumerate(names)}
        posteriors = dict(group_draws)
    else:
        pooling = None
        alpha, beta = resolved.a + x, resolved.b + t - x
        posteriors = {
            name: stats.beta(alpha[i], beta[i]) for i, name in enumerate(names)
        }
        group_draws = {
            name: post.rvs(size=n_draws, random_state=rng)
            for name, post in posteriors.items()
        }
    stacked = np.column_stack([group_draws[name] for name in names])
    spread = stacked.max(axis=1) - stacked.min(axis=1)

    def _prior_spread(size, rng):
        # The spread the prior on each group's rate implies before the data.
        rates = resolved.dist().rvs(size=(size, len(names)), random_state=rng)
        return rates.max(axis=1) - rates.min(axis=1)

    twin = frequentist.several_proportions(x, t)
    if not whole:
        twin = replace(twin, test=twin.test + " at Kish's effective sample size")

    notes = [
        f"The spread is non-negative, so P(above {threshold * 100:g} points) "
        "is not a test; .pairwise() compares the groups."
    ]
    missing = _missing_note(n_dropped, cases or int(t.sum()))
    if missing:
        notes.append(missing)
    if not whole:
        notes.append(_weighting_note(cases, float(t.sum())))
    smallest = int(t.min())
    if smallest < 30 and not pool:
        notes.append(
            f"The smallest group has {smallest} cases, so its rate is the most "
            "extreme by chance; pool=True shrinks it."
        )
    if pooling is not None:
        pulled = float(1.0 - pooling["weights"].min())
        notes.append(
            f"Partially pooled: the group with the least data moves {pulled:.0%} "
            f"of the way to the typical rate, {pooling['grand_mean']:.1%}; the "
            "pooling strength is estimated and its uncertainty included."
        )
        if pooling["weights"].max() < 0.25:
            notes.append(
                "Every group keeps less than a quarter of its own rate; the "
                "data barely distinguish the groups."
            )

    def _refit(spec):
        return _compare_several(
            x,
            t,
            spec,
            names,
            False,
            threshold,
            n_draws,
            seed,
            bf_resolved,
            whole=whole,
            cases=cases,
        )

    result = Result(
        quantity="spread between the highest and lowest rate",
        draws=spread,
        posterior=None,
        prior=None if pool else resolved,
        prior_draws=None if pool else _prior_spread,
        subject="spread between the highest and lowest rate",
        analysis="compare_proportions",
        frequentist=twin,
        log_bf10=None,
        unit="percentage points",
        display_scale=100.0,
        decimals=1,
        direction_reference=float(threshold),
        components={
            f"{name} ({int(x[i])}/{int(t[i])})": posteriors[name]
            for i, name in enumerate(names)
        },
        component_axis="rate for each group (%)",
        component_scale=100.0,
        refit=None if pool else _refit,
        prior_ladder=None if pool else priors.SENSITIVITY_LADDER,
        n_draws=n_draws,
        n=int(t.sum()) if whole else cases,
        n_dropped=n_dropped,
        n_effective=None if whole else float(t.sum()),
        notes=notes,
        no_sensitivity_reason=(
            "with pool=True the prior on each rate is estimated from the "
            "groups, so there is no fixed prior to vary."
        ),
        no_bayes_factor_reason=(
            "three or more rates have no omnibus Bayes factor; .pairwise() "
            "reports one for each pair."
        ),
        no_predict_reason=(
            "a comparison of rates has no single next observation; "
            "estimate_proportion() forecasts one group."
        ),
        no_effect_reason=(
            "with three or more groups the effect sizes are the pairwise "
            "differences in .pairwise()."
        ),
        model=(
            "independent binomial likelihoods, with the groups' rates partially "
            "pooled through a beta population distribution: a flat prior on "
            "the typical rate and a half-Cauchy(1) prior on the spread between "
            "groups in log odds, both integrated on a grid"
            if pool
            else "independent binomial likelihoods and "
            f"{_prior_phrase(resolved)} on each group's rate"
        ),
        next_steps=(".pairwise()  .plot_forest()  compare_proportions(..., pool=True)"),
    )
    result.group_names = names
    result.group_draws = group_draws
    result.group_scale = 100.0
    result.pooling = pooling
    result.pairwise = _make_rate_pairwise(result, x, t, bf_resolved)
    result.groups = _make_groups_table(result, scale=100.0, counts=t)
    result.custom_plots = {
        "forest": _forest_plot(result),
        "pairwise": _pairwise_plot(result),
    }
    return result


def _make_rate_pairwise(result, x, t, bf_resolved):
    """Build the ``.pairwise()`` method for a several-rate comparison."""
    from ._groups import POOLED_PAIRS_NOTE, UNPOOLED_PAIRS_NOTE
    from .result import _table

    index = {name: i for i, name in enumerate(result.group_names)}

    def pairwise(level: float = 0.95, only=None, rope=None):
        """Compare every pair of groups' rates, or only the pairs that matter.

        Parameters
        ----------
        level : float, default 0.95
            Credible level for each interval.
        only : sequence, optional
            Restrict to specific pairs, as ``[(name_a, name_b), ...]``.
        rope : tuple of float, optional
            A region of practical equivalence on the difference in rates, as
            proportions: ``(-0.02, 0.02)`` for two points either way.

        Returns
        -------
        pandas.DataFrame
            One row per pair, indexed by ``"first − second"``: the difference
            in rates, its credible interval, the probability the first rate is
            higher, and that pair's two-rate Bayes factor, with
            ``rope_verdict`` when ``rope=`` is given.
        """
        names = result.group_names
        pairs = (
            [(str(a), str(b)) for a, b in only]
            if only is not None
            else [
                (names[i], names[j])
                for i in range(len(names))
                for j in range(i + 1, len(names))
            ]
        )
        for a, b in pairs:
            for name in (a, b):
                if name not in index:
                    raise ValueError(
                        f"unknown group {name!r}; available: {', '.join(names)}."
                    )
        tail = (1.0 - level) / 2.0
        rows = []
        for a, b in pairs:
            diff = result.group_draws[a] - result.group_draws[b]
            lo, hi = np.quantile(diff, [tail, 1.0 - tail])
            i, j = index[a], index[b]
            log_bf = two_rates.log_bayes_factor(
                x[i], t[i], x[j], t[j], scale=bf_resolved.scale
            )
            with np.errstate(over="ignore", under="ignore"):
                bf = float(np.exp(log_bf))
            row = {
                "comparison": f"{a} − {b}",
                "first": a,
                "second": b,
                "difference": float(np.median(diff)),
                "interval_low": float(lo),
                "interval_high": float(hi),
                "interval_level": level,
                "probability_first_higher": float((diff > 0).mean()),
                "bf10": bf,
                "log_bf10": float(log_bf),
            }
            if rope is not None:
                low, high = sorted(float(v) for v in rope)
                if lo >= low and hi <= high:
                    row["rope_verdict"] = "practically equivalent"
                elif hi < low or lo > high:
                    row["rope_verdict"] = "practically different"
                else:
                    row["rope_verdict"] = "undecided"
            rows.append(row)
        notes = [
            "Differences are in proportions; multiply by 100 for percentage points.",
            POOLED_PAIRS_NOTE if result.pooling is not None else UNPOOLED_PAIRS_NOTE,
        ]
        if result.pooling is not None:
            notes.append(
                "Bayes factors use each pair's own counts, not the pooled estimates."
            )
        return _table(rows, index="comparison", notes=notes)

    return pairwise


# ---------------------------------------------------------------------------
# Two measurements on the same cases
# ---------------------------------------------------------------------------


def _compare_paired(
    first,
    second,
    *,
    prior,
    labels,
    threshold,
    bf_prior,
    nan_policy,
    n_draws,
    seed,
    data,
):
    """Change in a rate between two yes/no measurements on the same cases."""
    first, first_name = column(first, data, "x")
    second, second_name = column(second, data, "y")
    a = np.asarray(first, dtype=object).ravel()
    b = np.asarray(second, dtype=object).ravel()
    n_missing(a, b)  # refuses measurements that do not line up
    keep = _present(a) & _present(b)
    dropped = int((~keep).sum())
    enforce_nan_policy(nan_policy, dropped, "incomplete pairs")
    a, b = binary(a[keep], "x"), binary(b[keep], "y")
    n = int(a.size)
    if n == 0:
        raise ValueError("no case has both measurements.")
    n11, n10 = int((a & b).sum()), int((a & ~b).sum())
    n01, n00 = int((~a & b).sum()), int((~a & ~b).sum())
    if labels is None:
        labels = (first_name, second_name) if first_name and second_name else None
    labels = tuple(str(v) for v in (labels or ("first", "second")))
    if len(labels) != 2:
        raise ValueError(f"labels needs exactly two names, got {len(labels)}.")

    resolved = priors.resolve_table(prior)
    bf_resolved = priors.resolve_odds_ratio(bf_prior)
    n_draws = get_draws() if n_draws is None else int(n_draws)
    rng = make_rng(seed)
    cells = rng.dirichlet(np.array([n11, n10, n01, n00], float) + resolved.a, n_draws)
    rate1, rate2 = cells[:, 0] + cells[:, 1], cells[:, 0] + cells[:, 2]
    draws = cells[:, 2] - cells[:, 1]
    log_bf10 = two_rates.log_bayes_factor_paired(n10, n01, scale=bf_resolved.scale)
    twin = frequentist.paired_proportions(n10, n01, n)

    notes = [note for note in [_missing_note(dropped, n, "incomplete pairs")] if note]
    changed = n10 + n01
    if changed < 10:
        notes.append(
            f"Only {changed} of the {n:,} cases changed between measurements; "
            "the comparison rests on them."
        )

    def _refit(spec):
        return _compare_paired(
            a,
            b,
            prior=spec,
            labels=labels,
            threshold=threshold,
            bf_prior=bf_resolved,
            nan_policy="omit",
            n_draws=n_draws,
            seed=seed,
            data=None,
        )

    return Result(
        quantity=f"difference in rate within cases ({labels[1]} − {labels[0]})",
        draws=draws,
        posterior=None,
        prior=resolved,
        subject="difference in rate",
        analysis="compare_proportions",
        frequentist=twin,
        log_bf10=log_bf10,
        bf_caveat=(
            f"H0: no change; H1: a change, from the {changed} cases that "
            f"changed, under Normal(0, {bf_resolved.scale:g}) on the log ratio "
            f"of the two directions of change (bf_prior={bf_resolved.name!r})."
        ),
        bf_alternative="a change in the rate",
        bf_prior=bf_resolved,
        unit="percentage points",
        display_scale=100.0,
        decimals=1,
        direction_reference=float(threshold),
        higher_label=labels[1],
        lower_label=labels[0],
        components={labels[0]: rate1, labels[1]: rate2},
        component_axis="rate (%)",
        component_scale=100.0,
        refit=_refit,
        prior_ladder=priors.SENSITIVITY_LADDER,
        model=(
            "a multinomial likelihood for the four combinations of the two "
            f"answers and {_prior_phrase(resolved)} on their shares"
        ),
        effects=lambda: [
            ("difference in rate (percentage points)", draws * 100),
            ("ratio of rates", rate2 / rate1),
        ],
        no_predict_reason=(
            "a paired comparison has no single next observation; "
            "estimate_proportion() forecasts either measurement."
        ),
        n_draws=n_draws,
        n=n,
        n_dropped=dropped,
        notes=notes,
    )


# ---------------------------------------------------------------------------
# One rate for each of many units
# ---------------------------------------------------------------------------


def _estimate_proportion_by(
    successes,
    n,
    *,
    by,
    pool,
    prior,
    threshold,
    weights,
    nan_policy,
    n_draws,
    seed,
    data,
):
    """Estimate a rate for every unit, and the rate over all of them."""
    from ._units import proportion_quantiles, unit_table

    if weights is not None:
        raise ValueError(
            "weights= with by= is not available: estimate each unit's weighted "
            "rate on its own, or pool the units without weights."
        )
    check_nan_policy(nan_policy)
    if n is None:
        outcomes, _ = column(successes, data, "successes")
        keys, by_name = column(by, data, "by")
        dropped = n_missing(outcomes, keys)
        enforce_nan_policy(nan_policy, dropped)
        names, x, t = binary_by(outcomes, keys, by_name)
        x, t = np.asarray(x, dtype=float), np.asarray(t, dtype=float)
    else:
        x = np.asarray(column(successes, data, "successes")[0], dtype=float).ravel()
        t = np.asarray(column(n, data, "n")[0], dtype=float).ravel()
        keys = np.asarray(column(by, data, "by")[0], dtype=object).ravel()
        n_missing(x, t, keys)  # refuses columns that do not line up
        keep = np.isfinite(x) & np.isfinite(t) & _present(keys)
        dropped = int((~keep).sum())
        enforce_nan_policy(nan_policy, dropped, "incomplete rows")
        x, t, keys = x[keep], t[keep], keys[keep]
        names = [str(k) for k in keys]
        if len(set(names)) != len(names):
            raise ValueError(
                "with successes and n as counts, by= must name each unit once."
            )
        for xi, ti in zip(x, t, strict=True):
            beta_binomial.validate_counts(xi, ti)
    k = len(names)
    if k < 2:
        raise ValueError(f"by= gives {k} unit; estimate_proportion() alone does that.")
    if pool and k < 3:
        raise ValueError("pool=True needs at least three units.")
    resolved = priors.resolve_proportion(prior)
    pooling = hierarchical.shrink_proportions(x, t) if pool else None
    total_x, total_n = int(x.sum()), int(t.sum())
    result = estimate_proportion(
        total_x,
        total_n,
        prior=prior,
        threshold=threshold,
        n_draws=n_draws,
        seed=seed,
    )
    result.quantity = f"rate over all {k:,} units ({total_x:,} of {total_n:,})"
    result.n_dropped = dropped
    notes = [note for note in [_missing_note(dropped, total_n)] if note]
    notes.append(f"One estimate for each of {k:,} units, in .groups().")
    if pooling is not None:
        notes.append(
            f"Partially pooled toward the typical rate, "
            f"{pooling['grand_mean']:.1%}, smaller units further; the median "
            f"unit keeps {np.median(pooling['weights']):.0%} of its own rate."
        )
    result.notes = tuple(notes) + tuple(result.notes)
    result.pooling = pooling
    result.group_names = names
    result.groups = unit_table(
        names,
        t,
        lambda level: proportion_quantiles(
            x, t, resolved.a, resolved.b, pooling, level, lambda: make_rng(seed)
        ),
        None if pooling is None else pooling["weights"],
        "Estimates are proportions, with equal-tailed intervals"
        + (" from 10,000 draws per unit." if pooling is not None else "; exact."),
    )
    return result
