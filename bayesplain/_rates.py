"""Rates of events over an exposure, and comparing two of them.

A proportion is a share of cases; a rate is a count of events per unit of
watching -- collisions per year, evictions per thousand renter households,
crashes per million vehicle-miles. Planners ask the second kind of question
at least as often as the first, and treating a count over time as if it were a
share of cases is one of the most common mistakes in applied work.

The posterior is exact: a Gamma prior on the rate updates to a Gamma
posterior by adding the events to one parameter and the exposure to the
other. The ratio of two rates has an exact posterior too, so the headline
comparison involves no sampling at all.

The frequentist counterparts are the exact Poisson test with its Garwood
interval, and the exact conditional test for two rates -- which, conditional on
the total count, is just a binomial test on one group's share of the events.
"""

from __future__ import annotations

import numpy as np
from scipy import stats

from . import frequentist, priors
from ._config import get_draws, make_rng
from ._frame import (
    _present,
    check_nan_policy,
    column,
    enforce_nan_policy,
    levels,
    n_missing,
)
from .core import gamma_poisson as gp
from .result import Prediction, Result, _missing_note, _prior_phrase

__all__ = ["estimate_rate", "compare_rates"]

_POISSON_NOTE = (
    "this assumes events arrive independently at a steady rate. Events that "
    "cluster — several injuries in one crash, a run of filings at one "
    "building — vary more than that, and the interval will be too narrow"
)


def _decimals_for(value: float) -> int:
    """Enough decimal places to show a rate's leading digits."""
    if not np.isfinite(value) or value <= 0:
        return 2
    return int(min(6, max(2, 2 - np.floor(np.log10(value)))))


def _read_columns(events, exposure, data):
    """Look up event and exposure columns by name, dropping incomplete rows."""
    events, name = column(events, data, "events")
    if isinstance(exposure, str):
        exposure, _ = column(exposure, data, "exposure")
    if name is None:
        return events, exposure, None, 0
    y = np.asarray(events, dtype=float).ravel()
    t = np.asarray(exposure, dtype=float).ravel()
    keep = np.isfinite(y) & (np.isfinite(t) if t.size == y.size else True)
    if t.size == y.size:
        t = t[keep]
    return y[keep], t, name, int((~keep).sum())


def _rates_by(events, exposure, by, data, labels):
    """Total the events and exposure within each of two groups."""
    y, _ = column(events, data, "events")
    y = np.asarray(y, dtype=float).ravel()
    if exposure is None:
        t = np.ones_like(y)
    elif isinstance(exposure, str):
        t = np.asarray(column(exposure, data, "exposure")[0], dtype=float).ravel()
    else:
        t = np.broadcast_to(np.asarray(exposure, dtype=float), y.shape).ravel()
    keys, by_name = column(by, data, "by")
    keys = np.asarray(keys, dtype=object).ravel()
    if keys.size != y.size or t.size != y.size:
        raise ValueError(
            "events, exposure, and by= must have one entry per row; got "
            f"{y.size}, {t.size}, and {keys.size}."
        )
    keep = np.isfinite(y) & np.isfinite(t) & _present(keys)
    found, names = levels(keys[keep], by_name)
    if len(found) != 2:
        raise ValueError(
            f"by= must split the data into exactly two groups, but it gives "
            f"{len(found)}: {', '.join(names[:8])}."
        )
    totals = [
        (y[keep][keys[keep] == g].sum(), t[keep][keys[keep] == g].sum()) for g in found
    ]
    return (
        [totals[0][0], totals[1][0]],
        [totals[0][1], totals[1][1]],
        names if labels is None else labels,
        int(keep.sum()),
        int((~keep).sum()),
    )


def _read_periods(events, exposure):
    """Collapse per-period counts to a total, keeping the periods for checks."""
    y = np.atleast_1d(np.asarray(events, dtype=float)).ravel()
    t = np.atleast_1d(np.asarray(exposure, dtype=float)).ravel()
    if t.size == 1 and y.size > 1:
        t = np.full(y.size, t[0])
    if y.size != t.size:
        raise ValueError(
            f"events has {y.size} periods but exposure has {t.size}; pass one "
            "exposure per period, or a single exposure shared by every period."
        )
    checked = [gp.validate_events(yi, ti) for yi, ti in zip(y, t)]
    y = np.array([c[0] for c in checked], dtype=float)
    t = np.array([c[1] for c in checked], dtype=float)
    return y, t


def _dispersion_note(y, t):
    """Flag counts that vary between periods more than a Poisson rate allows."""
    if y.size < 3 or y.sum() == 0:
        return None
    fitted = t * y.sum() / t.sum()
    statistic = float(((y - fitted) ** 2 / fitted).sum())
    df = y.size - 1
    ratio = statistic / df
    pvalue = float(stats.chi2.sf(statistic, df))
    if ratio > 1.5 and pvalue < 0.05:
        return (
            f"the counts vary between periods about {ratio:.1f} times as much "
            "as a steady rate would produce (dispersion test p = "
            f"{pvalue:.2g}). The rate is probably not steady, and this "
            "interval understates the uncertainty — report it as a lower "
            "bound on how uncertain you are"
        )
    return None


# ---------------------------------------------------------------------------
# One rate
# ---------------------------------------------------------------------------


def estimate_rate(
    events,
    exposure=1.0,
    *,
    threshold: float | None = None,
    prior="jeffreys",
    label: str = "",
    unit: str = "",
    by=None,
    pool: bool = False,
    nan_policy: str = "omit",
    n_draws: int | None = None,
    seed="unset",
    data=None,
) -> Result:
    """Estimate one rate of events per unit of exposure, or one per unit.

    With a ``Gamma(a, b)`` prior and ``events`` over ``exposure``, the posterior
    is ``Gamma(a + events, b + exposure)`` -- exact, with nothing to converge.

    Parameters
    ----------
    events : int or array_like
        Events counted. Pass one count per period (with ``exposure`` per
        period, or a single shared one) and the counts are summed -- and
        checked for whether they vary more than a steady rate allows.
    exposure : float or array_like, default 1.0
        How much was watched, in whatever units you want the rate reported
        in. To report crashes per million vehicle-miles, give the exposure in
        millions of vehicle-miles.
    threshold : float
        The rate to compare against, per unit of exposure: a statewide rate,
        last year's figure, a target. Required, because unlike a proportion
        there is no neutral default -- a rate of 0.5 means nothing until you
        say per what.
    prior : str, tuple, or RatePrior, default 'jeffreys'
        A preset name, a ``(shape, exposure)`` pair, or the result of
        :func:`bayesplain.priors.from_previous_period`.
    label : str, optional
        What is being counted, e.g. ``"pedestrian collisions"``.
    unit : str, optional
        How to print the rate, e.g. ``"per year"`` or ``"per 1,000
        households"``.
    by : array_like or str, optional
        Each row's unit, to estimate the rate for every unit at once from its
        total events over its total exposure. The headline is then the rate
        over all units together, and ``.groups()`` holds one row per unit.
    pool : bool, default False
        Not available for rates; pooling across units is offered for
        proportions and averages.
    nan_policy : {'omit', 'raise'}, default 'omit'
        For data read from columns, whether to drop rows missing a count, an
        exposure, or a group, which the result reports, or to raise an error.
    n_draws : int, optional
        Draws to take. Defaults to the package setting.
    seed : int or None, optional
        Seed for those draws.
    data : data frame, optional
        Where to look up ``events`` and ``exposure`` when they are column
        names, one row per period. Rows missing either are dropped. The
        column name becomes the label unless ``label`` is given.

    Returns
    -------
    Result
        Call ``.summary()`` for the full report, and ``.predict(exposure=...)``
        for a forecast of the next period's count.

    Examples
    --------
    An intersection saw 14 pedestrian collisions over 4 years; the citywide
    average for comparable intersections is 2 a year.

    >>> import bayesplain as bp
    >>> res = bp.estimate_rate(14, exposure=4, threshold=2.0, unit="per year")
    >>> round(res.point(), 2)
    3.54
    >>> round(res.probability(">", 2.0), 3)
    0.976
    >>> res.predict(exposure=1).interval()
    (0.0, 8.0)
    """
    if threshold is None:
        raise ValueError(
            "estimate_rate() needs threshold=, a rate to compare against — a citywide "
            "average, last year's figure, a target. It is not optional because "
            "a rate has no neutral default the way a proportion has 50%."
        )
    if pool:
        raise ValueError(
            "pool=True is not available for rates: estimate_rate(by=...) gives "
            "each unit's own rate; for pooled small-area estimates of a share, "
            "use estimate_proportion(by=..., pool=True)."
        )
    if by is not None:
        return _estimate_rate_by(
            events,
            exposure,
            by=by,
            threshold=threshold,
            prior=prior,
            label=label,
            unit=unit,
            nan_policy=nan_policy,
            n_draws=n_draws,
            seed=seed,
            data=data,
        )
    check_nan_policy(nan_policy)
    events, exposure, name, dropped = _read_columns(events, exposure, data)
    enforce_nan_policy(nan_policy, dropped, "incomplete periods")
    label = label or name or ""
    per_period = np.ndim(events) > 0
    y_periods, t_periods = _read_periods(events, exposure)
    events_total = int(y_periods.sum())
    exposure_total = float(t_periods.sum())
    if not threshold > 0:
        raise ValueError(f"threshold must be a positive rate, got {threshold}.")

    resolved = priors.resolve_rate(prior)
    a, b = resolved.shape, resolved.exposure
    n_draws = get_draws() if n_draws is None else int(n_draws)
    rng = make_rng(seed)

    post = gp.posterior(events_total, exposure_total, a, b)
    draws = post.rvs(size=n_draws, random_state=rng)
    log_bf10 = gp.log_bayes_factor_point_null(
        events_total, exposure_total, threshold, a, b
    )
    twin = frequentist.one_rate(events_total, exposure_total, rate0=threshold)

    notes = []
    if events_total < 10:
        notes.append(
            f"only {events_total} events, so this rate rests on very few "
            "occurrences and chance alone moves it a lot — the wide interval "
            "is the honest summary"
        )
    dispersion = _dispersion_note(y_periods, t_periods)
    if dispersion:
        notes.append(dispersion)
    notes.append(_POISSON_NOTE)

    subject = f"rate of {label}" if label else "rate"
    decimals = _decimals_for(float(post.median()))

    def _predictor(exposure: float = 1.0) -> Prediction:
        forecast = gp.predictive(events_total, exposure_total, exposure, a, b)
        plug_in = stats.poisson(events_total / exposure_total * exposure)
        return Prediction(
            what=(
                f"number of {label or 'events'} over a further exposure of {exposure:g}"
            ),
            dist=forecast,
            plug_in=plug_in,
            discrete=True,
        )

    def _refit(spec):
        return estimate_rate(
            y_periods,
            t_periods,
            threshold=threshold,
            prior=spec,
            label=label,
            unit=unit,
            n_draws=n_draws,
            seed=seed,
        )

    return Result(
        quantity=(
            f"{subject} ({events_total:,} events over an exposure of "
            f"{exposure_total:,g})"
        ),
        draws=draws,
        posterior=post,
        prior=resolved,
        subject=subject,
        analysis="estimate_rate",
        frequentist=twin,
        log_bf10=log_bf10,
        bf_alternative=f"a rate different from {threshold:g}",
        bf_caveat=(
            f"Compares 'the rate is unknown' against 'it is exactly "
            f"{threshold:g}'. With a preset prior the alternative spreads the "
            f"ratio of the rate to {threshold:g} evenly on a log scale around "
            "one; the number moves with that choice. Run .sensitivity()."
        ),
        unit=unit,
        display_scale=1.0,
        decimals=decimals,
        direction_reference=float(threshold),
        components={subject: post},
        component_axis=f"{subject} ({unit})" if unit else subject,
        predictor=_predictor,
        refit=_refit,
        prior_ladder=priors.RATE_SENSITIVITY_LADDER,
        model=f"a Poisson likelihood and {_prior_phrase(resolved)} on the rate",
        effects=lambda: [("ratio to the threshold", draws / threshold)],
        n_draws=n_draws,
        n=int(y_periods.size) if per_period else None,
        n_dropped=dropped,
        notes=notes,
        next_steps=(".probability('>', x)  .predict(exposure=1)  .sensitivity()"),
    )


# ---------------------------------------------------------------------------
# Two rates
# ---------------------------------------------------------------------------


def compare_rates(
    events,
    exposure=None,
    *,
    prior="jeffreys",
    labels=None,
    estimand: str = "ratio",
    unit: str = "",
    nan_policy: str = "omit",
    n_draws: int | None = None,
    seed="unset",
    by=None,
    data=None,
) -> Result:
    """Compare the rate of events between two groups.

    The rate ratio has an exact posterior -- a scaled beta-prime distribution
    -- so the headline answer involves no sampling. The difference in rates is
    drawn from the two exact Gamma posteriors and subtracted.

    Parameters
    ----------
    events : array_like or str
        Two event counts, ``[y1, y2]``. Or, with ``by=``, one count per row,
        or the name of a column of them in ``data``.
    exposure : array_like or str, optional
        Two exposures, ``[t1, t2]``, in the same units. Unequal exposure is
        the whole reason to compare rates rather than counts: 40 crashes in
        ten years is a lower rate than 12 in two. Defaults to one unit for
        each group. With ``by=``, one exposure per row or a column name; left
        out, each row counts as one unit.
    prior : str, tuple, or RatePrior, default 'jeffreys'
        Prior applied to each group's rate.
    labels : sequence of str, optional
        Group names. Defaults to ``('group 1', 'group 2')``.
    estimand : {'ratio', 'difference'}, default 'ratio'
        Which comparison to report, oriented as group 2 relative to group 1.
        The ratio is the conventional one for rates, and is exact.
    unit : str, optional
        How to print a rate, e.g. ``"per year"``. Used for the difference and
        for each group's own rate.
    nan_policy : {'omit', 'raise'}, default 'omit'
        For data read from columns, whether to drop rows missing a count, an
        exposure, or a group, which the result reports, or to raise an error.
    n_draws : int, optional
        Number of draws. Defaults to the package setting.
    seed : int or None, optional
        Seed for the draws.
    by : array_like or str, optional
        Group labels for data with one row per period or site, splitting it
        into exactly two groups, taken in sorted order:
        ``compare_rates("crashes", exposure="years", by="period", data=df)``.
    data : data frame, optional
        Where to look up ``events``, ``exposure``, and ``by`` when they are
        column names.

    Returns
    -------
    Result
        Call ``.summary()`` for the full report.

    Examples
    --------
    Pedestrian collisions before and after a road diet: 31 in the four years
    before, 9 in the two years since.

    >>> import bayesplain as bp
    >>> res = bp.compare_rates(
    ...     events=[31, 9], exposure=[4, 2], labels=["before", "after"],
    ...     unit="per year",
    ... )
    >>> round(res.point(), 2)
    0.59
    >>> round(res.probability("<", 1.0), 3)
    0.931
    """
    check_nan_policy(nan_policy)
    n_rows, dropped = None, 0
    if by is not None:
        events, exposure, labels, n_rows, dropped = _rates_by(
            events, exposure, by, data, labels
        )
        enforce_nan_policy(nan_policy, dropped, "incomplete rows")
    elif exposure is None:
        exposure = (1.0, 1.0)
    events = np.asarray(events)
    exposure = np.asarray(exposure)
    if events.shape != (2,) or exposure.shape != (2,):
        raise ValueError(
            "compare_rates needs exactly two groups: two event counts and two "
            "exposures."
        )
    (y1, t1), (y2, t2) = (gp.validate_events(y, t) for y, t in zip(events, exposure))
    if y1 + y2 == 0:
        raise ValueError(
            "no events in either group, so there is nothing to compare. The "
            "data are consistent with any ratio at all."
        )
    if estimand not in {"ratio", "difference"}:
        raise ValueError(f"estimand must be 'ratio' or 'difference', got {estimand!r}.")
    if labels is None:
        labels = ("group 1", "group 2")
    labels = tuple(str(item) for item in labels)
    if len(labels) != 2:
        raise ValueError(f"labels needs exactly two names, got {len(labels)}.")

    resolved = priors.resolve_rate(prior)
    a, b = resolved.shape, resolved.exposure
    n_draws = get_draws() if n_draws is None else int(n_draws)
    rng = make_rng(seed)

    post1 = gp.posterior(y1, t1, a, b)
    post2 = gp.posterior(y2, t2, a, b)
    if estimand == "ratio":
        posterior = gp.ratio_posterior(y1, t1, y2, t2, a, b)
        draws = posterior.rvs(size=n_draws, random_state=rng)
        quantity = f"rate ratio ({labels[1]} ÷ {labels[0]})"
        reference, shown_unit, decimals = 1.0, "times", 2
    else:
        posterior = None  # difference of two Gammas has no tidy closed form
        draws = post2.rvs(size=n_draws, random_state=rng) - post1.rvs(
            size=n_draws, random_state=rng
        )
        quantity = f"difference in rate ({labels[1]} − {labels[0]})"
        reference, shown_unit = 0.0, unit
        decimals = _decimals_for(max(y1 / t1, y2 / t2))

    log_bf10 = gp.log_bayes_factor_equal_rates(y1, t1, y2, t2, a, b)
    twin = frequentist.two_rates([y1, y2], [t1, t2], estimand=estimand)

    notes = []
    if min(y1, y2) < 5:
        notes.append(
            f"one group has only {min(y1, y2)} events; the exact posterior "
            "handles that, but expect a wide interval"
        )
    notes.append(_POISSON_NOTE)

    def _refit(spec):
        return compare_rates(
            [y1, y2],
            [t1, t2],
            prior=spec,
            labels=labels,
            estimand=estimand,
            unit=unit,
            n_draws=n_draws,
            seed=seed,
        )

    return Result(
        quantity=quantity,
        draws=draws,
        posterior=posterior,
        prior=resolved,
        analysis="compare_rates",
        frequentist=twin,
        log_bf10=log_bf10,
        bf_caveat=(
            "Compares 'the two rates differ' against 'they are the same', "
            "conditioning on the total number of events. The alternative "
            "spreads the rate ratio evenly on a log scale around one; the "
            "number moves with that choice. Run .sensitivity()."
        ),
        unit=shown_unit,
        display_scale=1.0,
        decimals=decimals,
        direction_reference=reference,
        higher_label=labels[1],
        lower_label=labels[0],
        components={
            f"{labels[0]} ({y1} over {t1:g})": post1,
            f"{labels[1]} ({y2} over {t2:g})": post2,
        },
        component_axis=f"rate for each group ({unit})" if unit else "rate",
        component_scale=1.0,
        refit=_refit,
        prior_ladder=priors.RATE_SENSITIVITY_LADDER,
        model=(
            "independent Poisson likelihoods and "
            f"{_prior_phrase(resolved)} on each group's rate"
        ),
        effects=lambda: _rate_effects(post1, post2, n_draws, seed),
        n_draws=n_draws,
        n=n_rows,
        n_dropped=dropped,
        notes=notes,
        no_predict_reason=(
            "compare_rates has no single next observation to forecast. Run "
            "estimate_rate() on each group and call .predict() on each."
        ),
    )


def _rate_effects(post1, post2, n_draws, seed):
    """Rate ratio and difference, from fresh draws of both rates."""
    rng = make_rng(seed)
    r1 = post1.rvs(size=n_draws, random_state=rng)
    r2 = post2.rvs(size=n_draws, random_state=rng)
    return [("rate ratio", r2 / r1), ("difference in rate", r2 - r1)]


def _estimate_rate_by(
    events,
    exposure,
    *,
    by,
    threshold,
    prior,
    label,
    unit,
    nan_policy,
    n_draws,
    seed,
    data,
):
    """Estimate a rate for every unit, and the rate over all of them."""
    from ._units import rate_quantiles, unit_table

    check_nan_policy(nan_policy)
    y, name = column(events, data, "events")
    y = np.asarray(y, dtype=float).ravel()
    if isinstance(exposure, str):
        t = np.asarray(column(exposure, data, "exposure")[0], dtype=float).ravel()
    else:
        t = np.broadcast_to(np.asarray(exposure, dtype=float), y.shape).ravel()
    keys, by_name = column(by, data, "by")
    keys = np.asarray(keys, dtype=object).ravel()
    n_missing(y, t, keys)  # refuses columns that do not line up
    keep = np.isfinite(y) & np.isfinite(t) & _present(keys)
    dropped = int((~keep).sum())
    enforce_nan_policy(nan_policy, dropped, "incomplete rows")
    y, t, keys = y[keep], t[keep], keys[keep]
    found, names = levels(keys, by_name)
    totals_y = np.array([y[keys == g].sum() for g in found])
    totals_t = np.array([t[keys == g].sum() for g in found])
    rows_per = np.array([(keys == g).sum() for g in found], dtype=float)
    for yi, ti in zip(totals_y, totals_t):
        gp.validate_events(yi, ti)
    k = len(names)
    if k < 2:
        raise ValueError(f"by= gives {k} unit; estimate_rate() alone does that.")
    resolved = priors.resolve_rate(prior)
    result = estimate_rate(
        float(totals_y.sum()),
        exposure=float(totals_t.sum()),
        threshold=threshold,
        prior=prior,
        label=label or name or "",
        unit=unit,
        n_draws=n_draws,
        seed=seed,
    )
    subject = f"rate of {label or name}" if (label or name) else "rate"
    result.quantity = (
        f"{subject} over all {k:,} units ({int(totals_y.sum()):,} events over an "
        f"exposure of {totals_t.sum():,.4g})"
    )
    result.n, result.n_dropped = int(keep.sum()), dropped
    notes = [
        note
        for note in [_missing_note(dropped, int(keep.sum()), "incomplete rows")]
        if note
    ]
    notes.append(
        f"one estimate for each of {k:,} units: .groups() is the table, and "
        ".groups().to_frame() a data frame"
    )
    result.notes = tuple(notes) + tuple(result.notes)
    result.pooling = None
    result.group_names = names
    result.groups = unit_table(
        "EACH UNIT",
        names,
        rows_per,
        lambda level: rate_quantiles(
            totals_y, totals_t, resolved.shape, resolved.exposure, level
        ),
        None,
        1.0,
        "Rates per unit of exposure, with exact equal-tailed intervals; n is "
        "the number of rows for each unit.",
    )
    return result
