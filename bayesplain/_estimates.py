"""Comparing published estimates that come with margins of error.

Most numbers a planner compares were not computed from raw data but published
by someone else: a median household income for two tracts from the American
Community Survey, a poverty rate for a city this year and five years ago. Each
arrives as an estimate and a margin of error, and the raw responses behind it
are not available. The comparison has to be made from those two numbers.

The margin of error is half the width of a confidence interval, 90% for the
ACS, so dividing it by the matching normal quantile recovers the standard
error. With a flat prior on each true value, each estimate's posterior is
normal around the published figure with that standard error. The difference
between two of them is then exactly normal, and its frequentist twin is the
z-test the Census Bureau's own guidance prescribes for comparing ACS
estimates.

With three or more estimates the analysis has the same shape as
:func:`bayesplain.compare_groups`: every pair with an interval, and partial
pooling available with ``pool=True``.

References
----------
U.S. Census Bureau (2020). *Understanding and Using American Community Survey
Data: What All Data Users Need to Know*, chapter 8. U.S. Government Publishing
Office.
"""

from __future__ import annotations

import numpy as np
from scipy import special, stats

from ._config import get_draws, make_rng
from ._frame import check_nan_policy, column, enforce_nan_policy
from .core import hierarchical
from .frequentist import FrequentistTwin
from .result import Result, Table, _label_width, _missing_note, _wrap

__all__ = ["compare_estimates"]

_COVARIANCE_NOTE = (
    "each estimate is treated as independent of the others. Estimates for "
    "nested or overlapping areas, or for one area in overlapping five-year "
    "periods, are positively correlated, and ignoring that makes the interval "
    "on their difference too wide"
)


def compare_estimates(
    estimates,
    moe=None,
    *,
    labels=None,
    level: float = 0.90,
    pool: bool = False,
    threshold: float = 0.0,
    unit: str = "",
    nan_policy: str = "omit",
    n_draws: int | None = None,
    seed="unset",
    data=None,
) -> Result:
    """Compare published estimates, each with its margin of error.

    Parameters
    ----------
    estimates : array_like or str
        Two or more published estimates, or the name of a column of them in
        ``data``, one row per estimate.
    moe : array_like or str
        The margin of error of each estimate, or a column name.
    labels : sequence of str or str, optional
        A name for each estimate, or the name of a column holding them.
        Defaults to ``'estimate 1'``, ``'estimate 2'``, and so on.
    level : float, default 0.90
        The confidence level the margins of error were published at. The
        American Community Survey publishes 90% margins; most other sources
        publish 95%.
    pool : bool, default False
        With three or more estimates, partially pool them, as in
        :func:`bayesplain.compare_groups`: estimates with large margins of
        error are pulled furthest toward the overall average.
    threshold : float, default 0.0
        With two estimates, the difference the reported probability is
        measured against; with more, the spread between the highest and
        lowest.
    unit : str, optional
        Display unit, e.g. ``"dollars"``.
    nan_policy : {'omit', 'raise'}, default 'omit'
        Whether to drop rows missing an estimate or a margin, which the
        result reports, or to raise an error.
    n_draws : int, optional
        Number of draws. Defaults to the package setting.
    seed : int or None, optional
        Seed for the draws.
    data : data frame, optional
        Where to look up ``estimates``, ``moe``, and ``labels`` when they are
        column names. Rows missing an estimate or a margin are dropped.

    Returns
    -------
    Result
        With two estimates, the headline is their difference, second minus
        first. With more, it is the spread between the highest and lowest,
        and ``.pairwise()`` and ``.groups()`` are what the analysis is for.

    Examples
    --------
    Median household income in two tracts, from the ACS: $61,250 ± $8,420
    and $74,900 ± $9,130. The z-test calls the difference not significant;
    the posterior puts a 96% probability on the second tract being higher.

    >>> import bayesplain as bp
    >>> res = bp.compare_estimates(
    ...     [61_250, 74_900], moe=[8_420, 9_130],
    ...     labels=["Tract 1", "Tract 2"], unit="dollars",
    ... )
    >>> round(res.probability(">", 0), 3)
    0.965
    >>> round(res.frequentist.pvalue, 3)
    0.071
    """
    check_nan_policy(nan_policy)
    values, labels, dropped = _read(estimates, moe, labels, data)
    enforce_nan_policy(nan_policy, dropped, "rows missing an estimate or a margin")
    est, margin = values
    if not 0.0 < level < 1.0:
        raise ValueError(f"level must be between 0 and 1, got {level}.")
    se = margin / special.ndtri(0.5 + level / 2.0)
    n_draws = get_draws() if n_draws is None else int(n_draws)
    rng = make_rng(seed)
    decimals = _decimals_for(float(np.median(se)))
    components = {
        f"{name} ({_short(e)} ± {_short(m)})": stats.norm(e, s)
        for name, e, s, m in zip(labels, est, se, margin)
    }
    notes = [
        f"the margins of error are read as {level:.0%} intervals"
        + (", the ACS convention" if level == 0.90 else "")
        + "; pass level= if they were published at another level",
        _COVARIANCE_NOTE,
    ]
    missing = _missing_note(
        dropped, int(est.size), "rows missing an estimate or a margin"
    )
    if missing:
        notes.insert(0, missing)
    model = (
        "a normal likelihood for each published estimate, with its standard "
        f"error recovered from its {level:.0%} margin of error, and a flat "
        "prior on each true value"
    )
    shared = dict(
        prior=None,
        unit=unit,
        display_scale=1.0,
        decimals=decimals,
        direction_reference=float(threshold),
        components=components,
        component_axis=f"estimate ({unit})" if unit else "estimate",
        n_draws=n_draws,
        n_dropped=dropped,
        no_sensitivity_reason=(
            "compare_estimates puts a flat prior on each true value, which "
            "leaves the published estimate and its margin to speak for "
            "themselves; there is no prior to vary. With three or more, the "
            "choice that changes the answer is pool=True versus pool=False."
        ),
        no_bayes_factor_reason=(
            "compare_estimates computes no Bayes factor: it would need a prior "
            "on how large a difference to expect, which published estimates "
            "give no basis for. The interval answers the question directly."
        ),
        no_predict_reason="compare_estimates does not forecast.",
    )

    if len(labels) == 2:
        if pool:
            raise ValueError("pool=True needs at least three estimates.")
        post = stats.norm(est[1] - est[0], float(np.hypot(se[0], se[1])))
        draws = post.rvs(size=n_draws, random_state=rng)

        def _effects():
            rng_effect = make_rng(seed)
            first = rng_effect.normal(est[0], se[0], size=n_draws)
            second = rng_effect.normal(est[1], se[1], size=n_draws)
            return [
                ("difference", second - first),
                ("ratio", second / first),
                ("percent change", 100.0 * (second / first - 1.0)),
            ]

        return Result(
            quantity=f"difference ({labels[1]} − {labels[0]})",
            draws=draws,
            posterior=post,
            subject="difference",
            analysis="compare_estimates",
            frequentist=_z_test(est, se),
            higher_label=labels[1],
            lower_label=labels[0],
            notes=notes,
            model=model,
            effects=_effects,
            **shared,
        )

    from ._groups import (
        POOLED_PAIRS_NOTE,
        UNPOOLED_PAIRS_NOTE,
        _forest_plot,
        _make_groups_table,
        _pairwise_plot,
    )

    if pool:
        pooling = hierarchical.shrink(est, se)
        joint = hierarchical.shrink_draws(pooling, size=n_draws, rng=rng)
        model += (
            ", partially pooled through a normal population distribution with "
            "a flat prior on its mean and its standard deviation, the latter "
            "integrated on a grid"
        )
        notes.append(
            f"partial pooling is on: the least precise estimate was pulled "
            f"{1.0 - pooling['weights'].min():.0%} of the way toward the "
            f"overall average of {_short(pooling['grand_mean'])}"
        )
    else:
        pooling = None
        joint = rng.normal(est, se, size=(n_draws, est.size))
    group_draws = {name: joint[:, i] for i, name in enumerate(labels)}
    spread = joint.max(axis=1) - joint.min(axis=1)

    result = Result(
        quantity="spread between the highest and lowest estimate",
        draws=spread,
        posterior=None,
        subject="spread between the highest and lowest estimate",
        analysis="compare_estimates",
        frequentist=_homogeneity_test(est, se),
        notes=[
            "The spread reported above cannot be negative, so the probability "
            "of exceeding the threshold is not a test of anything. The table "
            "from .pairwise() is what this analysis is for.",
            *notes,
        ],
        model=model,
        no_effect_reason=(
            "with three or more estimates the effect sizes are the pairwise "
            "differences: .pairwise() reports each one with its interval."
        ),
        next_steps=".pairwise()  .groups()  .plot(kind='forest')",
        **shared,
    )
    result.group_names = list(labels)
    result.group_draws = group_draws
    result.group_sizes = None
    result.pooling = pooling
    result.pairwise = _make_pairwise(
        result, est, se, POOLED_PAIRS_NOTE, UNPOOLED_PAIRS_NOTE
    )
    result.groups = _make_groups_table(result)
    result.custom_plots = {
        "forest": _forest_plot(result),
        "pairwise": _pairwise_plot(result),
    }
    return result


# ---------------------------------------------------------------------------
# Input and the conventional tests
# ---------------------------------------------------------------------------


def _read(estimates, moe, labels, data):
    """Return finite estimates and margins, with one label for each."""
    if moe is None:
        raise ValueError(
            "compare_estimates needs moe=, the margin of error of each "
            "estimate, as published beside it."
        )
    est, _ = column(estimates, data, "estimates")
    margin, _ = column(moe, data, "moe")
    if isinstance(labels, str):
        labels, _ = column(labels, data, "labels")
    est = np.asarray(est, dtype=float).ravel()
    margin = np.asarray(margin, dtype=float).ravel()
    if est.size != margin.size:
        raise ValueError(
            f"there are {est.size} estimates but {margin.size} margins of error; "
            "give one margin for each estimate."
        )
    if labels is None:
        labels = [f"estimate {i + 1}" for i in range(est.size)]
    labels = [str(item) for item in labels]
    if len(labels) != est.size:
        raise ValueError(
            f"labels has {len(labels)} names but there are {est.size} estimates."
        )
    keep = np.isfinite(est) & np.isfinite(margin)
    dropped = int((~keep).sum())
    est, margin = est[keep], margin[keep]
    labels = [name for name, k in zip(labels, keep) if k]
    if (margin < 0).any():
        raise ValueError(
            "a margin of error is negative. The Census Bureau publishes "
            "negative codes in place of a margin (-555555555, for instance, "
            "marks a value controlled to an exact total); drop those rows."
        )
    if (margin == 0).any():
        raise ValueError(
            "a margin of error is zero, which means that value has no sampling "
            "error: it is controlled to an exact total. Compare the others "
            "against it as a fixed number rather than as an estimate."
        )
    if est.size < 2:
        raise ValueError(f"need at least two estimates to compare, got {est.size}.")
    if len(set(labels)) != len(labels):
        raise ValueError("labels must be distinct.")
    return (est, margin), labels, dropped


def _z_test(est, se, level: float = 0.95) -> FrequentistTwin:
    """Run the Census Bureau's z-test for the difference between two estimates."""
    diff = float(est[1] - est[0])
    spread = float(np.hypot(se[0], se[1]))
    z = diff / spread
    crit = special.ndtri(0.5 + level / 2.0)
    return FrequentistTwin(
        test="z-test for two survey estimates",
        statistic_name="z",
        statistic=z,
        pvalue=float(2.0 * stats.norm.sf(abs(z))),
        estimate=diff,
        interval=(diff - crit * spread, diff + crit * spread),
        interval_level=level,
        interval_method="normal, from the margins of error",
        null_statement="the two true values were identical",
    )


def _homogeneity_test(est, se) -> FrequentistTwin:
    """Chi-square test that every estimate shares one true value."""
    weight = 1.0 / se**2
    centre = float((weight * est).sum() / weight.sum())
    q = float((weight * (est - centre) ** 2).sum())
    dof = est.size - 1
    return FrequentistTwin(
        test="chi-square test of equal values",
        statistic_name="chi-square",
        statistic=q,
        pvalue=float(stats.chi2.sf(q, dof)),
        dof=float(dof),
        estimate=float(est.max() - est.min()),
        interval=None,
        interval_method="none reported for the range",
        null_statement="every estimate had the same true value",
    )


def _make_pairwise(result, est, se, pooled_note, unpooled_note):
    """Build ``.pairwise()``: each pair's difference, with the z-test beside it."""
    index = {name: i for i, name in enumerate(result.group_names)}

    def pairwise(level: float = 0.95, only=None) -> Table:
        """Compare every pair of estimates, or only the pairs that matter.

        Parameters
        ----------
        level : float, default 0.95
            Credible level for each interval.
        only : sequence, optional
            Restrict to specific pairs, as ``[(name_a, name_b), ...]``.

        Returns
        -------
        Table
            For each pair: the difference, its credible interval, the
            probability the first is higher, and the z-test's p-value.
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
                        f"unknown estimate {name!r}; available: {', '.join(names)}."
                    )
        tail = (1.0 - level) / 2.0
        width = _label_width([f"{a} − {b}" for a, b in pairs])
        lines = [
            "PAIRWISE COMPARISONS"
            + (" (partially pooled)" if result.pooling is not None else ""),
            "",
            f"{'comparison':<{width}}{'difference':>12}{f'{level:.0%} interval':>24}"
            f"{'P(1st>2nd)':>11}{'z-test p':>10}",
            "-" * (width + 57),
        ]
        rows = []
        for a, b in pairs:
            diff = result.group_draws[a] - result.group_draws[b]
            lo, mid, hi = np.quantile(diff, [tail, 0.5, 1.0 - tail])
            prob = float((diff > 0).mean())
            i, j = index[a], index[b]
            z = (est[i] - est[j]) / np.hypot(se[i], se[j])
            p = float(2.0 * stats.norm.sf(abs(z)))
            span = f"{result._fmt_range(lo, hi)}".removesuffix(result.unit).strip()
            lines.append(
                f"{f'{a} − {b}':<{width}}"
                f"{result._fmt(mid).removesuffix(result.unit).strip():>12}"
                f"{span:>24}{prob:>11.3f}{p:>10.3g}"
            )
            rows.append(
                {
                    "first": a,
                    "second": b,
                    "difference": float(mid),
                    "interval_low": float(lo),
                    "interval_high": float(hi),
                    "interval_level": level,
                    "probability_first_higher": prob,
                    "z_test_p_value": p,
                }
            )
        lines += [""]
        lines += _wrap(
            pooled_note if result.pooling is not None else unpooled_note,
            prefix="Note: ",
        )
        lines += _wrap(
            "the z-test p-values are uncorrected and use the published "
            "estimates, not the pooled ones.",
            prefix="Also: ",
        )
        return Table("\n".join(lines), rows)

    return pairwise


def _short(value: float) -> str:
    """Format a published figure compactly."""
    value = float(value)
    if abs(value) >= 1000:
        return f"{value:,.0f}"
    return f"{value:.3g}"


def _decimals_for(se: float) -> int:
    """Show an estimate to roughly the precision its standard error supports."""
    if not np.isfinite(se) or se <= 0:
        return 2
    return int(min(6, max(0, 1 - np.floor(np.log10(se)))))
