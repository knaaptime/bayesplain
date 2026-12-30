"""Comparing many groups, without an omnibus test.

The frequentist counterpart is one-way ANOVA (week 9), and this is where the
package diverges from convention most deliberately.

ANOVA answers "is there a difference somewhere among these groups?" That is
almost never the question a planner has. "Is district A different from district
C, and by how much?" is a question you can act on; "there is a difference
somewhere among the six" is not. So the default output here is every pairwise
comparison with a credible interval, not an omnibus statistic.

Multiple comparisons still matter here, and the reason is worth saying out
loud. Each interval on its own is an honest description of one pair. The
trouble is selection: a table of fifteen pairs invites reading off the largest
gap, and among groups that are really alike the largest unpooled gap overstates
the real one. Partial pooling, ``pool=True``, is the remedy. It learns from the
groups how different groups like these tend to be and pulls every estimate
toward that, so the largest gap is no longer inflated, and the pooled table can
be read without a Tukey correction (Gelman, Hill, and Yajima, 2012).

References
----------
Gelman, A., Hill, J., and Yajima, M. (2012). Why we (usually) don't have to
worry about multiple comparisons. *Journal of Research on Educational
Effectiveness*, 5(2), 189-211.

There is deliberately no omnibus Bayes factor. See :meth:`Result.bayes_factor`
on a result from this function for the reasoning, and use ``.pairwise()``,
which reports a validated JZS Bayes factor for each pair that matters.
"""

from __future__ import annotations

import numpy as np

from . import frequentist
from ._config import get_draws, make_rng, records_seed
from ._frame import (
    check_nan_policy,
    column,
    enforce_nan_policy,
    n_missing,
    read_weights,
    split_by,
)
from ._style import _color
from .core import hierarchical, normal_t
from .core import weights as weights_core
from .result import (
    Result,
    _missing_note,
    _table,
    _weighting_note,
)

__all__: list[str] = []


@records_seed
def compare_several_means(
    x,
    by=None,
    *,
    labels=None,
    pool: bool = False,
    threshold: float = 0.0,
    unit: str = "",
    weights=None,
    nan_policy: str = "omit",
    n_draws: int | None = None,
    seed="unset",
    data=None,
) -> Result:
    """Compare the averages of three or more groups, for :func:`compare_means`.

    Parameters
    ----------
    x : mapping, sequence of array_like, array_like, or str
        The observations. Accepts a ``{name: values}`` mapping, a sequence of
        arrays (one per group), a flat array of values paired with ``by``, or
        the name of a column in ``data``:
        ``compare_means("rent", by="district", data=df)``.
    by : array_like or str, optional
        Group label for each observation, or the name of the column holding
        the labels.
    labels : sequence of str, optional
        Group names, when they cannot be read from ``x``.
    pool : bool, default False
        Partially pool the group estimates, pulling each toward the overall
        average in proportion to how noisy it is. Small groups get pulled the
        furthest, which stops the smallest site from winning the ranking on
        noise alone. How far to pull is learned from the groups, with its
        uncertainty carried into every interval. Pooled estimates are also
        what let a table of every pair be read without a correction for
        multiple comparisons.
    threshold : float, default 0.0
        The spread the reported probability is measured against.
    unit : str, optional
        Display unit.
    weights : array_like or str, optional
        Survey weights, one per row, or the name of a column of them in
        ``data``; needs the observations as one column split by ``by``. Each
        group's weighted mean and spread enter its posterior with its
        effective sample size. See :mod:`bayesplain.core.weights`.
    nan_policy : {'omit', 'raise'}, default 'omit'
        Whether to drop observations or group labels that are missing,
        which the result reports, or to raise an error.
    n_draws : int, optional
        Number of draws. Defaults to the package setting.
    seed : int or None, optional
        Seed for the draws.
    data : data frame, optional
        Where to look up ``x`` and ``by`` when they are column names.

    Returns
    -------
    Result
        The headline quantity is the spread between the highest and lowest
        group average. Call ``.pairwise()`` for the comparison table that this
        analysis is really about, and ``.plot_forest()`` to see the
        groups ranked with their uncertainty.

    Examples
    --------
    >>> import numpy as np, bayesplain as bp
    >>> rng = np.random.default_rng(0)
    >>> data = {
    ...     "North": rng.normal(12, 3, 40),
    ...     "South": rng.normal(15, 3, 38),
    ...     "East": rng.normal(12.5, 3, 45),
    ... }
    >>> res = bp.compare_means(data, unit="days")
    >>> len(res.components)
    3
    >>> res.pairwise()                 # doctest: +SKIP
    """
    check_nan_policy(nan_policy)
    unlabeled = 0
    if data is not None or isinstance(x, str) or isinstance(by, str):
        if not (isinstance(x, str) and isinstance(by, str)):
            raise ValueError(
                "with a data frame, name both columns: "
                "compare_means('value column', by='group column', data=df)."
            )
        observations, _ = column(x, data, "x")
        keys, by_name = column(by, data, "by")
        unlabeled = n_missing(keys)
        if weights is None:
            names, samples = split_by(observations, keys, by_name)
        else:
            w_all = read_weights(weights, data, int(np.size(observations)))
            names, index = split_by(np.arange(np.size(observations)), keys, by_name)
            values = np.asarray(observations, dtype=float).ravel()
            samples = [values[i] for i in index]
            weight_split = [w_all[i] for i in index]
        samples = [np.asarray(s, dtype=float) for s in samples]
    elif weights is not None:
        if by is None:
            raise ValueError(
                "weights= needs one row per case: compare_means('value', "
                "by='group', weights='weight', data=df), or x, by, and weights "
                "as three aligned arrays."
            )
        values = np.asarray(getattr(x, "to_numpy", lambda: x)(), dtype=float).ravel()
        keys = np.asarray(getattr(by, "to_numpy", lambda: by)(), dtype=object).ravel()
        w_all = read_weights(weights, None, values.size)
        n_missing(values, keys)  # refuses columns that do not line up
        order = list(dict.fromkeys(keys.tolist()))
        names = [str(k) for k in order]
        samples = [values[keys == k] for k in order]
        weight_split = [w_all[keys == k] for k in order]
    else:
        names, samples = _read_groups(x, by, labels)
    n_groups = len(names)
    if n_groups < 3:
        raise ValueError(
            f"compare_several_means is for three or more groups, got {n_groups}."
        )
    if weights is None:
        blank = sum(
            int((~np.isfinite(np.asarray(s, dtype=float))).sum()) for s in samples
        )
    else:
        keeps = [
            np.isfinite(s) & np.isfinite(w)
            for s, w in zip(samples, weight_split, strict=True)
        ]
        blank = sum(int((~k).sum()) for k in keeps)
        samples = [s[k] for s, k in zip(samples, keeps, strict=True)]
        weight_split = [w[k] for w, k in zip(weight_split, keeps, strict=True)]
    dropped = unlabeled + blank
    enforce_nan_policy(nan_policy, dropped)
    n_draws = get_draws() if n_draws is None else int(n_draws)
    rng = make_rng(seed)

    if weights is None:
        stats_per_group = [
            normal_t.summarise(s, name) for s, name in zip(samples, names, strict=True)
        ]
    else:
        stats_per_group = [
            weights_core.weighted_mean_sd(s, w)
            for s, w in zip(samples, weight_split, strict=True)
        ]
    cases = int(sum(np.isfinite(np.asarray(s, dtype=float)).sum() for s in samples))
    sizes = np.array([item[0] for item in stats_per_group], dtype=float)
    means = np.array([item[1] for item in stats_per_group], dtype=float)
    sds = np.array([item[2] for item in stats_per_group], dtype=float)
    errors = sds / np.sqrt(sizes)

    pooling = hierarchical.shrink(means, errors, df=sizes - 1) if pool else None
    group_draws = _group_draws(
        names, sizes, means, sds, pooling, n_draws=n_draws, rng=rng
    )
    stacked = np.column_stack([group_draws[name] for name in names])

    # The honest replacement for an omnibus test: how far apart are the best
    # and worst groups, with uncertainty carried through.
    spread = stacked.max(axis=1) - stacked.min(axis=1)
    twin = (
        frequentist.one_way_anova(samples)
        if weights is None
        else frequentist.weighted_one_way_anova(samples, weight_split)
    )

    notes = _build_notes(names, sizes, pooling, threshold)
    missing = _missing_note(dropped, cases)
    if missing:
        notes.append(missing)
    if weights is not None:
        notes.append(_weighting_note(cases, float(sizes.sum())))

    result = Result(
        quantity="spread between the highest and lowest group average",
        draws=spread,
        posterior=None,
        prior=None,
        subject="spread between the highest and lowest group",
        analysis="compare_means",
        frequentist=twin,
        log_bf10=None,
        unit=unit,
        display_scale=1.0,
        decimals=2,
        direction_reference=float(threshold),
        components={
            f"{name} (n={int(size)})": group_draws[name]
            for name, size in zip(names, sizes, strict=True)
        },
        component_axis=f"group average ({unit})" if unit else "group average",
        n_draws=n_draws,
        n=cases,
        n_dropped=dropped,
        n_effective=None if weights is None else float(sizes.sum()),
        notes=notes,
        no_sensitivity_reason=(
            "compare_means uses the reference prior on each of three or more "
            "groups, so there "
            "is no prior to vary."
        ),
        no_bayes_factor_reason=(
            "compare_means computes no omnibus Bayes factor for three or more "
            "groups; .pairwise() "
            "reports one for each pair."
        ),
        next_steps=(
            ".pairwise()  .groups()  .plot_forest()  compare_means(..., pool=True)"
        ),
        no_effect_reason=(
            "with three or more groups the effect sizes are the pairwise "
            "differences in .pairwise()."
        ),
        model=(
            "independent normal likelihoods for the groups, the reference "
            "prior on each group's standard deviation, and the group averages "
            "partially pooled through a normal population distribution with a "
            "flat prior on its mean and its standard deviation, the latter "
            "integrated on a grid; each group's standard error was treated as "
            "known after widening it for small samples"
            if pool
            else "independent normal likelihoods for the groups and the "
            "reference prior on each group's average and standard deviation"
        ),
    )

    # Attach the group-level machinery the pairwise views need.
    result.group_names = names
    result.group_draws = group_draws
    result.group_sizes = sizes
    result.group_means = means
    result.group_sds = sds
    result.pooling = pooling
    result.pairwise = _make_pairwise(result)
    result.groups = _make_groups_table(result)
    result.custom_plots = {
        "forest": _forest_plot(result),
        "pairwise": _pairwise_plot(result),
    }
    return result


# ---------------------------------------------------------------------------
# Input handling
# ---------------------------------------------------------------------------


def _read_groups(data, by, labels):
    """Normalize the several accepted input shapes into names and arrays."""
    if by is not None:
        values = np.asarray(getattr(data, "to_numpy", lambda: data)()).ravel()
        keys = np.asarray(getattr(by, "to_numpy", lambda: by)()).ravel()
        if values.size != keys.size:
            raise ValueError(
                f"data has {values.size} values but by has {keys.size} labels; "
                "they must line up one to one."
            )
        names = [str(k) for k in dict.fromkeys(keys.tolist())]
        samples = [values[keys == name] for name in dict.fromkeys(keys.tolist())]
        return names, samples

    if hasattr(data, "items") and not hasattr(data, "ndim"):
        names = [str(k) for k in data]
        return names, [np.asarray(v, dtype=float).ravel() for v in data.values()]

    samples = [np.asarray(group, dtype=float).ravel() for group in data]
    if labels is None:
        names = [f"group {i + 1}" for i in range(len(samples))]
    else:
        names = [str(item) for item in labels]
        if len(names) != len(samples):
            raise ValueError(
                f"labels has {len(names)} names but data has {len(samples)} groups."
            )
    return names, samples


def _group_draws(names, sizes, means, sds, pooling, n_draws, rng):
    """Posterior draws for each group's average, pooled or not.

    Pooled draws are joint: every group in one draw shares the same overall
    average and spread, which is what makes a pairwise difference correct.
    """
    if pooling is not None:
        joint = hierarchical.shrink_draws(pooling, size=n_draws, rng=rng)
        return {name: joint[:, i] for i, name in enumerate(names)}
    draws = {}
    for i, name in enumerate(names):
        posterior = normal_t.mean_posterior(
            float(sizes[i]), float(means[i]), float(sds[i])
        )
        draws[name] = posterior.rvs(size=n_draws, random_state=rng)
    return draws


def _build_notes(names, sizes, pooling, threshold):
    """Caveats specific to this comparison."""
    notes = [
        f"The spread is non-negative, so P(above {threshold:g}) is not a "
        "test; .pairwise() compares the groups."
    ]
    smallest = int(sizes.min())
    # The advice to pool is moot once pooling is on.
    if smallest < 15 and pooling is None:
        notes.append(
            f"The smallest group has {smallest} observations, so its average "
            "is the most extreme by chance; pool=True shrinks it."
        )
    if pooling is not None:
        pulled = float(1.0 - pooling["weights"].min())
        notes.append(
            f"Partially pooled: the least precise group moves {pulled:.0%} of "
            f"the way to the overall average, {pooling['grand_mean']:.2f}; the "
            "pooling strength is estimated and its uncertainty included."
        )
    return notes


#: What the pairwise tables say about multiple comparisons, pooled or not.
POOLED_PAIRS_NOTE = (
    "Partially pooled estimates, which shrink differences among similar "
    "groups toward zero; no multiple-comparisons correction is applied "
    "(Gelman, Hill, and Yajima 2012)."
)
UNPOOLED_PAIRS_NOTE = (
    "Unpooled estimates: among similar groups the largest difference is "
    "overstated, and with six identical groups an interval excludes zero "
    "about a third of the time."
)


# ---------------------------------------------------------------------------
# The pairwise view, which is the point of this analysis
# ---------------------------------------------------------------------------


def _make_pairwise(result):
    """Build the ``.pairwise()`` method bound to this result."""

    def pairwise(level: float = 0.95, only=None, rope=None):
        """Compare every pair of groups, or only the pairs that matter.

        Parameters
        ----------
        level : float, default 0.95
            Credible level for each interval.
        only : sequence, optional
            Restrict to specific pairs, as ``[(name_a, name_b), ...]``. Run
            only the comparisons your decision actually turns on -- there is no
            statistical penalty for restraint here, but there is a reader's
            one.
        rope : tuple of float, optional
            A region of practical equivalence applied to every pair, which
            turns each row's verdict from "different" into "different enough
            to act on".

        Returns
        -------
        pandas.DataFrame
            One row per pair, indexed by ``"first − second"``: the estimated
            difference, its credible interval, the probability that the first
            group is higher, and a JZS Bayes factor for that pair, with
            ``rope_verdict`` when ``rope=`` is given. ``attrs["notes"]`` says
            how to read them.
        """
        from .core import normal_t as nt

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
                if name not in result.group_draws:
                    raise ValueError(
                        f"unknown group {name!r}; available: {', '.join(names)}."
                    )

        index = {name: i for i, name in enumerate(names)}
        rows = []
        for a, b in pairs:
            diff = result.group_draws[a] - result.group_draws[b]
            lo, hi = np.quantile(diff, [(1 - level) / 2, 1 - (1 - level) / 2])
            i, j = index[a], index[b]
            n1, n2 = float(result.group_sizes[i]), float(result.group_sizes[j])
            # The validated two-sample JZS integral for each pair, rather than
            # an omnibus number this package does not compute.
            twin = _two_sample_t(
                result.group_means[i],
                result.group_sds[i],
                n1,
                result.group_means[j],
                result.group_sds[j],
                n2,
            )
            log_bf = nt.log_bayes_factor_ttest(
                twin, n_effective=n1 * n2 / (n1 + n2), df=n1 + n2 - 2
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
        return _table(
            rows,
            index="comparison",
            notes=[
                POOLED_PAIRS_NOTE
                if result.pooling is not None
                else UNPOOLED_PAIRS_NOTE,
                "Bayes factors use each pair's own data with one shared "
                "spread, not the pooled estimates; approximate when the "
                "spreads differ.",
            ],
        )

    return pairwise


def _make_groups_table(result, scale: float = 1.0, counts=None):
    """Build the ``.groups()`` method: each group's own estimate."""

    def groups(level: float = 0.95):
        """Each group's estimate, with its credible interval.

        Parameters
        ----------
        level : float, default 0.95
            Credible level.

        Returns
        -------
        pandas.DataFrame
            One row per group, indexed by its name, partially pooled if the
            analysis was, with ``weight`` the share of its own estimate each
            group keeps.
        """
        tail = (1.0 - level) / 2.0
        pooled = result.pooling is not None
        sizes = counts if counts is not None else result.group_sizes
        rows = []
        for i, name in enumerate(result.group_names):
            lo, mid, hi = np.quantile(result.group_draws[name], [tail, 0.5, 1.0 - tail])
            row = {"group": name}
            if sizes is not None:
                row["n"] = float(sizes[i])
            row.update(
                estimate=float(mid),
                interval_low=float(lo),
                interval_high=float(hi),
                interval_level=level,
            )
            if pooled:
                row["weight"] = float(result.pooling["weights"][i])
            rows.append(row)
        notes = ["Medians and equal-tailed intervals."]
        if scale == 100.0:
            notes.append("Estimates are proportions; multiply by 100 for percentages.")
        if pooled:
            notes.append("weight is the share of its own estimate each group keeps.")
        return _table(rows, index="group", notes=notes)

    return groups


def _two_sample_t(mean1, sd1, n1, mean2, sd2, n2) -> float:
    """Welch t statistic from summary statistics."""
    se = np.sqrt(sd1**2 / n1 + sd2**2 / n2)
    return float((mean1 - mean2) / se)


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------


def _forest_plot(result):
    """Group averages with credible intervals, ranked."""

    def draw(ax):
        names = result.group_names
        scale = getattr(result, "group_scale", 1.0)
        order = sorted(names, key=lambda n: np.median(result.group_draws[n]))
        for row, name in enumerate(order):
            sample = result.group_draws[name] * scale
            lo, hi = np.quantile(sample, [0.025, 0.975])
            inner = np.quantile(sample, [0.25, 0.75])
            ax.plot([lo, hi], [row, row], color=_color("fill"), lw=1.6, zorder=2)
            ax.plot(inner, [row, row], color=_color("main"), lw=5, zorder=3)
            ax.plot(
                np.median(sample),
                row,
                "o",
                color="white",
                markeredgecolor=_color("main"),
                markersize=7,
                zorder=4,
            )
        if result.pooling is not None:
            ax.axvline(
                result.pooling["grand_mean"] * scale,
                color=_color("accent"),
                ls="--",
                lw=1.2,
                zorder=1,
                label="overall average",
            )
            ax.legend(frameon=False, loc="lower right")
        ax.set_yticks(range(len(order)))
        ax.set_yticklabels(order)
        ax.set_xlabel(result.component_axis)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.set_title(
            "each group's average, with 50% and 95% credible intervals",
            fontsize=10,
        )
        return ax

    return draw


def _pairwise_plot(result):
    """Every pairwise difference, with zero marked."""

    def draw(ax):
        names = result.group_names
        scale = getattr(result, "group_scale", 1.0)
        pairs = [
            (names[i], names[j])
            for i in range(len(names))
            for j in range(i + 1, len(names))
        ]
        for row, (a, b) in enumerate(pairs):
            diff = (result.group_draws[a] - result.group_draws[b]) * scale
            lo, hi = np.quantile(diff, [0.025, 0.975])
            crosses = lo < 0 < hi
            color = _color("muted") if crosses else _color("main")
            ax.plot([lo, hi], [row, row], color=color, lw=1.6, zorder=2)
            ax.plot(
                np.median(diff),
                row,
                "o",
                color="white",
                markeredgecolor=color,
                markersize=7,
                zorder=4,
            )
        ax.axvline(0, color=_color("accent"), lw=1.2, zorder=1)
        ax.set_yticks(range(len(pairs)))
        ax.set_yticklabels([f"{a} − {b}" for a, b in pairs])
        ax.set_xlabel(f"difference ({result.unit})" if result.unit else "difference")
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.set_title("pairs whose interval crosses zero are shown faded", fontsize=10)
        return ax

    return draw
