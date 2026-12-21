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
from ._config import get_draws, make_rng
from ._frame import (
    check_nan_policy,
    column,
    enforce_nan_policy,
    n_missing,
    read_weights,
    split_by,
)
from .core import hierarchical, normal_t
from .core import weights as weights_core
from .result import (
    Result,
    Table,
    _decimals_for,
    _fixed,
    _format_bf,
    _label_width,
    _missing_note,
    _weighting_note,
    _wrap,
)

__all__ = ["compare_groups"]


def compare_groups(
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
    """Compare the averages of three or more groups.

    Parameters
    ----------
    x : mapping, sequence of array_like, array_like, or str
        The observations. Accepts a ``{name: values}`` mapping, a sequence of
        arrays (one per group), a flat array of values paired with ``by``, or
        the name of a column in ``data``:
        ``compare_groups("rent", by="district", data=df)``.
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
        analysis is really about, and ``.plot(kind='forest')`` to see the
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
    >>> res = bp.compare_groups(data, unit="days")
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
                "compare_groups('value column', by='group column', data=df)."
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
                "weights= needs one row per case: compare_groups('value', "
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
            f"compare_groups is for three or more groups, got {n_groups}. For "
            "exactly two, use compare_means(), which gives an exact posterior "
            "for the difference."
        )
    if weights is None:
        blank = sum(
            int((~np.isfinite(np.asarray(s, dtype=float))).sum()) for s in samples
        )
    else:
        keeps = [np.isfinite(s) & np.isfinite(w) for s, w in zip(samples, weight_split)]
        blank = sum(int((~k).sum()) for k in keeps)
        samples = [s[k] for s, k in zip(samples, keeps)]
        weight_split = [w[k] for w, k in zip(weight_split, keeps)]
    dropped = unlabeled + blank
    enforce_nan_policy(nan_policy, dropped)
    n_draws = get_draws() if n_draws is None else int(n_draws)
    rng = make_rng(seed)

    if weights is None:
        stats_per_group = [
            normal_t.summarise(s, name) for s, name in zip(samples, names)
        ]
    else:
        stats_per_group = [
            weights_core.weighted_mean_sd(s, w) for s, w in zip(samples, weight_split)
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
        analysis="compare_groups",
        frequentist=twin,
        log_bf10=None,
        unit=unit,
        display_scale=1.0,
        decimals=2,
        direction_reference=float(threshold),
        components={
            f"{name} (n={int(size)})": group_draws[name]
            for name, size in zip(names, sizes)
        },
        component_axis=f"group average ({unit})" if unit else "group average",
        n_draws=n_draws,
        n=cases,
        n_dropped=dropped,
        n_effective=None if weights is None else float(sizes.sum()),
        notes=notes,
        no_sensitivity_reason=(
            "compare_groups has no prior to vary: the group posteriors use the "
            "standard reference prior and are fixed by the data alone. The "
            "choice that does change the answer here is pool=True versus "
            "pool=False, so run it both ways and compare the rankings — that "
            "is the sensitivity analysis this method calls for."
        ),
        no_bayes_factor_reason=(
            "compare_groups deliberately computes no omnibus Bayes factor. "
            "The omnibus question — 'is there a difference somewhere among "
            "these groups?' — is one a planner almost never needs answered, "
            "and grading the evidence for it would mean choosing a prior over "
            "every pattern of group differences at once. Use .pairwise(), "
            "which reports a validated Bayes factor for each pair you actually "
            "care about."
        ),
        next_steps=(
            ".pairwise()  .groups()  .plot(kind='forest')  "
            "compare_groups(..., pool=True)"
        ),
        no_effect_reason=(
            "with three or more groups the effect sizes are the pairwise "
            "differences: .pairwise() reports each one with its interval, and "
            ".groups() each group's average."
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
        f"The spread reported above cannot be negative, so P(above "
        f"{threshold:g}) is not a test of anything. The comparison table from "
        ".pairwise() is what this analysis is for."
    ]
    smallest = int(sizes.min())
    if smallest < 15:
        notes.append(
            f"the smallest group has {smallest} observations; it will look "
            "more extreme than it is, which is exactly what pool=True corrects"
        )
    if pooling is not None:
        pulled = float(1.0 - pooling["weights"].min())
        notes.append(
            f"partial pooling is on: the least precise group was pulled "
            f"{pulled:.0%} of the way toward the overall average of "
            f"{pooling['grand_mean']:.2f}. How far to pull is learned from "
            "the groups themselves, and the uncertainty in it is part of "
            "every interval"
        )
    return notes


#: What the pairwise tables say about multiple comparisons, pooled or not.
POOLED_PAIRS_NOTE = (
    "These estimates are partially pooled, which is what lets every row be "
    "read at face value. Among groups that are really alike, pooling pulls "
    "their differences toward zero, so picking out the largest gap does not "
    "overstate it. No multiple-comparisons correction is applied or needed "
    "(Gelman, Hill, and Yajima, 2012)."
)
UNPOOLED_PAIRS_NOTE = (
    "These estimates are not pooled. Each row is right on its own, but a "
    "table of rows invites picking out the largest gap, and among groups that "
    "are really alike the largest unpooled gap overstates the real one: with "
    "six identical groups, one or more intervals exclude zero about a third "
    "of the time. Before ranking groups or picking out pairs, rerun with "
    "pool=True."
)


# ---------------------------------------------------------------------------
# The pairwise view, which is the point of this analysis
# ---------------------------------------------------------------------------


def _make_pairwise(result):
    """Build the ``.pairwise()`` method bound to this result."""

    def pairwise(level: float = 0.95, only=None, rope=None) -> Table:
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
        Table
            A table with, for each pair, the estimated difference, its credible
            interval, the probability that the first group is higher, and a
            JZS Bayes factor for that pair.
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

        pct = f"{level:.0%}"
        width = _label_width([f"{a} − {b}" for a, b in pairs])
        index = {name: i for i, name in enumerate(names)}
        rows = {}
        for a, b in pairs:
            diff = result.group_draws[a] - result.group_draws[b]
            lo, hi = np.quantile(diff, [(1 - level) / 2, 1 - (1 - level) / 2])
            prob = float((diff > 0).mean())
            rows[(a, b)] = {
                "first": a,
                "second": b,
                "difference": float(np.median(diff)),
                "interval_low": float(lo),
                "interval_high": float(hi),
                "interval_level": level,
                "probability_first_higher": prob,
            }
        values = [
            v
            for r in rows.values()
            for v in (r["difference"], r["interval_low"], r["interval_high"])
        ]
        d = _decimals_for(values)
        spans = {
            key: f"{_fixed(r['interval_low'], d)} to {_fixed(r['interval_high'], d)}"
            for key, r in rows.items()
        }
        span_width = max(22, *(len(v) + 2 for v in spans.values()))
        lines = [
            "PAIRWISE COMPARISONS"
            + (" (partially pooled)" if result.pooling is not None else ""),
            "",
            f"{'comparison':<{width}}{'difference':<12}"
            f"{pct + ' interval':<{span_width}}{'P(1st>2nd)':>11}",
            "-" * (width + 12 + span_width + 11),
        ]
        for (a, b), r in rows.items():
            lines.append(
                f"{f'{a} − {b}':<{width}}{_fixed(r['difference'], d):<12}"
                f"{spans[(a, b)]:<{span_width}}{r['probability_first_higher']:>11.3f}"
            )

        # Per-pair Bayes factors, which are the validated two-sample JZS
        # integral rather than an omnibus number this package does not compute.
        lines += ["", f"{'comparison':<{width}}{'BF10 (JZS)':>12}   verdict"]
        lines += ["-" * (width + 46)]
        for a, b in pairs:
            i, j = index[a], index[b]
            n1, n2 = float(result.group_sizes[i]), float(result.group_sizes[j])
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
                bf = np.exp(log_bf)
            verdict = (
                "favors a difference"
                if log_bf > np.log(3)
                else ("favors no difference" if log_bf < -np.log(3) else "inconclusive")
            )
            lines.append(f"{f'{a} − {b}':<{width}}{_format_bf(log_bf):>12}   {verdict}")
            rows[(a, b)]["bf10"] = float(bf)

        if rope is not None:
            low, high = sorted(float(v) for v in rope)
            lines += ["", f"AGAINST A ROPE OF {low:g} TO {high:g}", "-" * 76]
            for a, b in pairs:
                diff = result.group_draws[a] - result.group_draws[b]
                lo, hi = np.quantile(diff, [(1 - level) / 2, 1 - (1 - level) / 2])
                if lo >= low and hi <= high:
                    verdict = "practically equivalent"
                elif hi < low or lo > high:
                    verdict = "practically different"
                else:
                    verdict = "too uncertain to call"
                lines.append(f"{f'{a} − {b}':<{width}}{verdict}")
                rows[(a, b)]["rope_verdict"] = verdict

        lines += [""]
        lines += _wrap(
            POOLED_PAIRS_NOTE if result.pooling is not None else UNPOOLED_PAIRS_NOTE,
            prefix="Note: ",
        )
        lines += _wrap(
            "the Bayes factors use each pair's own data, not the pooled "
            "estimates. They are an approximation when two groups' spreads "
            "differ: the formula assumes one shared spread and is given "
            "Welch's t.",
            prefix="Also: ",
        )
        return Table("\n".join(lines), rows.values())

    return pairwise


def _make_groups_table(result, scale: float = 1.0, counts=None):
    """Build the ``.groups()`` method: each group's own estimate."""

    def groups(level: float = 0.95) -> Table:
        """Each group's estimate, with its credible interval.

        Parameters
        ----------
        level : float, default 0.95
            Credible level.

        Returns
        -------
        Table
            One row per group, partially pooled if the analysis was;
            ``.to_frame()`` for a data frame.
        """
        tail = (1.0 - level) / 2.0
        pct = f"{level:.0%}"
        pooled = result.pooling is not None
        sizes = counts if counts is not None else result.group_sizes
        has_n = sizes is not None
        lines = [
            "EACH GROUP" + (" (partially pooled)" if pooled else ""),
            "",
            f"{'group':<26}"
            + (f"{'n':>8}" if has_n else "")
            + f"{'estimate':>12}{pct + ' interval':>26}"
            + (f"{'weight':>8}" if pooled else ""),
            "-" * (64 + 8 * has_n + 8 * pooled),
        ]
        rows = []
        quantiles = [
            np.quantile(result.group_draws[name], [tail, 0.5, 1.0 - tail])
            for name in result.group_names
        ]
        d = _decimals_for([v * scale for q in quantiles for v in q])
        for i, name in enumerate(result.group_names):
            lo, mid, hi = quantiles[i]
            row = {"group": name}
            if has_n:
                row["n"] = float(sizes[i])
            row.update(
                estimate=float(mid),
                interval_low=float(lo),
                interval_high=float(hi),
                interval_level=level,
            )
            line = (
                f"{name[:25]:<26}"
                + (f"{sizes[i]:>8,.0f}" if has_n else "")
                + f"{_fixed(mid * scale, d):>12}"
                + f"{f'{_fixed(lo * scale, d)} to {_fixed(hi * scale, d)}':>26}"
            )
            if pooled:
                row["weight"] = float(result.pooling["weights"][i])
                line += f"{row['weight']:>8.2f}"
            rows.append(row)
            lines.append(line)
        if scale == 100.0:
            lines += ["", "Estimates are percentages."]
        if pooled:
            lines += [""] + _wrap(
                "weight is the share of its own estimate each group keeps; the "
                "rest comes from the overall average.",
                prefix="Note: ",
            )
        return Table("\n".join(lines), rows)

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
            ax.plot([lo, hi], [row, row], color="#4a4e69", lw=1.6, zorder=2)
            ax.plot(inner, [row, row], color="#22223b", lw=5, zorder=3)
            ax.plot(
                np.median(sample),
                row,
                "o",
                color="white",
                markeredgecolor="#22223b",
                markersize=7,
                zorder=4,
            )
        if result.pooling is not None:
            ax.axvline(
                result.pooling["grand_mean"] * scale,
                color="#c9184a",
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
            color = "#9a8c98" if crosses else "#22223b"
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
        ax.axvline(0, color="#c9184a", lw=1.2, zorder=1)
        ax.set_yticks(range(len(pairs)))
        ax.set_yticklabels([f"{a} − {b}" for a, b in pairs])
        ax.set_xlabel(f"difference ({result.unit})" if result.unit else "difference")
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.set_title("pairs whose interval crosses zero are shown faded", fontsize=10)
        return ax

    return draw
