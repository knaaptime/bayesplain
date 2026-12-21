"""One categorical variable, and whether its shares match what you expected.

The frequentist counterpart is the chi-square goodness-of-fit test: are
collisions spread evenly across the days of the week, do a program's
enrollees match the neighborhood's demographics, did this year's complaints
fall into the same categories as last year's. It completes the chi-square half
of an introductory course alongside :func:`bayesplain.contingency`.

As with a table, the test hands back a statistic and a p-value and nothing
about *which* categories are off or by how much. A posterior over the shares
answers both: each category's share gets its own interval, and an overall
effect size -- Cohen's w -- gets a full posterior.

That posterior is centered on the expected shares, with the strength of the
pull learned from the data. A flat prior would be simpler and is badly wrong
here: w adds up the noise in every share without letting any of it cancel, so
data matching the expected shares exactly would still report a departure, and
with ten categories a flat prior flags at least one share as off nearly half
the time.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace

import numpy as np

from . import frequentist, priors
from ._config import get_draws, make_rng
from ._frame import (
    _present,
    check_nan_policy,
    column,
    enforce_nan_policy,
    n_missing,
    read_weights,
)
from .core import dirichlet_multinomial as dm
from .core import weights as weights_core
from .result import Result, Table, _missing_note, _weighting_note, _wrap

__all__ = ["categories", "SMALL_EFFECT_W"]

#: Cohen's conventional bar for a small departure from the expected shares,
#: and the default threshold. Like Cramer's V, w cannot be negative, so a
#: posterior puts no mass at zero and P(w > 0) says nothing; a named bar is
#: the honest replacement.
SMALL_EFFECT_W = 0.1


def categories(
    x,
    expected=None,
    *,
    prior="uninformed",
    labels=None,
    threshold: float | None = None,
    weights=None,
    nan_policy: str = "omit",
    n_draws: int | None = None,
    seed="unset",
    data=None,
) -> Result:
    """Compare how one categorical variable splits against expected shares.

    Parameters
    ----------
    x : array_like, mapping, pandas Series, or str
        Either the counts in each category -- a list of numbers, a
        ``{category: count}`` mapping, or the output of
        ``Series.value_counts()`` -- or the raw observations themselves, one
        label per case, which are tallied for you; or the name of a column of
        them in ``data``.
    expected : array_like or mapping, optional
        The shares each category should hold. Defaults to equal shares.
        Given as shares or as counts (it is normalized), in the same order as
        the categories, or as a ``{category: share}`` mapping.
    prior : str, float, or ConcentrationPrior, default 'uninformed'
        Dirichlet concentration over the category shares, centered on the
        expected shares, for the Bayes factor: ``'uninformed'`` is worth one
        observation per category, spread in the expected proportions. The
        intervals do not use it: their prior is centered on the expected shares
        with a strength learned from the data. See
        :func:`bayesplain.priors.describe`.
    labels : sequence of str, optional
        Category names, when they cannot be read from ``x``.
    threshold : float, optional
        The value of Cohen's w the reported probability is measured against.
        Defaults to Cohen's "small" bar, 0.1.
    weights : array_like or str, optional
        Survey weights, one per case, or the name of a column of them in
        ``data``; needs one label per case. Each category's weighted count is
        scaled so the counts sum to Kish's effective sample size. See
        :mod:`bayesplain.core.weights`.
    nan_policy : {'omit', 'raise'}, default 'omit'
        For one label per case, whether to drop missing ones, which the
        result reports, or to raise an error.
    n_draws : int, optional
        Number of draws. Defaults to the package setting.
    seed : int or None, optional
        Seed for the draws.
    data : data frame, optional
        Where to look ``x`` up when it is a column name.

    Returns
    -------
    Result
        The headline is Cohen's w, the overall size of the departure. Call
        ``.shares()`` for the table this analysis is really about: each
        category's share, with an interval, against what was expected.

    Examples
    --------
    Collisions by day of the week, against an even split:

    >>> import bayesplain as bp
    >>> days = {"Mon": 31, "Tue": 28, "Wed": 30, "Thu": 33,
    ...         "Fri": 45, "Sat": 38, "Sun": 25}
    >>> res = bp.categories(days)
    >>> res.frequentist.pvalue < 0.05
    False
    >>> fri = res.shares_table["Fri"]
    >>> fri["interval_low"] < fri["expected_share"]
    True

    Friday has the most collisions, but it is the largest of seven, and the
    largest of seven counts runs high by chance. Its interval still includes
    an even share.
    """
    check_nan_policy(nan_policy)
    x, _ = column(x, data, "x")
    raw = np.asarray(x.to_numpy() if hasattr(x, "to_numpy") else x).ravel()
    w = read_weights(weights, data, raw.size)
    cases = weighted = None
    if w is None:
        dropped = 0 if raw.dtype.kind in "biuf" else n_missing(raw)
        enforce_nan_policy(nan_policy, dropped)
        names, counts = _read_counts(x, labels)
    else:
        if raw.dtype.kind in "biuf":
            raise ValueError(
                "weights= needs one label per case, not a count per category."
            )
        cases_raw = np.asarray(raw, dtype=object)
        keep = _present(cases_raw) & np.isfinite(w)
        dropped = int((~keep).sum())
        enforce_nan_policy(nan_policy, dropped)
        tags, ws = cases_raw[keep].astype(str), w[keep]
        found = sorted(set(tags.tolist()))
        order = [str(v) for v in labels] if labels is not None else found
        extra = set(found) - set(order)
        if extra:
            raise ValueError(
                "the data contain categories not in labels: "
                f"{', '.join(sorted(extra))}."
            )
        scale = weights_core.effective_n(ws) / ws.sum()
        totals = {k: float(ws[tags == k].sum()) * scale for k in order}
        names, counts = _read_counts(totals, None, whole=False)
        cases = int(keep.sum())
        weighted = (cases_raw[keep], ws)
    shares0 = _read_expected(expected, names)
    resolved = priors.resolve_table(prior)
    n_draws = get_draws() if n_draws is None else int(n_draws)
    rng = make_rng(seed)

    # The Bayes factor's prior: centered on the expected shares, with the
    # same total weight as a symmetric Dirichlet(a), so for an even split the
    # two are identical.
    prior_alpha = resolved.a * len(names) * shares0
    draws_shares = dm.pooled_share_draws(counts, shares0, size=n_draws, rng=rng)
    w_draws = dm.cohens_w(draws_shares, shares0)

    log_bf10 = dm.log_bayes_factor_goodness_of_fit(counts, shares0, prior_alpha)
    twin = frequentist.goodness_of_fit(counts, shares0)
    if weighted is not None:
        twin = replace(twin, test=twin.test + " at Kish's effective sample size")
    total = float(counts.sum())
    if threshold is None:
        threshold = SMALL_EFFECT_W

    marginals = {name: draws_shares[:, i] for i, name in enumerate(names)}
    table = _shares_table(names, counts, shares0, marginals)

    notes = [
        f"Cohen's w cannot be negative, so P(above {threshold:.3g}) is "
        "measured against a bar rather than a null. Call .shares() to see "
        "which categories are off, and by how much.",
        "the shares are pulled toward the expected ones, by an amount learned "
        "from the data, because the most extreme of several categories runs "
        "high by chance",
    ]
    missing = _missing_note(dropped, cases or int(counts.sum()))
    if missing:
        notes.insert(0, missing)
    if weighted is not None:
        notes.append(_weighting_note(cases, float(counts.sum())))
    sparse = int((total * shares0 < 5).sum())
    if sparse:
        notes.append(
            f"{sparse} of {len(names)} categories have expected counts below 5, "
            "where the chi-square approximation is unreliable. The posterior is "
            "unaffected — it just gets wider."
        )

    def _refit(spec):
        if weighted is not None:
            return categories(
                weighted[0],
                weights=weighted[1],
                labels=names,
                expected=dict(zip(names, shares0)),
                prior=spec,
                threshold=threshold,
                n_draws=n_draws,
                seed=seed,
            )
        return categories(
            dict(zip(names, counts)),
            expected=dict(zip(names, shares0)),
            prior=spec,
            threshold=threshold,
            n_draws=n_draws,
            seed=seed,
        )

    even = np.allclose(shares0, shares0[0])
    result = Result(
        quantity=(
            f"departure from {'an even split' if even else 'the expected shares'} "
            f"across {len(names)} categories (Cohen's w)"
        ),
        draws=w_draws,
        posterior=None,  # no closed form for w
        prior=resolved,
        subject="departure from the expected shares",
        analysis="categories",
        frequentist=twin,
        log_bf10=log_bf10,
        bf_alternative="shares different from the expected ones",
        bf_caveat=(
            "Compares 'the shares are unknown' against 'they are exactly the "
            "expected ones'. Exact shares are rarely what anyone believes, and "
            "this number moves with the prior. Run .sensitivity()."
        ),
        unit="",
        display_scale=1.0,
        decimals=3,
        direction_reference=float(threshold),
        reference_is_null=False,
        components=marginals,
        component_axis="share of each category (%)",
        component_scale=100.0,
        custom_plots={"shares": _shares_plot(names, shares0, marginals)},
        refit=_refit,
        prior_ladder=priors.SENSITIVITY_LADDER,
        interval_prior_label="learned — centered on the expected shares",
        interval_prior_note=(
            "the intervals use a prior centered on the expected shares, whose "
            "strength is learned from the data."
        ),
        model=(
            "a multinomial likelihood and a Dirichlet prior centered on the "
            "expected shares, its concentration integrated over on a grid "
            "under a prior flat in 1/√(concentration + 1)"
        ),
        effects=lambda: [("Cohen's w", w_draws)],
        n_draws=n_draws,
        n=int(counts.sum()) if weighted is None else cases,
        n_dropped=dropped,
        n_effective=None if weighted is None else float(counts.sum()),
        notes=notes,
        next_steps=".shares()  .plot(kind='shares')  .sensitivity()",
        no_predict_reason=(
            "categories() does not forecast; use .shares() for each "
            "category's estimated share."
        ),
    )
    result.shares_table = table
    result.shares = _make_shares_report(table)
    return result


# ---------------------------------------------------------------------------
# Input handling
# ---------------------------------------------------------------------------


def _read_counts(data, labels, whole=True):
    """Return category names and counts from any accepted input shape."""
    if isinstance(data, Mapping):
        names = [str(k) for k in data]
        values = np.asarray(list(data.values()), dtype=float)
    else:
        # Only a pandas object carries category names in its index; a plain
        # list has an .index *method*, which must not be mistaken for one.
        is_pandas = hasattr(data, "to_numpy")
        index = data.index if is_pandas else None
        raw = np.asarray(data.to_numpy() if is_pandas else data).ravel()
        if raw.dtype.kind in "biuf":
            values = raw.astype(float)
            if labels is not None:
                names = [str(v) for v in labels]
            elif index is not None and not _is_default_index(index, raw.size):
                names = [str(v) for v in index]
            else:
                names = [f"category {i + 1}" for i in range(raw.size)]
        else:
            # Raw observations: one label per case, to be tallied.
            present = np.array([v for v in raw if v is not None and v == v])
            found, values = np.unique(present.astype(str), return_counts=True)
            values = values.astype(float)
            names = [str(v) for v in found]
            if labels is not None:
                order = [str(v) for v in labels]
                missing = set(order) - set(names)
                lookup = dict(zip(names, values))
                values = np.array([lookup.get(k, 0.0) for k in order])
                names = order
                if set(found) - set(order):
                    extra = ", ".join(sorted(set(found) - set(order)))
                    raise ValueError(
                        f"the data contain categories not in labels: {extra}."
                    )
                del missing

    if len(names) != values.size:
        raise ValueError(
            f"labels has {len(names)} names but there are {values.size} counts."
        )
    if values.size < 2:
        raise ValueError(
            f"need at least two categories to compare shares, got {values.size}."
        )
    if np.any(~np.isfinite(values)) or np.any(values < 0):
        raise ValueError("every count must be a non-negative number.")
    if whole and np.any(values != np.round(values)):
        raise ValueError(
            "counts must be whole numbers. If you have shares, multiply them by "
            "the number of observations first."
        )
    if values.sum() == 0:
        raise ValueError("every count is zero, so there is nothing to analyze.")
    return names, values


def _is_default_index(index, size: int) -> bool:
    """Whether a pandas index is just 0..n-1, carrying no category names."""
    try:
        return list(index) == list(range(size))
    except TypeError:  # pragma: no cover - exotic index types
        return False


def _read_expected(expected, names):
    """Return the expected shares in category order, normalized to sum to one."""
    if expected is None:
        return np.full(len(names), 1.0 / len(names))
    if isinstance(expected, Mapping):
        keys = {str(k): v for k, v in expected.items()}
        missing = [n for n in names if n not in keys]
        if missing:
            raise ValueError(
                f"expected has no share for: {', '.join(missing)}. Give one for "
                "every category."
            )
        shares = np.array([float(keys[n]) for n in names])
    else:
        shares = np.asarray(expected, dtype=float).ravel()
    if shares.size != len(names):
        raise ValueError(
            f"expected has {shares.size} shares but there are {len(names)} categories."
        )
    if np.any(~np.isfinite(shares)) or np.any(shares <= 0):
        raise ValueError(
            "every expected share must be positive: a category expected to be "
            "empty cannot be tested against, because a single case would rule "
            "the null out entirely."
        )
    return shares / shares.sum()


# ---------------------------------------------------------------------------
# The per-category view, which is the point of this analysis
# ---------------------------------------------------------------------------


def _shares_table(names, counts, shares0, marginals, level: float = 0.95):
    """Per-category numbers, as a nested dict for autograding and printing."""
    total = counts.sum()
    tail = (1.0 - level) / 2.0
    out = {}
    for i, name in enumerate(names):
        draws = marginals[name]
        low, middle, high = np.quantile(draws, [tail, 0.5, 1.0 - tail])
        out[name] = {
            "observed": int(counts[i]),
            "observed_share": float(counts[i] / total),
            "expected_share": float(shares0[i]),
            "share_median": float(middle),
            "interval_low": float(low),
            "interval_high": float(high),
            "probability_above_expected": float((draws > shares0[i]).mean()),
        }
    return out


def _make_shares_report(table):
    """Build the ``.shares()`` method bound to this result."""

    def shares() -> Table:
        """Each category's share, with its interval, against the expected share.

        Returns
        -------
        Table
            One row per category; ``.to_frame()`` for a data frame.
            Categories whose interval excludes the expected share are marked.
        """
        header = (
            f"{'category':<18}{'count':>7}{'expected':>10}{'estimate':>10}"
            f"{'95% interval':>18}{'P(above)':>10}"
        )
        lines = ["EACH CATEGORY AGAINST ITS EXPECTED SHARE", "", header, "-" * 74]
        for name, row in table.items():
            span = f"{row['interval_low']:.1%} to {row['interval_high']:.1%}"
            off = (
                not row["interval_low"] <= row["expected_share"] <= row["interval_high"]
            )
            lines.append(
                f"{name[:17]:<18}{row['observed']:>7,}{row['expected_share']:>10.1%}"
                f"{row['share_median']:>10.1%}{span:>18}"
                f"{row['probability_above_expected']:>10.3f}" + ("  *" if off else "")
            )
        lines += [""]
        lines += _wrap(
            "* the 95% interval excludes the expected share. P(above) is the "
            "probability the category's true share is higher than expected. "
            "The shares are pulled toward the expected ones by an amount "
            "learned from the data, which is what lets every row be read "
            "without a correction for looking at several categories.",
            prefix="Note: ",
        )
        rows = [{"category": name, **row} for name, row in table.items()]
        return Table("\n".join(lines), rows)

    return shares


def _shares_plot(names, shares0, marginals):
    """Each category's share interval, with its expected share marked."""

    def draw(ax):
        for row, name in enumerate(names):
            draws = marginals[name] * 100
            lo, hi = np.quantile(draws, [0.025, 0.975])
            inner = np.quantile(draws, [0.25, 0.75])
            ax.plot([lo, hi], [row, row], color="#4a4e69", lw=1.6, zorder=2)
            ax.plot(inner, [row, row], color="#22223b", lw=5, zorder=3)
            ax.plot(
                np.median(draws),
                row,
                "o",
                color="white",
                markeredgecolor="#22223b",
                markersize=7,
                zorder=4,
            )
            ax.plot(
                shares0[row] * 100,
                row,
                "|",
                color="#c9184a",
                markersize=16,
                mew=2,
                zorder=5,
            )
        ax.set_yticks(range(len(names)))
        ax.set_yticklabels(names)
        ax.invert_yaxis()
        ax.set_xlabel("share of observations (%)")
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.set_title(
            "each category's share, 50% and 95% intervals; red marks the "
            "expected share",
            fontsize=10,
        )
        return ax

    return draw
