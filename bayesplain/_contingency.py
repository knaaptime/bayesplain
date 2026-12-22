"""Categorical breakdowns, and whether a table's rows and columns are related.

The frequentist counterpart is the chi-square test of independence (week 7),
and this is the analysis where the Bayesian version has the clearest advantage.
A chi-square test returns a statistic and a p-value; ask it *how strong* the
association is and it has nothing to say beyond a point estimate with no
uncertainty attached. Drawing whole tables of cell probabilities from a
posterior and computing an effect size once per draw gives that quantity a
full posterior, with no sampler.

For Cramér's V the posterior over the cells is centered on independence, with
the strength of that pull learned from the table. A flat prior over the cells
would be simpler and is badly wrong: V adds up the noise in every cell without
letting any of it cancel, so a modest table of unrelated variables would come
back confidently associated.

The second advantage shows up in sparse tables. The chi-square approximation
needs roughly five expected cases per cell and warns below it; the posterior
does not degrade there at all, it simply gets wider, which is the honest
response to thin data.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from . import frequentist, priors
from ._config import get_draws, make_rng
from ._frame import (
    _present,
    check_nan_policy,
    column,
    crosstab,
    enforce_nan_policy,
    n_missing,
    read_weights,
)
from .core import dirichlet_multinomial as dm
from .core import weights as weights_core
from .result import Result, _missing_note, _prior_phrase, _weighting_note

__all__ = ["contingency"]

#: Conventional bar for "at least a small association", used as the default
#: threshold for Cramer's V. Unlike a difference or a log odds ratio, V cannot
#: be negative and a posterior never puts mass at exactly zero, so P(V > 0) is
#: always 1 and tells you nothing. A conventional floor is the honest
#: replacement, and naming it out loud is better than implying a null exists.
SMALL_EFFECT_V = 0.1


def contingency(
    table,
    *,
    prior=None,
    scheme: str = "independent_multinomial",
    fixed: str = "rows",
    effect: str = "auto",
    threshold: float | None = None,
    row_labels=None,
    col_labels=None,
    bf_prior="uninformed",
    weights=None,
    nan_policy: str = "omit",
    n_draws: int | None = None,
    seed="unset",
    by=None,
    data=None,
) -> Result:
    """Test whether the rows and columns of a table are related.

    Parameters
    ----------
    table : array_like or str
        Counts, shape ``(R, C)``. Rows are the groups you sampled; columns are
        the categories you counted within each group. A pandas crosstab works
        directly, and its labels are picked up automatically. Or, with
        ``by=``, the category of each case, or the name of a column of them
        in ``data``, which is tallied for you.
    prior : str, float, or ConcentrationPrior, optional
        Dirichlet concentration over the cells, for the log odds ratio of a
        2x2 table; ``'uninformed'``, Dirichlet(1), when left out. Cramér's V
        takes none: its prior is centered on independence, with a strength
        learned from the table, and passing one raises an error. See
        :func:`bayesplain.priors.describe`.
    scheme : str, default 'independent_multinomial'
        Which Gunel-Dickey sampling scheme the study design justifies; one of
        :data:`bayesplain.core.dirichlet_multinomial.SCHEMES`. The default
        matches "we sampled a fixed number of cases in each group", which is
        how planning data is usually gathered. The choice only affects the
        Bayes factor, never the posterior over the effect size.
    fixed : {'rows', 'columns'}, default 'rows'
        Which margin the design fixed, for the independent-multinomial scheme.
    effect : {'auto', 'cramers_v', 'log_odds_ratio'}, default 'auto'
        The effect size to put a posterior on. ``'auto'`` uses the log odds
        ratio for a 2x2 table, where zero means exactly no association, and
        Cramer's V otherwise.
    threshold : float, optional
        The value the reported probability is measured against. Defaults to 0
        for the log odds ratio and to :data:`SMALL_EFFECT_V` for Cramer's V.
    row_labels, col_labels : sequence of str, optional
        Names for the rows and columns. Read from a pandas object when not
        supplied.
    bf_prior : str, float, or ConcentrationPrior, default 'uninformed'
        Dirichlet concentration of the Gunel-Dickey Bayes factor, used by the
        Bayes factor and nothing else, so varying it leaves the interval where
        it is.
    weights : array_like or str, optional
        Survey weights, one per case, or the name of a column of them in
        ``data``; needs ``by=``, with one label per case. Each cell holds its
        weighted count, scaled so the table sums to Kish's effective sample
        size. See :mod:`bayesplain.core.weights`.
    nan_policy : {'omit', 'raise'}, default 'omit'
        For one label per case, whether to drop missing ones, which the
        result reports, or to raise an error.
    n_draws : int, optional
        Number of draws. Defaults to the package setting.
    seed : int or None, optional
        Seed for the draws.
    by : array_like or str, optional
        The group of each case, which become the rows:
        ``contingency("severity", by="road_surface", data=df)``. Cases missing
        either label are dropped, and both are taken in sorted order.
    data : data frame, optional
        Where to look up ``table`` and ``by`` when they are column names.

    Returns
    -------
    Result
        Call ``.summary()`` for the full report.

    Examples
    --------
    The doll-preference study of Hraba and Grant (1970), as analyzed by Jamil
    et al. (2017): 62 of 89 African American children preferred a black doll,
    while 60 of 71 white children preferred a white doll.

    >>> import bayesplain as bp
    >>> res = bp.contingency(
    ...     [[62, 27], [11, 60]],
    ...     row_labels=["Black children", "white children"],
    ...     col_labels=["black doll", "white doll"],
    ... )
    >>> round(float(res.bayes_factor().log_bf10), 2)
    23.03
    >>> res.frequentist.pvalue < 0.001
    True

    Notes
    -----
    The Bayes factor is validated against the published values in Jamil et al.
    (2017) for all four sampling schemes.
    """
    check_nan_policy(nan_policy)
    dropped = 0
    whole, cases, weighted = weights is None, None, None
    row_name, col_name = _axis_names(table)
    if weights is not None and by is None:
        raise ValueError(
            "weights= needs one label per case: contingency('outcome', "
            "by='group', weights='weight', data=df)."
        )
    if by is not None:
        outcome, outcome_name = column(table, data, "table")
        keys, by_name = column(by, data, "by")
        dropped = n_missing(keys, outcome)
        w = None
        if weights is not None:
            w = read_weights(weights, data, int(np.size(outcome)))
            missing_weight = ~np.isfinite(w)
            dropped = n_missing(keys, outcome, np.where(missing_weight, np.nan, 0.0))
        enforce_nan_policy(nan_policy, dropped)
        rows, cols, table = crosstab(keys, outcome, by_name, outcome_name, weights=w)
        if w is not None:
            used = (
                _present(np.asarray(keys, dtype=object).ravel())
                & _present(np.asarray(outcome, dtype=object).ravel())
                & np.isfinite(w)
            )
            table = table * (weights_core.effective_n(w[used]) / w[used].sum())
            cases = int(used.sum())
            weighted = (outcome, keys, w)
        row_labels = rows if row_labels is None else row_labels
        col_labels = cols if col_labels is None else col_labels
        row_name, col_name = by_name, outcome_name
    elif isinstance(table, str):
        raise ValueError(
            f"table={table!r} looks like a column name. Pass by= naming the "
            "column that holds each case's group, and data= the frame."
        )
    row_labels, col_labels, counts = _read_table(
        table, row_labels, col_labels, whole=whole
    )
    n_draws = get_draws() if n_draws is None else int(n_draws)
    rng = make_rng(seed)

    n_rows, n_cols = counts.shape
    if effect == "auto":
        effect = "log_odds_ratio" if counts.shape == (2, 2) else "cramers_v"
    if effect == "cramers_v" and prior is not None:
        raise ValueError(
            "prior= does not reach Cramér's V, whose prior is centered on "
            "independence with a strength learned from the table. For the "
            "Bayes factor's prior, pass bf_prior=."
        )
    resolved = priors.resolve_table("uninformed" if prior is None else prior)
    bf_resolved = priors.resolve_table(bf_prior)
    if effect not in {"cramers_v", "log_odds_ratio"}:
        raise ValueError(
            f"effect must be 'auto', 'cramers_v', or 'log_odds_ratio', got {effect!r}."
        )
    if effect == "log_odds_ratio" and counts.shape != (2, 2):
        raise ValueError(
            f"the log odds ratio is only defined for a 2x2 table, but this one "
            f"is {n_rows}x{n_cols}. Use effect='cramers_v'."
        )

    if effect == "log_odds_ratio":
        cells = dm.posterior_cell_draws(
            counts, concentration=resolved.a, size=n_draws, rng=rng, whole=whole
        )
    else:
        # A flat prior over the cells inflates V, which adds up the noise in
        # every cell; this one is centered on independence instead.
        cells = dm.pooled_cell_draws(counts, size=n_draws, rng=rng, whole=whole)
    if effect == "log_odds_ratio":
        draws = dm.log_odds_ratio(cells)
        reference = 0.0 if threshold is None else float(threshold)
        quantity = (
            f"log odds ratio — {col_labels[0]} vs {col_labels[1]}, "
            f"across {row_labels[0]} and {row_labels[1]}"
        )
        subject = "log odds ratio"
        unit, scale, decimals = "", 1.0, 2
    else:
        draws = dm.cramers_v(cells)
        reference = SMALL_EFFECT_V if threshold is None else float(threshold)
        quantity = (
            f"strength of association (Cramér's V) between "
            f"{_axis_phrase(row_name, 'rows')} and {_axis_phrase(col_name, 'columns')}"
        )
        subject = "association strength"
        unit, scale, decimals = "", 1.0, 3

    log_bf10 = dm.log_bayes_factor_independence(
        counts, concentration=bf_resolved.a, scheme=scheme, fixed=fixed, whole=whole
    )
    if scheme == "hypergeometric" and whole:
        # Both margins fixed is Fisher's design, and his test is the twin.
        twin = frequentist.fisher_exact(counts)
    else:
        twin = frequentist.chi_square_independence(counts)
    if not whole:
        twin = replace(twin, test=twin.test + " at Kish's effective sample size")

    notes = _build_notes(counts, twin, effect, reference)
    missing = _missing_note(dropped, cases or int(counts.sum()))
    if missing:
        notes.insert(0, missing)
    if not whole:
        notes.append(_weighting_note(cases, float(counts.sum())))

    odds = effect == "log_odds_ratio"

    def _refit(spec):
        varied = (
            {"prior": spec, "bf_prior": bf_resolved} if odds else {"bf_prior": spec}
        )
        if weighted is not None:
            outcome, keys, w = weighted
            return contingency(
                outcome,
                by=keys,
                weights=w,
                **varied,
                scheme=scheme,
                fixed=fixed,
                effect=effect,
                threshold=reference,
                row_labels=row_labels,
                col_labels=col_labels,
                n_draws=n_draws,
                seed=seed,
            )
        return contingency(
            counts,
            **varied,
            scheme=scheme,
            fixed=fixed,
            effect=effect,
            threshold=reference,
            row_labels=row_labels,
            col_labels=col_labels,
            n_draws=n_draws,
            seed=seed,
        )

    return Result(
        quantity=quantity,
        draws=draws,
        posterior=None,  # no closed form for an effect size built from a table
        prior=resolved if odds else bf_resolved,
        bf_prior=bf_resolved if odds else None,
        subject=subject,
        analysis="contingency",
        frequentist=twin,
        log_bf10=log_bf10,
        bf_alternative="an association",
        bf_caveat=(
            f"Compares 'rows and columns are related' against 'they are "
            f"independent', under the {scheme.replace('_', ' ')} sampling "
            f"scheme. Which scheme is right depends on what your design fixed "
            f"in advance, and the four differ by roughly a full evidence "
            f"category. Prior-sensitive; run .sensitivity()."
        ),
        unit=unit,
        display_scale=scale,
        decimals=decimals,
        direction_reference=reference,
        # Cramér's V is compared against a "small association" bar; the
        # chi-square null is exact independence. Those are different
        # hypotheses, so the summary must not reconcile them by sign.
        reference_is_null=(effect == "log_odds_ratio" and reference == 0.0),
        components=_row_profiles(cells, row_labels),
        component_axis="share of each row falling in the first column (%)",
        component_scale=100.0,
        refit=_refit,
        prior_ladder=priors.SENSITIVITY_LADDER,
        interval_prior_label=(
            "" if effect == "log_odds_ratio" else "learned — centered on independence"
        ),
        interval_prior_note=(
            ""
            if effect == "log_odds_ratio"
            else "the interval for Cramér's V uses a prior centered on "
            "independence, whose strength is learned from the table."
        ),
        model=(
            "a multinomial likelihood over the cells of the table and "
            f"{_prior_phrase(resolved)} on the cell probabilities"
            if effect == "log_odds_ratio"
            else "a multinomial likelihood over the cells of the table and a "
            "Dirichlet prior centered on independence, its concentration "
            "integrated over on a grid under a prior flat in "
            "1/√(concentration + 1)"
        ),
        effects=(
            (lambda: [("odds ratio", np.exp(draws)), ("log odds ratio", draws)])
            if effect == "log_odds_ratio"
            else (lambda: [("Cramér's V", draws)])
        ),
        n_draws=n_draws,
        n=int(counts.sum()) if whole else cases,
        n_dropped=dropped,
        n_effective=None if whole else float(counts.sum()),
        notes=notes,
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _read_table(table, row_labels, col_labels, whole=True):
    """Pull counts and labels out of an array or a pandas crosstab."""
    if hasattr(table, "columns") and hasattr(table, "index"):
        row_name, col_name = _axis_names(table)
        if row_labels is None:
            row_labels = [_level_name(v, row_name) for v in table.index]
        if col_labels is None:
            col_labels = [_level_name(v, col_name) for v in table.columns]
        values = table.to_numpy()
    else:
        values = table

    counts = dm.validate_table(values, whole=whole)
    n_rows, n_cols = counts.shape

    row_labels = (
        [f"row {i + 1}" for i in range(n_rows)]
        if row_labels is None
        else [str(v) for v in row_labels]
    )
    col_labels = (
        [f"column {j + 1}" for j in range(n_cols)]
        if col_labels is None
        else [str(v) for v in col_labels]
    )
    if len(row_labels) != n_rows:
        raise ValueError(
            f"row_labels has {len(row_labels)} names but the table has {n_rows} rows."
        )
    if len(col_labels) != n_cols:
        raise ValueError(
            f"col_labels has {len(col_labels)} names but the table has "
            f"{n_cols} columns."
        )
    return row_labels, col_labels, counts


def _axis_names(table):
    """Return the names of a pandas table's row and column variables, if any."""
    if not (hasattr(table, "columns") and hasattr(table, "index")):
        return None, None
    names = []
    for axis in (table.index, table.columns):
        name = getattr(axis, "name", None)
        names.append(None if name is None or str(name) == "" else str(name))
    return tuple(names)


def _axis_phrase(name, word):
    """Name a table's variable, or say "the rows" or "the columns" for none."""
    return name if name else f"the {word}"


def _level_name(level, name):
    """Print a category, naming its variable when the category is a bare boolean."""
    if isinstance(level, (bool, np.bool_)) and name:
        return f"{name}={level}"
    return str(level)


def _row_profiles(cells, row_labels):
    """Posterior draws of each row's share in the first column.

    Gives the components plot something concrete to show: the rows are only
    "related" to the columns insofar as their category profiles differ, so
    seeing those profiles side by side is what makes an association legible.
    """
    row_totals = cells.sum(axis=2)
    with np.errstate(divide="ignore", invalid="ignore"):
        shares = np.where(row_totals > 0, cells[:, :, 0] / row_totals, np.nan)
    return {label: shares[:, i] for i, label in enumerate(row_labels)}


def _build_notes(counts, twin, effect, reference):
    """Warnings that matter for reading this particular table."""
    notes = []
    expected = _expected_counts(counts)
    sparse = int((expected < 5).sum())
    if sparse:
        exact = twin.test == "Fisher's exact test"
        notes.append(
            f"{sparse} of {counts.size} cells have expected counts below 5, "
            + (
                "the case Fisher's exact test is built for. "
                if exact
                else "where the chi-square approximation is unreliable. "
            )
            + "The posterior is unaffected — it just gets wider, which is the "
            "honest response to thin data."
        )
    if effect == "cramers_v":
        notes.append(
            f"Cramér's V cannot be negative, so P(above {reference:g}) is "
            "measured against a conventional 'small association' bar rather "
            "than a null. Set threshold= to a value that matters for your "
            "decision instead."
        )
    if counts.sum() < 40 and effect == "log_odds_ratio":
        notes.append(
            f"only {int(counts.sum())} observations in total, so the prior is "
            "doing visible work here — run .sensitivity()"
        )
    return notes


def _expected_counts(counts):
    """Compute the expected counts under independence."""
    total = counts.sum()
    return np.outer(counts.sum(axis=1), counts.sum(axis=0)) / total
