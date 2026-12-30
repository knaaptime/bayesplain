"""Two things moving together, and how much of that we actually know.

The frequentist counterpart is Pearson's r with its p-value (week 8). The
Bayesian version treats the correlation as a quantity to be estimated, which
turns "is there a relationship" into "how strong is it, and how sure are we" --
a question that has an answer a planner can use.

Two warnings belong with this analysis and nowhere else in the course, so they
are attached to every result as notes rather than left to the lecture.

**Ecological correlation.** A correlation computed on tracts, districts, or
counties is a statement about *those areas*, not about the people in them.
Robinson (1950) showed the two can differ in sign, not merely in size. Nothing
in a correlation coefficient warns you when you have crossed that line.

**The modifiable areal unit problem.** The same underlying data, aggregated to
different boundaries, produces different correlations. Redraw the districts and
the number changes. This is not measurement error to be averaged away; it means
the correlation is partly a property of the geography you chose.

And the ordinary caveat, which the package will not stop repeating: nothing
here makes a finding causal.
"""

from __future__ import annotations

import numpy as np

from . import frequentist, priors
from ._config import get_draws, make_rng, records_seed
from ._frame import check_nan_policy, column, enforce_nan_policy
from ._style import _color
from .core import correlation as core_corr
from .core import grid as grid_utils
from .result import Result, _missing_note, _prior_phrase

__all__ = ["estimate_correlation"]


@records_seed
def estimate_correlation(
    x,
    y,
    *,
    prior="uninformed",
    labels=None,
    threshold: float = 0.0,
    bf_prior=None,
    aggregated: bool = False,
    nan_policy: str = "omit",
    n_draws: int | None = None,
    seed="unset",
    data=None,
) -> Result:
    """Estimate the correlation between two variables.

    The posterior is computed from the exact sampling density of the
    correlation coefficient, evaluated on a grid and sampled by inverting its
    cumulative distribution. Not a conjugate update and not MCMC -- a
    one-dimensional integral, which is all this problem needs.

    Parameters
    ----------
    x, y : array_like or str
        Paired observations, or the names of two columns in ``data``. Rows
        where either value is missing are dropped, and the summary says how
        many.
    prior : str, float, or CorrelationPrior, default 'uninformed'
        Stretched-beta prior width on the correlation. The default is flat on
        (-1, 1). See :func:`bayesplain.priors.describe`.
    labels : sequence of str, optional
        Names of the two variables, used in output.
    threshold : float, default 0.0
        The correlation the reported probability is measured against. The
        Bayes factor and the frequentist test compare against a correlation
        of 0 whatever it is.
    bf_prior : str, float, or CorrelationPrior, optional
        Stretched-beta prior width under the alternative, used by the Bayes
        factor only, in the forms ``prior`` takes. Defaults to ``prior``.
    aggregated : bool, default False
        Set to ``True`` when the rows are geographic areas rather than
        individuals. This adds the ecological-correlation and modifiable-areal-
        unit warnings to the result, because a correlation between tract
        averages is not a correlation between people.
    nan_policy : {'omit', 'raise'}, default 'omit'
        Whether to drop pairs with a missing value, which the result
        reports, or to raise an error.
    n_draws : int, optional
        Number of draws. Defaults to the package setting.
    seed : int or None, optional
        Seed for the draws.
    data : data frame, optional
        Where to look ``x`` and ``y`` up when they are column names. The column
        names become the labels unless ``labels`` is given.

    Returns
    -------
    Result
        Call ``.summary()`` for the full report.

    Examples
    --------
    >>> import numpy as np, bayesplain as bp
    >>> rng = np.random.default_rng(0)
    >>> x = rng.normal(size=60)
    >>> y = 0.5 * x + rng.normal(size=60)
    >>> res = bp.estimate_correlation(x, y, labels=["density", "transit use"])
    >>> res.probability(">", 0) > 0.95
    True
    """
    x, x_name = column(x, data, "x")
    y, y_name = column(y, data, "y")
    if labels is None and x_name and y_name:
        labels = (x_name, y_name)
    check_nan_policy(nan_policy)
    a, b = core_corr.validate_pair(x, y)
    n = a.size
    dropped = int(np.asarray(x, dtype=float).size - n)
    enforce_nan_policy(nan_policy, dropped, "incomplete pairs")
    resolved = priors.resolve_correlation(prior)
    bf_resolved = resolved if bf_prior is None else priors.resolve_correlation(bf_prior)
    if not -1.0 < threshold < 1.0:
        raise ValueError(
            f"threshold must be strictly between -1 and 1, got {threshold}."
        )
    n_draws = get_draws() if n_draws is None else int(n_draws)
    rng = make_rng(seed)

    if labels is None:
        labels = ("x", "y")
    labels = tuple(str(item) for item in labels)
    if len(labels) != 2:
        raise ValueError(f"labels needs exactly two names, got {len(labels)}.")

    twin = frequentist.correlation(a, b)
    r = twin.statistic

    rho_grid, density = core_corr.posterior_on_grid(r, n, kappa=resolved.kappa)
    draws = grid_utils.sample_from_grid(density, rho_grid, size=n_draws, rng=rng)
    log_bf10 = core_corr.log_bayes_factor(r, n, kappa=bf_resolved.kappa)

    notes = _build_notes(n, aggregated)
    if threshold != 0.0:
        notes.append(
            "The Bayes factor and the frequentist test compare against a "
            "correlation of 0, not the threshold."
        )
    missing = _missing_note(dropped, n, "incomplete pairs")
    if missing:
        notes.append(missing)

    def _refit(spec):
        return estimate_correlation(
            a,
            b,
            prior=spec,
            labels=labels,
            threshold=threshold,
            bf_prior=bf_prior,
            aggregated=aggregated,
            n_draws=n_draws,
            seed=seed,
        )

    return Result(
        quantity=f"correlation between {labels[0]} and {labels[1]}",
        draws=draws,
        posterior=None,  # grid-based; no closed-form scipy distribution
        prior=resolved,
        subject="correlation",
        analysis="estimate_correlation",
        frequentist=twin,
        log_bf10=log_bf10,
        bf_alternative="a relationship",
        bf_caveat=(
            "H0: correlation = 0; H1: correlation \u2260 0, under "
            f"{_prior_phrase(bf_resolved)} "
            f"({'prior' if bf_prior is None else 'bf_prior'}={bf_resolved.name!r})."
        ),
        bf_prior=None if bf_prior is None else bf_resolved,
        unit="",
        display_scale=1.0,
        decimals=3,
        direction_reference=float(threshold),
        threshold=float(threshold),
        reference_is_null=threshold == 0.0,
        components=None,
        custom_plots={"scatter": _scatter_plot(a, b, labels)},
        refit=_refit,
        prior_ladder=priors.CORRELATION_SENSITIVITY_LADDER,
        model=(
            "the exact sampling distribution of Pearson's r under bivariate "
            f"normality and {_prior_phrase(resolved)} on the correlation, "
            "evaluated on a grid"
        ),
        effects=lambda: [
            ("correlation", draws),
            ("share of variance (r squared)", draws**2),
        ],
        n_draws=n_draws,
        n=n,
        n_dropped=dropped,
        notes=notes,
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _build_notes(n: int, aggregated: bool) -> list[str]:
    """Caveats that belong with every correlation, and some with only a few."""
    notes = []
    if aggregated:
        notes.append(
            "Rows are areas; an area-level correlation can differ from the "
            "individual-level one, even in sign (Robinson 1950), and depends "
            "on the boundaries."
        )
    if n < 25:
        notes.append(
            f"Only {n} pairs, so the interval is wide and the posterior asymmetric."
        )
    return notes


def _scatter_plot(a, b, labels):
    """Build the scatter-plot callable this result exposes as plot_scatter()."""

    def draw(ax):
        ax.scatter(a, b, s=22, alpha=0.55, color=_color("fill"), edgecolor="none")
        # A least-squares line, purely to guide the eye. The posterior above
        # is about the correlation, not about this line's slope.
        if np.ptp(a) > 0:
            slope, intercept = np.polyfit(a, b, 1)
            span = np.array([a.min(), a.max()])
            ax.plot(span, slope * span + intercept, color=_color("accent"), lw=1.5)
        ax.set_xlabel(labels[0])
        ax.set_ylabel(labels[1])
        ax.spines[["top", "right"]].set_visible(False)
        return ax

    return draw
