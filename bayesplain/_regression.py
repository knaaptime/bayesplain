"""How much one thing changes with another: a line with one predictor.

The frequentist counterpart is the t-test on a least-squares slope, usually met
right after correlation. The two analyses answer different questions about the
same scatter plot: a correlation says how tightly the points cluster around a
line, in unitless terms; a slope says how much the outcome changes per unit of
the predictor, in the units a decision is made in -- dollars per square foot,
minutes per mile.

Under the default reference prior the slope's posterior is an exact Student-t,
and its interval coincides with the confidence interval. So does the forecast
for a new observation, which coincides with the textbook prediction interval.
A normal prior on the slope, ``prior=(mean, sd)``, is combined with the data on
a fine grid.

This stops at one predictor on purpose. See :doc:`/scope`.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from scipy import stats

from . import frequentist, priors
from ._config import get_draws, make_rng, records_seed
from ._frame import check_nan_policy, column, enforce_nan_policy
from ._style import _color
from .core import normal_t
from .core import regression as core_reg
from .result import OWN_PRIOR, Prediction, Result, _missing_note, _prior_phrase

__all__ = ["estimate_regression"]


@records_seed
def estimate_regression(
    y,
    x,
    *,
    prior="reference",
    labels=None,
    unit: str = "",
    threshold: float = 0.0,
    bf_prior="conventional",
    nan_policy: str = "omit",
    n_draws: int | None = None,
    seed="unset",
    data=None,
) -> Result:
    """Estimate how much ``y`` changes per unit of ``x``, with one predictor.

    Parameters
    ----------
    y, x : array_like or str
        Outcome and predictor, or the names of two columns in ``data``. Rows
        where either is missing are dropped, and the summary says how many.
    prior : 'reference', tuple, or NormalPrior, default 'reference'
        Prior on the slope, in the units of ``y`` per unit of ``x``.
        ``'reference'`` is flat. A ``(mean, sd)`` pair is a normal prior:
        ``(150, 25)`` says an earlier study put the slope near 150, give or
        take 50.
    labels : sequence of str, optional
        Names of the outcome and the predictor, used in output.
    unit : str, optional
        Unit of the slope, e.g. ``"dollars per square foot"``.
    threshold : float, default 0.0
        The slope to compare against. Zero means "no relationship"; set a
        policy-relevant value when one exists.
    bf_prior : str, float, or EffectSizePrior, default 'conventional'
        Cauchy prior on the standardized slope, used by the Bayes factor only.
        R's ``regressionBF`` uses 0.354.
    nan_policy : {'omit', 'raise'}, default 'omit'
        Whether to drop rows with a missing value, which the result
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
        Call ``.summary()``, ``.predict(x=...)`` for a forecast at a new value
        of the predictor, and ``.plot_line()`` for the fitted line with
        its credible band.

    Examples
    --------
    >>> import numpy as np, bayesplain as bp
    >>> rng = np.random.default_rng(0)
    >>> sqft = rng.uniform(800, 3000, 60)
    >>> value = 150 * sqft + rng.normal(0, 60_000, 60)
    >>> res = bp.estimate_regression(
    ...     value,
    ...     sqft,
    ...     labels=["assessed value", "floor area"],
    ...     unit="dollars per sq ft",
    ... )
    >>> res.exact
    True
    >>> lo, hi = res.interval(method="eti")
    >>> bool(np.allclose((lo, hi), res.frequentist.interval))
    True
    """
    x, x_name = column(x, data, "x")
    y, y_name = column(y, data, "y")
    if labels is None and x_name and y_name:
        labels = (y_name, x_name)
    check_nan_policy(nan_policy)
    complete = np.isfinite(np.asarray(x, dtype=float).ravel()) & np.isfinite(
        np.asarray(y, dtype=float).ravel()
    )
    dropped = int((~complete).sum())
    enforce_nan_policy(nan_policy, dropped, "incomplete rows")
    fit = core_reg.fit_line(x, y)
    resolved = priors.resolve_location(prior)
    bf_resolved = priors.resolve_effect_size(bf_prior)
    n_draws = get_draws() if n_draws is None else int(n_draws)
    rng = make_rng(seed)

    if labels is None:
        labels = ("y", "x")
    labels = tuple(str(item) for item in labels)
    if len(labels) != 2:
        raise ValueError(f"labels needs exactly two names, got {len(labels)}.")
    # Inside, the predictor comes first, as in the fit.
    labels = (labels[1], labels[0])

    post = core_reg.slope_posterior(fit)
    if resolved.flat:
        draws = post.rvs(size=n_draws, random_state=rng)
    else:
        draws = normal_t.informed_draws(
            post.logpdf,
            fit.slope,
            fit.slope_se,
            resolved.mean,
            resolved.sd,
            size=n_draws,
            rng=rng,
        )
        post = None
    twin = frequentist.simple_regression(x, y)
    if threshold != 0.0:
        # The twin's p-value is for a zero slope; rebuild it for the threshold.
        t_ref = (fit.slope - threshold) / fit.slope_se
        twin = _retarget(twin, t_ref, fit.n - 2, threshold)
    log_bf10 = _log_bf(fit, threshold, bf_resolved.scale)

    a = np.asarray(x, dtype=float).ravel()
    b = np.asarray(y, dtype=float).ravel()
    keep = np.isfinite(a) & np.isfinite(b)
    a, b = a[keep], b[keep]
    missing = _missing_note(int((~keep).sum()), fit.n, "incomplete rows")

    notes = []
    if missing:
        notes.append(missing)
    if fit.n < 15:
        notes.append(
            f"Only {fit.n} points; the interval assumes roughly normal residuals."
        )

    def _predictor(x: float) -> Prediction:
        x0 = float(x)
        forecast = core_reg.predictive(fit, x0)
        # The textbook prediction interval, built the textbook way.
        crit = stats.t.ppf(0.975, fit.n - 2)
        half = (
            crit
            * fit.residual_sd
            * np.sqrt(1.0 + 1.0 / fit.n + (x0 - fit.x_mean) ** 2 / fit.sxx)
        )
        centre = float(fit.at(x0))
        textbook = (centre - half, centre + half)
        outside = x0 < a.min() or x0 > a.max()
        what = f"{labels[1]} at {labels[0]} = {x0:g}"
        if outside:
            what += " (outside the observed range — an extrapolation)"
        return Prediction(
            what=what,
            dist=forecast,
            plug_in=stats.norm(loc=float(fit.at(x0)), scale=fit.residual_sd),
            frequentist_interval=textbook,
            frequentist_method="t prediction interval, 95%",
            decimals=2,
        )

    def _refit(spec, bf_spec=None):
        return estimate_regression(
            b,
            a,
            prior=prior if spec is OWN_PRIOR else spec,
            labels=(labels[1], labels[0]),
            unit=unit,
            threshold=threshold,
            bf_prior=bf_resolved if bf_spec is None else bf_spec,
            n_draws=n_draws,
            seed=seed,
        )

    # One standardized unit of slope: a change of one sd in x moving y by one
    # sd of y.
    ladder = priors.location_ladder(
        threshold, float(b.std(ddof=1) / a.std(ddof=1)), unit
    )

    return Result(
        quantity=f"change in {labels[1]} per unit of {labels[0]} (slope)",
        draws=draws,
        posterior=post,
        prior=resolved,
        subject="slope",
        analysis="estimate_regression",
        frequentist=twin,
        log_bf10=log_bf10,
        bf_alternative=f"a slope different from {threshold:g}",
        bf_caveat=(
            f"H0: slope = {threshold:g}; H1: slope \u2260 {threshold:g}, with "
            f"a Cauchy({bf_resolved.scale:g}) prior on the standardized slope "
            f"(bf_prior={bf_resolved.name!r}; Zellner-Siow); R's regressionBF "
            "defaults to 0.354."
        ),
        unit=unit,
        display_scale=1.0,
        decimals=_decimals_for(fit.slope_se),
        direction_reference=float(threshold),
        threshold=float(threshold),
        components=None,
        # The band and the forecast are those of the flat prior.
        custom_plots={"line": _line_plot(a, b, fit, labels)} if post else None,
        predictor=_predictor if post else None,
        no_predict_reason=(
            "forecasts require the flat reference prior, prior='reference'."
        ),
        refit=_refit,
        prior_ladder=ladder,
        bf_prior=bf_resolved,
        bf_prior_ladder=priors.EFFECT_SENSITIVITY_LADDER,
        model=(
            "a normal linear model with one predictor, the reference prior on "
            "the intercept and the residual standard deviation, and "
            f"{_prior_phrase(resolved)} on the slope"
        ),
        predictive=_line_check(a, b, resolved, labels[1]),
        effects=lambda: [
            (
                "standardized slope (sd of y per sd of x)",
                draws * a.std(ddof=1) / b.std(ddof=1),
            )
        ],
        n_draws=n_draws,
        n=fit.n,
        n_dropped=dropped,
        notes=notes,
        next_steps=(
            ".predict(x=...)  .plot_line()  .sensitivity()"
            if post
            else ".probability('>', x)  .sensitivity()"
        ),
    )


def _line_check(x, y, prior, label):
    """Build a posterior predictive model for a line with normal residuals.

    The intercept, slope, and residual spread are drawn jointly under the
    reference prior, then resampled by the slope's prior, the importance
    step the means use.
    """
    from ._checks import PredictiveModel, regression_statistics
    from ._means import _effect_draws, _under_prior

    n = x.size
    design = np.column_stack([np.ones(n), x])
    xtx_inv = np.linalg.inv(design.T @ design)
    coef = xtx_inv @ design.T @ y
    sse = float(((y - design @ coef) ** 2).sum())
    chol = np.linalg.cholesky(xtx_inv)

    def replicate(size, rng):
        k = _effect_draws(prior, size)
        sigma = np.sqrt(sse / rng.chisquare(n - 2, size=k))
        betas = coef + sigma[:, None] * (rng.standard_normal((k, 2)) @ chol.T)
        keep = _under_prior(betas[:, 1], prior, rng, size)
        mean = betas[keep] @ design.T
        return {label: mean + sigma[keep, None] * rng.standard_normal((size, n))}

    return PredictiveModel(
        observed={label: y},
        replicate=replicate,
        statistics=regression_statistics(x),
        axis=label,
    )


def _log_bf(fit, reference: float, scale: float) -> float:
    """Zellner-Siow Bayes factor against a slope of ``reference``.

    Subtracting ``reference * x`` from ``y`` turns "the slope is reference"
    into "the slope is zero" without changing the scatter around the line, so
    the zero-slope integral applies to the shifted t statistic.
    """
    if reference == 0.0:
        return core_reg.log_bayes_factor_slope(fit, scale=scale)
    t_ref = (fit.slope - reference) / fit.slope_se
    return normal_t.log_bayes_factor_ttest(
        t_ref, n_effective=fit.n, df=fit.n - 2, scale=scale
    )


def _retarget(twin, t_ref: float, df: int, reference: float):
    """Re-aim the slope t-test at a nonzero reference slope."""
    return replace(
        twin,
        statistic=float(t_ref),
        pvalue=float(2.0 * stats.t.sf(abs(t_ref), df)),
        null_statement=f"the true slope were exactly {reference:g}",
    )


def _decimals_for(se: float) -> int:
    """Show the slope to roughly the precision its standard error supports."""
    if not np.isfinite(se) or se <= 0:
        return 3
    return int(min(6, max(0, 2 - np.floor(np.log10(se)))))


def _line_plot(a, b, fit, labels):
    """Scatter, fitted line, and a 95% credible band for the average outcome."""

    def draw(ax):
        ax.scatter(a, b, s=22, alpha=0.55, color=_color("fill"), edgecolor="none")
        grid = np.linspace(a.min(), a.max(), 200)
        crit = stats.t.ppf(0.975, fit.n - 2)
        leverage = 1.0 / fit.n + (grid - fit.x_mean) ** 2 / fit.sxx
        band = fit.residual_sd * np.sqrt(leverage)
        line = fit.at(grid)
        ax.fill_between(
            grid,
            line - crit * band,
            line + crit * band,
            color=_color("accent"),
            alpha=0.18,
        )
        ax.plot(grid, line, color=_color("accent"), lw=1.8)
        ax.set_xlabel(labels[0])
        ax.set_ylabel(labels[1])
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_title(
            "fitted line with a 95% credible band for the average outcome",
            fontsize=10,
        )
        return ax

    return draw
