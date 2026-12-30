"""A posterior for any one parameter, computed on a grid.

:func:`estimate_on_grid` multiplies a prior by a likelihood over a grid of
candidate values and divides by the total. Every posterior this package
produces is that operation, done in closed form or on a finer grid; given a
likelihood of its own, it reaches models no conjugate family covers. The
result is a :class:`~bayesplain.Result` like every other analysis's, with the
arithmetic in ``.table()`` and the prior, likelihood, and posterior drawn
together by ``.plot_grid()``.
"""

from __future__ import annotations

import numpy as np
from scipy import stats

from ._config import get_draws, make_rng, records_seed
from ._style import _color
from .core import beta_binomial
from .core import grid as grid_utils
from .result import Result, _new_axes, _Report, _wrap

__all__ = ["binomial_likelihood", "estimate_on_grid"]


def binomial_likelihood(successes: int, n: int, grid) -> np.ndarray:
    """Return the binomial likelihood of the data at each rate on a grid.

    Parameters
    ----------
    successes : int
        Number of successes observed.
    n : int
        Number of trials.
    grid : array_like
        Candidate rates, each in [0, 1].

    Returns
    -------
    numpy.ndarray
        ``P(successes | n, rate)`` at each rate.

    Examples
    --------
    >>> import bayesplain as bp
    >>> [round(float(v), 4) for v in bp.binomial_likelihood(7, 20, [0.2, 0.35])]
    [0.0545, 0.1844]
    """
    successes, n = beta_binomial.validate_counts(successes, n)
    grid = np.asarray(grid, dtype=float)
    if np.any(grid < 0) or np.any(grid > 1):
        raise ValueError("a grid of rates must lie in [0, 1].")
    return stats.binom.pmf(successes, n, grid)


class GridDistribution:
    """A posterior known on a grid, read the way a scipy distribution is.

    Discrete grids enumerate distinct hypotheses, whose posterior masses sum
    to 1; continuous grids approximate a density that integrates to 1. The
    mean and the quantiles are exact on the grid, so a result's estimate and
    equal-tailed interval carry no Monte Carlo error.

    Parameters
    ----------
    grid : numpy.ndarray
        Strictly increasing candidate values.
    posterior : numpy.ndarray
        Normalized masses (discrete) or density (continuous) at each value.
    discrete : bool
        Which of the two the posterior is.
    """

    def __init__(self, grid: np.ndarray, posterior: np.ndarray, discrete: bool):
        self.grid = grid
        self.posterior = posterior
        self.discrete = discrete
        self._cdf = (
            np.cumsum(posterior)
            if discrete
            else grid_utils._cumulative(posterior, grid)
        )

    def mean(self) -> float:
        """Return the posterior mean."""
        if self.discrete:
            return float((self.grid * self.posterior).sum())
        return grid_utils.grid_mean(self.posterior, self.grid)

    def std(self) -> float:
        """Return the posterior standard deviation."""
        if self.discrete:
            second = float((self.grid**2 * self.posterior).sum())
        else:
            second = float(np.trapezoid(self.grid**2 * self.posterior, self.grid))
        return float(np.sqrt(max(second - self.mean() ** 2, 0.0)))

    def ppf(self, q):
        """Return the value below which a share ``q`` of the posterior lies."""
        if self.discrete:
            index = np.minimum(
                np.searchsorted(self._cdf, np.asarray(q)), self.grid.size - 1
            )
            return self.grid[index]
        return grid_utils.grid_quantile(self.posterior, self.grid, q)

    def median(self) -> float:
        """Return the posterior median."""
        return float(self.ppf(0.5))

    def cdf(self, x):
        """Return the posterior probability at or below ``x``."""
        if self.discrete:
            index = np.searchsorted(self.grid, np.asarray(x, dtype=float), side="right")
            return np.where(index > 0, self._cdf[np.maximum(index - 1, 0)], 0.0)
        return np.interp(x, self.grid, self._cdf)

    def sf(self, x):
        """Return the posterior probability above ``x``."""
        return 1.0 - self.cdf(x)

    def pdf(self, x):
        """Return the density; a discrete grid spreads each mass over its cell."""
        height = self.posterior
        if self.discrete:
            height = self.posterior / np.gradient(self.grid)
        return np.interp(x, self.grid, height, left=0.0, right=0.0)

    def rvs(self, size: int = 1, random_state=None) -> np.ndarray:
        """Draw independent values from the posterior."""
        rng = np.random.default_rng(random_state)
        if self.discrete:
            return rng.choice(self.grid, size=size, p=self.posterior)
        return grid_utils.sample_from_grid(
            self.posterior, self.grid, size=size, rng=rng
        )


@records_seed
def estimate_on_grid(
    grid,
    likelihood,
    *,
    prior=None,
    discrete: bool = True,
    label: str = "value",
    unit: str = "",
    threshold: float | None = None,
    n_draws: int | None = None,
    seed="unset",
) -> Result:
    """Estimate one parameter by multiplying a prior by a likelihood on a grid.

    The posterior at each candidate value is the prior times the likelihood,
    divided by their total. Nothing else is involved, so the arithmetic can be
    read row by row in ``.table()``, and a likelihood of any shape gives a
    posterior that no conjugate family offers.

    Parameters
    ----------
    grid : array_like
        Candidate values, strictly increasing.
    likelihood : array_like
        The likelihood of the observed data at each candidate.
        :func:`binomial_likelihood` builds the usual one for a rate.
    prior : array_like, optional
        Relative prior weight at each candidate. It need not sum to 1, since
        it is normalized here. Defaults to flat.
    discrete : bool, default True
        Whether the grid enumerates distinct hypotheses, whose posterior sums
        to 1, or approximates a continuous parameter, whose posterior density
        integrates to 1.
    label : str, default 'value'
        What the grid is a grid of.
    unit : str, optional
        Display unit.
    threshold : float, optional
        The value the reported probability is measured against.
    n_draws : int, optional
        Number of draws. Defaults to the package setting.
    seed : int or None, optional
        Seed for the draws.

    Returns
    -------
    Result
        With ``.table()``, the prior, likelihood, their product, and the
        posterior at each candidate, and ``.plot_grid()``, the three curves on
        shared axes. There is no frequentist twin, since no test exists for an
        arbitrary likelihood, and no Bayes factor.

    Examples
    --------
    Four candidate violation rates, and 7 violations found in 20 inspections:

    >>> import bayesplain as bp
    >>> candidates = [0.1, 0.2, 0.3, 0.4]
    >>> res = bp.estimate_on_grid(
    ...     candidates, bp.binomial_likelihood(7, 20, candidates), label="rate"
    ... )
    >>> round(res.point("mean"), 4)
    0.3278

    A fine continuous grid reproduces the closed form:

    >>> import numpy as np
    >>> fine = np.linspace(0.001, 0.999, 999)
    >>> res = bp.estimate_on_grid(
    ...     fine, bp.binomial_likelihood(7, 20, fine), discrete=False
    ... )
    >>> exact = bp.estimate_proportion(7, 20).point("mean")
    >>> abs(res.point("mean") - exact) < 1e-4
    True
    """
    grid = np.asarray(grid, dtype=float).ravel()
    if grid.size < 2:
        raise ValueError(f"a grid needs at least 2 candidate values, got {grid.size}.")
    if np.any(np.diff(grid) <= 0):
        raise ValueError("grid values must be strictly increasing.")
    likelihood = np.asarray(likelihood, dtype=float).ravel()
    prior = (
        np.ones_like(grid) if prior is None else np.asarray(prior, dtype=float).ravel()
    )
    for name, arr in (("prior", prior), ("likelihood", likelihood)):
        if arr.shape != grid.shape:
            raise ValueError(
                f"{name} has {arr.size} values but the grid has {grid.size}; "
                "they must line up one to one."
            )
        if np.any(arr < 0):
            raise ValueError(f"{name} cannot be negative.")
    prior_total = prior.sum()
    if prior_total <= 0:
        raise ValueError("the prior must put positive weight somewhere.")
    prior = prior / prior_total
    unnormalized = prior * likelihood
    total = unnormalized.sum()
    if not np.isfinite(total) or total <= 0:
        raise ValueError(
            "prior times likelihood is zero everywhere on this grid, so the grid "
            "does not cover the values the data support."
        )
    if discrete:
        posterior = unnormalized / total
    else:
        posterior = grid_utils.normalize_log_density(
            np.log(np.where(unnormalized > 0, unnormalized, np.nan)), grid
        )
    dist = GridDistribution(grid, posterior, discrete)
    n_draws = get_draws() if n_draws is None else int(n_draws)
    draws = dist.rvs(size=n_draws, random_state=make_rng(seed))

    result = Result(
        quantity=label,
        draws=draws,
        posterior=dist,
        prior=_GridPrior(flat=bool(np.allclose(prior, prior[0]))),
        subject=label,
        analysis="estimate_on_grid",
        frequentist=None,
        log_bf10=None,
        unit=unit,
        display_scale=1.0,
        direction_reference=0.0 if threshold is None else float(threshold),
        threshold=threshold,
        model=(
            f"the likelihood given at {grid.size:,} "
            f"{'candidate values' if discrete else 'grid points'}, times "
            f"{'a flat' if np.allclose(prior, prior[0]) else 'the given'} prior"
        ),
        no_sensitivity_reason=(
            "estimate_on_grid takes its prior as weights on the grid, so there is "
            "no ladder of presets to vary."
        ),
        no_bayes_factor_reason="estimate_on_grid computes no Bayes factor.",
        no_effect_reason="estimate_on_grid has one parameter and no effect size.",
    )
    result.grid = grid
    result.grid_prior = prior
    result.likelihood = likelihood
    result.unnormalized = unnormalized
    result.table = _make_table(result, discrete, label)
    result.custom_plots = {"grid": _grid_plot(result)}
    return result


class _GridPrior:
    """Name the prior in a grid result's summary."""

    def __init__(self, flat: bool):
        self.name = "flat" if flat else "given"
        self.label = "flat over the grid" if flat else "weights on the grid"

    def dist(self):
        """Return no density; a grid prior is plotted by ``plot_grid()``."""
        return None


def _make_table(result, discrete: bool, label: str):
    """Build the ``.table()`` method of a grid result."""

    def table(max_rows: int = 12) -> _Report:
        """Show the four columns whose arithmetic produces the posterior.

        Parameters
        ----------
        max_rows : int, default 12
            Grid rows to print. A fine grid is summarized rather than listed.

        Returns
        -------
        _Report
            The grid, prior, likelihood, their product, and the product
            divided by its total.
        """
        grid, prior = result.grid, result.grid_prior
        likelihood, unnormalized = result.likelihood, result.unnormalized
        posterior = result.posterior.posterior
        total = float(unnormalized.sum())
        step = max(1, grid.size // max_rows)
        lines = [
            "PRIOR x LIKELIHOOD, THEN DIVIDE BY THE TOTAL",
            "",
            f"{label:>12}{'prior':>12}{'likelihood':>14}"
            f"{'prior x lik':>14}{'posterior':>12}",
            "-" * 64,
        ]
        for i in range(0, grid.size, step):
            lines.append(
                f"{grid[i]:>12.4g}{prior[i]:>12.4g}"
                f"{likelihood[i]:>14.4g}{unnormalized[i]:>14.4g}"
                f"{posterior[i]:>12.4g}"
            )
        if step > 1:
            lines.append(
                f"  ... {grid.size:,} grid points in all, every {step}th shown"
            )
        check = posterior.sum() if discrete else float(np.trapezoid(posterior, grid))
        verb = "sum" if discrete else "integral"
        lines += [
            "-" * 64,
            f"{'total':>12}{'':>12}{'':>14}{total:>14.4g}{check:>12.4g}",
            "",
        ]
        lines += _wrap(
            f"The fourth column is the second times the third. The fifth is the "
            f"fourth divided by its own total ({total:.4g}), which is what makes "
            f"the posterior {verb} to 1.",
            prefix="  ",
        )
        return _Report("\n".join(lines))

    return table


def _grid_plot(result):
    """Build the callable that draws prior, likelihood, and posterior together."""

    def draw(ax=None):
        ax = _new_axes(ax)
        grid = result.grid
        style = dict(marker="o", ms=4) if grid.size <= 30 else {}
        # Prior and likelihood are put on a common scale so the shapes can be
        # compared; only the posterior's height is meaningful.
        prior, likelihood = result.grid_prior, result.likelihood
        posterior = result.posterior.posterior
        ax.plot(
            grid,
            prior / prior.max(),
            color=_color("muted"),
            ls="--",
            lw=1.6,
            label="prior",
            **style,
        )
        ax.plot(
            grid,
            likelihood / likelihood.max(),
            color=_color("accent"),
            ls=":",
            lw=1.6,
            label="likelihood",
            **style,
        )
        ax.plot(
            grid,
            posterior / posterior.max(),
            color=_color("main"),
            lw=2.2,
            label="posterior",
            **style,
        )
        ax.fill_between(
            grid, posterior / posterior.max(), color=_color("fill"), alpha=0.15
        )
        ax.set_xlabel(result.quantity + (f" [{result.unit}]" if result.unit else ""))
        ax.set_ylabel("relative height")
        ax.set_yticks([])
        ax.legend(frameon=False)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.set_ylim(bottom=0)
        return ax

    return draw
