"""Posterior predictive checks of whether a model reproduces its data.

An analysis that sees individual observations hands its result a
:class:`PredictiveModel`: the observed values, a way to draw replicated data
sets from the posterior, and the test quantities to compare. The check draws
one replicated data set per posterior draw and asks, for each test quantity,
where the observed value falls among the replicated ones. An observed value
in a far tail marks a feature of the data the model does not produce
(Gelman, Meng, and Stern 1996).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass

import numpy as np

from ._style import _color

__all__ = [
    "PredictiveModel",
    "continuous_statistics",
    "count_statistics",
    "regression_statistics",
    "check_table",
    "plot_check",
]

#: Tail probability beyond which a test quantity is noted, on either side.
TAIL = 0.025


@dataclass(frozen=True)
class PredictiveModel:
    """What a posterior predictive check needs from an analysis.

    Parameters
    ----------
    observed : mapping of str to numpy.ndarray
        Each group's observed values, keyed by its label.
    replicate : callable
        ``replicate(size, rng)`` returns, for each group, an array of shape
        ``(size, n_group)``: one replicated data set per row, each drawn from
        its own posterior draw.
    statistics : mapping of str to callable
        Test quantities. Each maps an array of shape ``(k, n_group)`` and the
        group's label to ``k`` values, one per data set.
    axis : str, default 'observed value'
        What an observation is, for the plot's horizontal axis.
    """

    observed: Mapping[str, np.ndarray]
    replicate: Callable[[int, np.random.Generator], Mapping[str, np.ndarray]]
    statistics: Mapping[str, Callable[[np.ndarray, str], np.ndarray]]
    axis: str = "observed value"


def _skewness(values: np.ndarray) -> np.ndarray:
    """Sample skewness along the last axis."""
    centred = values - values.mean(axis=-1, keepdims=True)
    spread = np.sqrt((centred**2).mean(axis=-1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return (centred**3).mean(axis=-1) / spread**3


def continuous_statistics() -> dict[str, Callable]:
    """Minimum, maximum, and skewness: what a normal model most often misses."""
    return {
        "minimum": lambda v, _g: v.min(axis=-1),
        "maximum": lambda v, _g: v.max(axis=-1),
        "skewness": lambda v, _g: _skewness(v),
    }


def count_statistics(exposure: Mapping[str, np.ndarray]) -> dict[str, Callable]:
    """Dispersion and the largest period rate, for counts per period.

    Dispersion is Pearson's chi-square over its degrees of freedom, with each
    data set's own constant rate fitted: 1 for counts a constant rate
    produces, larger for counts that vary more between periods.
    """

    def dispersion(v, group):
        t = exposure[group]
        rate = v.sum(axis=-1, keepdims=True) / t.sum()
        fitted = rate * t
        with np.errstate(invalid="ignore", divide="ignore"):
            chi2 = np.where(fitted > 0, (v - fitted) ** 2 / fitted, 0.0).sum(axis=-1)
        return chi2 / (t.size - 1)

    def largest_rate(v, group):
        return (v / exposure[group]).max(axis=-1)

    return {"dispersion": dispersion, "largest period rate": largest_rate}


def regression_statistics(x: np.ndarray) -> dict[str, Callable]:
    """Residual skewness and curvature, for a straight line.

    Curvature is the correlation between the residuals from a straight-line
    fit and the squared, centred predictor: near 0 when a line fits, away
    from 0 when the relationship bends.
    """
    x = np.asarray(x, dtype=float)
    design = np.column_stack([np.ones_like(x), x])
    hat = design @ np.linalg.pinv(design)
    bend = (x - x.mean()) ** 2
    bend = (bend - bend.mean()) / bend.std()

    def residuals(v):
        return v - v @ hat.T

    def curvature(v, _g):
        r = residuals(v)
        r = (r - r.mean(axis=-1, keepdims=True)) / r.std(axis=-1, keepdims=True)
        return (r * bend).mean(axis=-1)

    return {
        "residual skewness": lambda v, _g: _skewness(residuals(v)),
        "residual curvature": curvature,
    }


def check_table(model: PredictiveModel, size: int, rng: np.random.Generator):
    """Compare each test quantity on the data with its replicated values.

    Returns
    -------
    pandas.DataFrame
        One row per test quantity and group: the observed value, the median
        and central 95% of the replicated values, and the posterior
        predictive p-value, P(replicated > observed) plus half of
        P(replicated = observed). ``attrs["notes"]`` names each quantity in
        a tail.
    """
    import pandas as pd

    replicated = model.replicate(size, rng)
    several = len(model.observed) > 1
    rows, notes = [], []
    for group, values in model.observed.items():
        values = np.asarray(values, dtype=float)
        for name, statistic in model.statistics.items():
            observed = float(statistic(values[None, :], group)[0])
            draws = np.asarray(statistic(replicated[group], group), dtype=float)
            draws = draws[np.isfinite(draws)]
            above = float((draws > observed).mean() + 0.5 * (draws == observed).mean())
            label = f"{name} ({group})" if several else name
            rows.append(
                {
                    "statistic": label,
                    "observed": observed,
                    "replicated_median": float(np.median(draws)),
                    "replicated_low": float(np.quantile(draws, TAIL)),
                    "replicated_high": float(np.quantile(draws, 1 - TAIL)),
                    "posterior_predictive_p": above,
                }
            )
            if above > 1 - TAIL:
                notes.append(
                    f"The observed {label}, {_value(observed)}, is below "
                    f"{_share(above)} of replicated values."
                )
            elif above < TAIL:
                notes.append(
                    f"The observed {label}, {_value(observed)}, is above "
                    f"{_share(1 - above)} of replicated values."
                )
    if not notes:
        notes.append(
            "Every observed statistic lies within the central 95% of its "
            "replicated values."
        )
    notes.append(
        f"Replicated values come from {size:,} data sets, each drawn from one "
        "posterior draw."
    )
    frame = pd.DataFrame(rows).set_index("statistic")
    frame.attrs["notes"] = notes
    return frame


def _value(value: float) -> str:
    """Format an observed statistic: whole thousands with commas, else 3 figures."""
    if abs(value) >= 1000:
        return f"{value:,.0f}"
    return f"{value:.3g}"


def _share(value: float) -> str:
    """Format a share as a percentage, never rounding up to 100%."""
    text = f"{value:.1%}"
    return "more than 99.9%" if text == "100.0%" else text


def plot_check(model: PredictiveModel, rng: np.random.Generator, ax, lines: int = 50):
    """Overlay the data's empirical CDF on those of replicated data sets."""
    replicated = model.replicate(lines, rng)
    colors = (_color("main"), _color("accent"), _color("third"), _color("fourth"))
    for i, (group, values) in enumerate(model.observed.items()):
        color = colors[i % len(colors)]
        for row in replicated[group]:
            ordered = np.sort(row)
            ax.step(
                ordered,
                np.arange(1, ordered.size + 1) / ordered.size,
                where="post",
                color=color,
                alpha=0.12,
                lw=1,
            )
        ordered = np.sort(np.asarray(values, dtype=float))
        ax.step(
            ordered,
            np.arange(1, ordered.size + 1) / ordered.size,
            where="post",
            color=color,
            lw=2.2,
            label=f"observed ({group})" if len(model.observed) > 1 else "observed",
        )
    ax.set_ylabel("cumulative share of observations")
    ax.set_ylim(0, 1.02)
    ax.legend(frameon=False, loc="lower right")
    ax.set_title(f"Data against {lines} data sets replicated from the posterior")
    return ax
