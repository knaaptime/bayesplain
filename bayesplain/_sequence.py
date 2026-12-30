"""The posterior of a proportion after each chunk of ordered outcomes.

``estimate_proportion(outcomes, step=10)`` attaches ``.sequence()``, a table of
the estimate and its interval after every ``step`` outcomes, and
``.plot_sequence()``, the interval narrowing as the outcomes accumulate.
Precision grows like the square root of the number seen, which the table
shows directly.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ._style import _color
from .core import beta_binomial
from .result import _new_axes


def attach_sequence(result, outcomes: np.ndarray, step: int, prior, label: str):
    """Give a proportion's result its sequence table and chart."""
    step = int(step)
    if step < 1:
        raise ValueError(f"step must be at least 1, got {step}.")
    edges = list(range(step, outcomes.size + 1, step))
    if not edges or edges[-1] != outcomes.size:
        edges.append(outcomes.size)
    seen = np.array(edges, dtype=int)
    successes = np.array([int(outcomes[:k].sum()) for k in edges], dtype=int)
    posteriors = [
        beta_binomial.posterior(int(s), int(k), prior.a, prior.b)
        for s, k in zip(successes, seen, strict=True)
    ]

    def sequence(level: float = 0.95) -> pd.DataFrame:
        """Tabulate the estimate and its interval after each chunk of outcomes.

        Parameters
        ----------
        level : float, default 0.95
            Credible level of the equal-tailed intervals.

        Returns
        -------
        pandas.DataFrame
            One row per step: the outcomes seen, the successes among them, the
            posterior mean, the interval's limits, and its width.
        """
        tail = (1.0 - level) / 2.0
        lower = np.array([p.ppf(tail) for p in posteriors])
        upper = np.array([p.ppf(1.0 - tail) for p in posteriors])
        return pd.DataFrame(
            {
                "seen": seen,
                "successes": successes,
                "estimate": [p.mean() for p in posteriors],
                "lower": lower,
                "upper": upper,
                "width": upper - lower,
            }
        ).set_index("seen")

    def draw(ax=None):
        ax = _new_axes(ax)
        table = sequence()
        ax.fill_between(
            table.index,
            table["lower"],
            table["upper"],
            color=_color("fill"),
            alpha=0.20,
            label="95% credible",
        )
        ax.plot(table.index, table["estimate"], color=_color("main"), lw=2)
        ax.plot(
            table.index,
            table["successes"] / table.index,
            color=_color("accent"),
            ls=":",
            lw=1.5,
            label="observed share",
        )
        ax.set_xlabel("observations seen")
        ax.set_ylabel(label)
        ax.legend(frameon=False)
        ax.spines[["top", "right"]].set_visible(False)
        return ax

    result.sequence = sequence
    result.custom_plots = {**result.custom_plots, "sequence": draw}
    return result
