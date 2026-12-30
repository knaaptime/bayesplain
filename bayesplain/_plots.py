"""Every posterior a result holds, one panel each, in the layout of ArviZ.

:meth:`Result.plot_posteriors` draws the headline quantity, each group's own
posterior, and each effect size in a grid of panels, as ArviZ's
``plot_posterior`` does for the variables of a fitted model: the density, the
credible interval with its limits, the median, and, on the headline panel,
the share of the posterior on each side of the threshold and inside a region
of practical equivalence. The draws are independent, so there is no chain
to trace.
"""

from __future__ import annotations

import numpy as np

from ._style import _color
from .core import intervals

__all__ = ["posterior_panels", "draw_panel"]


def posterior_panels(result, effects: bool = True):
    """List the quantities to draw: (title, draws or distribution, scale, unit)."""
    panels = [
        (
            result.quantity,
            result.posterior if result.exact else result.draws,
            result.display_scale,
            result.unit,
        )
    ]
    scale = (
        result.component_scale
        if result.component_scale is not None
        else result.display_scale
    )
    unit = "%" if scale == 100.0 else result.unit
    headline = float(np.median(result.draws))
    # A single quantity's one component is the headline itself.
    single = not result.is_comparison and len(result.components) == 1
    for label, obj in result.components.items():
        if not single:
            panels.append((str(label), obj, scale, unit))
    if effects and result._effects is not None:
        try:
            found = result._effects() or []
        except (NotImplementedError, ValueError):
            found = []
        shown = headline * result.display_scale
        for name, draws in found:
            draws = np.asarray(draws, dtype=float)
            # A comparison's effects can restate the headline in its own
            # units; one panel of it is enough.
            if np.isclose(np.median(draws), shown, rtol=1e-9, atol=1e-12):
                continue
            panels.append((name, draws, 1.0, ""))
    return panels


def _summaries(obj, level, method):
    """Median and interval of a distribution or of draws."""
    if hasattr(obj, "ppf"):
        median = float(obj.median())
        if method == "eti":
            lo, hi = intervals.interval(dist=obj, level=level, method="eti")
        else:
            lo, hi = intervals.hdi_from_dist(obj, level=level)
        return median, (float(lo), float(hi))
    draws = np.asarray(obj, dtype=float)
    lo, hi = intervals.interval(draws=draws, level=level, method=method)
    return float(np.median(draws)), (float(lo), float(hi))


def _curve(obj, points=400):
    """Grid and density, from the distribution where there is one."""
    if hasattr(obj, "pdf"):
        lo, hi = obj.ppf(0.0005), obj.ppf(0.9995)
        grid = np.linspace(lo, hi, points)
        return grid, obj.pdf(grid)
    draws = np.asarray(obj, dtype=float)
    draws = draws[np.isfinite(draws)]
    lo, hi = np.quantile(draws, [0.0005, 0.9995])
    pad = 0.05 * (hi - lo)
    grid = np.linspace(lo - pad, hi + pad, points)
    from scipy.stats import gaussian_kde

    return grid, gaussian_kde(draws)(grid)


def _share_below(obj, value):
    """Posterior probability below ``value``."""
    if hasattr(obj, "cdf"):
        return float(obj.cdf(value))
    return float((np.asarray(obj, dtype=float) < value).mean())


def _num(value, decimals=None):
    """Format a number for a panel label, with a true minus sign."""
    text = f"{value:,.{decimals}f}" if decimals is not None else f"{value:.4g}"
    return text.replace("-", "−")


def draw_panel(
    ax,
    title,
    obj,
    scale,
    unit,
    *,
    level=0.95,
    method="hdi",
    reference=None,
    rope=None,
    decimals=None,
):
    """Draw one posterior: density, interval, median, threshold, ROPE."""
    grid, density = _curve(obj)
    top = float(np.max(density))
    ax.plot(grid * scale, density, color=_color("main"), lw=2)
    ax.fill_between(grid * scale, density, color=_color("fill"), alpha=0.15)
    median, (lo, hi) = _summaries(obj, level, method)
    if decimals is None:
        # One number of places for the panel, set by the interval's width:
        # three significant figures of the width, so the limits and the median
        # read alike and a limit near zero keeps its sign.
        width = abs(hi - lo) * scale
        decimals = int(np.clip(2 - np.floor(np.log10(width)), 0, 6)) if width > 0 else 2
    ax.plot(
        [lo * scale, hi * scale],
        [0, 0],
        color=_color("main"),
        lw=4,
        solid_capstyle="butt",
    )
    for limit in (lo, hi):
        ax.annotate(
            _num(limit * scale, decimals),
            (limit * scale, 0),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    ax.text(
        0.5,
        0.97,
        f"median {_num(median * scale, decimals)}",
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=10,
    )
    name = "highest-density" if method == "hdi" else "equal-tailed"
    ax.annotate(
        f"{level:.0%} {name}",
        ((lo + hi) / 2 * scale, 0),
        # Above the limits' labels, which a narrow interval brings together.
        xytext=(0, 19),
        textcoords="offset points",
        ha="center",
        va="bottom",
        fontsize=9,
        color=_color("main"),
    )
    if rope is not None:
        r_lo, r_hi = rope
        ax.axvspan(r_lo * scale, r_hi * scale, color=_color("fourth"), alpha=0.2, lw=0)
        inside = _share_below(obj, r_hi) - _share_below(obj, r_lo)
        ax.text(
            0.5,
            0.86,
            f"{inside:.1%} in ROPE",
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=9,
            color=_color("fourth_text"),
        )
    if reference is not None:
        below = _share_below(obj, reference)
        ax.axvline(reference * scale, color=_color("accent"), lw=1.2, ls="--")
        ax.text(
            reference * scale,
            top * 0.55,
            f"{below:.1%} < {_num(reference * scale, decimals)} < {1 - below:.1%}",
            ha="center",
            va="center",
            fontsize=9,
            color=_color("accent"),
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.8},
        )
    import textwrap

    heading = title + (f" ({unit})" if unit and unit != "%" else "")
    ax.set_title("\n".join(textwrap.wrap(heading, 40)), fontsize=10)
    ax.set_yticks([])
    ax.set_ylim(bottom=-0.02 * top, top=top * 1.25)
    ax.spines[["top", "right", "left"]].set_visible(False)
    return ax
