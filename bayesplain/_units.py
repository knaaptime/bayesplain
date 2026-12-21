"""One estimate per unit: a rate or an average for each tract, district, school.

The analyses that estimate one quantity take ``by=`` to estimate it for every
unit at once, and ``pool=True`` to pull each unit toward the typical unit by
an amount learned from all of them. The headline is the quantity over all
units together; ``.groups()`` holds one row per unit. The pooled estimates
are drawn unit by unit from the posterior over the pooling grid, rather than
jointly, which is what keeps thousands of units fast.
"""

from __future__ import annotations

import numpy as np
from scipy import stats

from .result import Table, _decimals_for, _fixed, _wrap

#: Units printed in a table before it says how many more there are.
MAX_ROWS = 25

#: Draws per unit for pooled estimates.
UNIT_DRAWS = 10_000

#: Units drawn at once, which bounds the memory a pooled table needs.
CHUNK = 200


def _quantiles(level: float):
    tail = (1.0 - level) / 2.0
    return np.array([tail, 0.5, 1.0 - tail])


def proportion_quantiles(x, n, a, b, pooling, level, seed_rng):
    """Each unit's median and equal-tailed interval for its rate.

    Unpooled, each unit's posterior is an exact Beta. Pooled, it is a mixture
    of Betas over the grid of typical rates and concentrations, drawn unit by
    unit.
    """
    q = _quantiles(level)
    if pooling is None:
        out = stats.beta.ppf(q[:, None], a + x, b + n - x)
        return out[0], out[1], out[2]
    grid = pooling["grid"]
    prob = grid["probability"].ravel()
    mu, kappa = grid["mu"][:, None], grid["kappa"][None, :]
    shape_a, shape_b = (mu * kappa).ravel(), ((1.0 - mu) * kappa).ravel()
    order = np.argsort(prob)[::-1]
    cut = int(np.searchsorted(np.cumsum(prob[order]), 1.0 - 1e-10)) + 1
    cells = order[:cut]
    p = prob[cells] / prob[cells].sum()
    rng = seed_rng()
    lows, mids, highs = [], [], []
    for start in range(0, x.size, CHUNK):
        xs, ns = x[start : start + CHUNK], n[start : start + CHUNK]
        pick = cells[rng.choice(cells.size, size=(xs.size, UNIT_DRAWS), p=p)]
        draws = rng.beta(
            shape_a[pick] + xs[:, None], shape_b[pick] + (ns - xs)[:, None]
        )
        lo, mid, hi = np.quantile(draws, q, axis=1)
        lows.append(lo)
        mids.append(mid)
        highs.append(hi)
    return np.concatenate(lows), np.concatenate(mids), np.concatenate(highs)


def mean_quantiles(sizes, means, sds, pooling, level, seed_rng):
    """Each unit's median and equal-tailed interval for its average.

    Unpooled, each unit's posterior is an exact Student-t. Pooled, each is
    drawn given a between-unit spread from its grid and the overall average
    given that spread.
    """
    q = _quantiles(level)
    if pooling is None:
        scale = sds / np.sqrt(sizes)
        out = stats.t.ppf(q[:, None], df=sizes - 1, loc=means, scale=scale)
        return out[0], out[1], out[2]
    grid = pooling["grid"]
    prob = grid["probability"]
    rng = seed_rng()
    lows, mids, highs = [], [], []
    for start in range(0, means.size, CHUNK):
        obs = grid["observed"][start : start + CHUNK]
        se = grid["standard_errors"][start : start + CHUNK]
        pick = rng.choice(prob.size, size=(obs.size, UNIT_DRAWS), p=prob)
        centre = rng.normal(grid["centre"][pick], grid["centre_sd"][pick])
        tau2 = grid["tau"][pick] ** 2
        weight = tau2 / (tau2 + se[:, None] ** 2)
        draws = rng.normal(
            weight * obs[:, None] + (1.0 - weight) * centre,
            np.sqrt(weight) * se[:, None],
        )
        lo, mid, hi = np.quantile(draws, q, axis=1)
        lows.append(lo)
        mids.append(mid)
        highs.append(hi)
    return np.concatenate(lows), np.concatenate(mids), np.concatenate(highs)


def rate_quantiles(y, t, shape, exposure, level):
    """Each unit's median and equal-tailed interval for its exact Gamma rate."""
    q = _quantiles(level)
    out = stats.gamma.ppf(q[:, None], a=shape + y, scale=1.0 / (exposure + t))
    return out[0], out[1], out[2]


def unit_table(title, names, sizes, quantiles, weights, scale, unit_note):
    """Build the ``.groups()`` method of a per-unit result."""

    def groups(level: float = 0.95) -> Table:
        """Each unit's estimate, with its equal-tailed credible interval.

        Parameters
        ----------
        level : float, default 0.95
            Credible level.

        Returns
        -------
        Table
            One row per unit; it prints the first few and ``.to_frame()``
            holds them all.
        """
        lo, mid, hi = quantiles(level)
        pct = f"{level:.0%}"
        pooled = weights is not None
        lines = [
            title,
            "",
            f"{'unit':<26}{'n':>10}{'estimate':>12}{pct + ' interval':>26}"
            + (f"{'weight':>8}" if pooled else ""),
            "-" * (74 + 8 * pooled),
        ]
        rows = []
        d = _decimals_for(
            [
                v * scale
                for v in np.concatenate([lo[:MAX_ROWS], mid[:MAX_ROWS], hi[:MAX_ROWS]])
            ]
        )
        for i, name in enumerate(names):
            row = {
                "unit": name,
                "n": float(sizes[i]),
                "estimate": float(mid[i]),
                "interval_low": float(lo[i]),
                "interval_high": float(hi[i]),
                "interval_level": level,
            }
            if pooled:
                row["weight"] = float(weights[i])
            rows.append(row)
            if i < MAX_ROWS:
                span = f"{_fixed(lo[i] * scale, d)} to {_fixed(hi[i] * scale, d)}"
                lines.append(
                    f"{str(name)[:25]:<26}{sizes[i]:>10,.0f}"
                    f"{_fixed(mid[i] * scale, d):>12}{span:>26}"
                    + (f"{weights[i]:>8.2f}" if pooled else "")
                )
        if len(names) > MAX_ROWS:
            lines.append(
                f"... and {len(names) - MAX_ROWS:,} more; .to_frame() has every unit"
            )
        lines += [""] + _wrap(unit_note)
        if pooled:
            lines += _wrap(
                "weight is the share of its own estimate each unit keeps; the "
                "rest comes from the typical unit."
            )
        return Table("\n".join(lines), rows)

    return groups
