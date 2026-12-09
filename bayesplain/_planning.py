"""How much data is enough to know the answer.

The honest replacement for a power calculation. Power asks how often you would
detect an effect of a size you had to guess at; these functions ask how many
observations it takes before the interval is narrow enough to act on.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

from . import priors
from .core import beta_binomial, intervals
from .result import _Report, _wrap

__all__ = ["PrecisionPlan", "precision_planning", "precision_planning_mean"]


@dataclass(frozen=True)
class PrecisionPlan:
    """How much data a target precision requires.

    :ivar required_n: Observations needed to reach the target width -- per
        group, when planning a comparison of two groups.
    :ivar target_width: The interval width that was asked for.
    :ivar expected_rate: The rate the calculation assumed, or ``None`` when
        planning for an average.
    :ivar level: Credible level.
    :ivar schedule: ``(n, width)`` pairs along the way.
    :ivar prior: The prior assumed.
    :ivar sd: The standard deviation assumed, when planning for an average.
    :ivar groups: 1 for a single estimate, 2 for a difference between groups.
    :ivar unit: Display unit for widths, when planning for an average.
    """

    required_n: int
    target_width: float
    expected_rate: float | None
    level: float
    schedule: np.ndarray
    prior: object = None
    sd: float | None = None
    groups: int = 1
    unit: str = ""

    def _width_text(self, width: float) -> str:
        if self.sd is None:
            return f"{width:.3f} ({width * 100:.1f} percentage points)"
        text = f"{width:.3g}"
        return f"{text} {self.unit}".strip()

    def _target_text(self) -> str:
        if self.sd is None:
            return f"assuming the true rate is near {self.expected_rate:.0%}"
        return f"assuming a standard deviation of {self.sd:g} {self.unit}".rstrip()

    def summary(self) -> _Report:
        """Report the required sample size and the trade-off around it.

        Returns
        -------
        _Report
            Printable text.
        """
        pct = f"{self.level:.0%}"
        lines = [
            "HOW MUCH DATA IS ENOUGH?",
            "",
        ]
        if self.groups == 2:
            what = " on the difference between two groups' averages"
        elif self.sd is not None:
            what = " on an average"
        else:
            what = ""
        per_group = " in each group" if self.groups == 2 else ""
        lines += _wrap(
            f"To get a {pct} credible interval{what} no wider than "
            f"{self._width_text(self.target_width)}, {self._target_text()}, "
            f"you need about {self.required_n:,} observations{per_group}.",
            prefix="  ",
        )
        n_label = "n per group" if self.groups == 2 else "n"
        lines += ["", f"{n_label:>12}{'interval width':>18}", "-" * 32]
        for n, width in self.schedule:
            marker = "  <- target" if n >= self.required_n else ""
            lines.append(f"{int(n):>12,}{width:>18.4g}{marker}")
        lines += [""]
        lines += _wrap(
            "This is the question a power calculation is usually reaching for, "
            "asked in a way that survives contact with a decision. Power asks "
            "how often you would detect an effect of a size you had to guess "
            "at; this asks how precisely you will know the answer, which is "
            "what determines whether you can act on it. Notice the shape of "
            "the table: quadrupling the sample halves the width, so there is "
            "always a point past which more data stops being worth its cost.",
            prefix="  ",
        )
        if self.sd is not None:
            lines += [""]
            lines += _wrap(
                "The answer is only as good as the standard deviation you "
                "assumed, and it scales with its square: plan with twice the "
                "spread and you need four times the data. Take it from a pilot "
                "or an earlier study, and when in doubt plan with a pessimistic "
                "value.",
                prefix="  ",
            )
        return _Report("\n".join(lines))

    def __repr__(self) -> str:
        per_group = " per group" if self.groups == 2 else ""
        return (
            f"<PrecisionPlan: about {self.required_n:,} observations{per_group} "
            f"for a {self.level:.0%} interval of width "
            f"{self._width_text(self.target_width)}, {self._target_text()}>"
            "\nCall .summary() for the schedule."
        )


def precision_planning(
    target_width: float,
    expected_rate: float = 0.5,
    level: float = 0.95,
    prior="uninformed",
    max_n: int = 1_000_000,
) -> PrecisionPlan:
    """Find the sample size that makes an interval narrow enough to act on.

    Computed exactly rather than through a normal approximation: for each
    candidate ``n`` the actual Beta posterior interval is measured, and the
    search stops at the first ``n`` that meets the target.

    Parameters
    ----------
    target_width : float
        The widest interval you could still act on, on the rate's own scale.
        ``0.05`` means five percentage points.
    expected_rate : float, default 0.5
        The rate to plan around. 0.5 is the conservative choice, since a rate
        near one half is the hardest to pin down; plan around a rate closer to
        what you expect if you have grounds for one.
    level : float, default 0.95
        Credible level.
    prior : str, tuple, or BetaPrior, default 'uninformed'
        Prior on the rate. Note that strength alone does not help: a prior
        centered near ``expected_rate`` reduces the data required, while an
        equally strong prior centered elsewhere increases it, since it pulls the
        posterior toward a region of higher variance. Making that distinction
        visible is much of the point of this method.
    max_n : int, default 1_000_000
        Give up beyond this, rather than searching forever for an
        unattainable precision.

    Returns
    -------
    PrecisionPlan
        Call ``.summary()``.

    Examples
    --------
    >>> import bayesplain as bp
    >>> plan = bp.precision_planning(target_width=0.10, expected_rate=0.15)
    >>> plan.required_n
    195

    What matters is not how strong the prior is but whether it agrees with what
    you expect to find. A prior centered on the rate you are planning around
    halves the data you need; one of similar strength centered somewhere else
    *increases* it, because it drags the posterior toward the middle where a
    rate is hardest to pin down:

    >>> agrees = bp.priors.from_previous_study(successes=15, n=100)
    >>> bp.precision_planning(0.10, 0.15, prior=agrees).required_n
    95
    >>> bp.precision_planning(0.10, 0.15, prior="skeptical").required_n
    207
    """
    if not 0.0 < target_width < 1.0:
        raise ValueError(
            f"target_width must be between 0 and 1, got {target_width}. Pass "
            "0.05 for five percentage points."
        )
    if not 0.0 <= expected_rate <= 1.0:
        raise ValueError(f"expected_rate must be between 0 and 1, got {expected_rate}.")
    resolved = priors.resolve_proportion(prior)

    def width_at(n: int) -> float:
        successes = int(round(n * expected_rate))
        post = beta_binomial.posterior(successes, n, resolved.a, resolved.b)
        return float(
            intervals.interval(level=level, kind="eti", dist=post)[1]
            - intervals.interval(level=level, kind="eti", dist=post)[0]
        )

    # Geometric bracket, then bisect: the width falls like 1/sqrt(n), so a
    # linear scan would waste most of its work at the wrong scale.
    low, high = 2, 4
    while width_at(high) > target_width:
        low, high = high, high * 2
        if high > max_n:
            raise ValueError(
                f"a {level:.0%} interval of width {target_width} near a rate "
                f"of {expected_rate:.0%} needs more than {max_n:,} "
                "observations. Either the target is too demanding or the rate "
                "is too close to 0 or 1 to pin down that tightly."
            )
    while low + 1 < high:
        middle = (low + high) // 2
        if width_at(middle) > target_width:
            low = middle
        else:
            high = middle
    required = high

    marks = sorted(
        {
            max(2, required // 8),
            max(2, required // 4),
            max(2, required // 2),
            required,
            required * 2,
        }
    )
    schedule = np.array([[n, width_at(n)] for n in marks], dtype=float)

    return PrecisionPlan(
        required_n=int(required),
        target_width=float(target_width),
        expected_rate=float(expected_rate),
        level=float(level),
        schedule=schedule,
        prior=resolved,
    )


def precision_planning_mean(
    target_width: float,
    sd: float,
    groups: int = 1,
    level: float = 0.95,
    unit: str = "",
    max_n: int = 10_000_000,
) -> PrecisionPlan:
    """Find the sample size that pins down an average, or a difference.

    Exact under the reference prior used by :func:`bayesplain.estimate_mean` and
    :func:`bayesplain.compare_means`: the credible interval for a mean is
    ``mean +/- t * sd / sqrt(n)`` with ``n - 1`` degrees of freedom, so its
    width at any ``n`` can be written down, given the standard deviation you
    expect to see. For two groups the plan assumes equal sizes and equal
    spreads, which is the design that makes the difference most precise.

    Parameters
    ----------
    target_width : float
        The widest interval you could still act on, in the data's own units.
        ``4`` with ``unit="minutes"`` means an interval four minutes wide,
        i.e. plus or minus two.
    sd : float
        The standard deviation you expect in the data -- from a pilot, an
        earlier study, or a published figure.
    groups : {1, 2}, default 1
        Plan for one average, or for the difference between two.
    level : float, default 0.95
        Credible level.
    unit : str, optional
        Display unit.
    max_n : int, default 10_000_000
        Give up beyond this.

    Returns
    -------
    PrecisionPlan
        ``required_n`` is per group when ``groups=2``. Call ``.summary()``.

    Examples
    --------
    Commute times vary with a standard deviation of about 12 minutes. To know
    the average to within plus or minus two minutes:

    >>> import bayesplain as bp
    >>> bp.precision_planning_mean(target_width=4, sd=12).required_n
    141

    Comparing two routes to the same precision takes more than twice as many
    observations in total, because both averages are uncertain:

    >>> bp.precision_planning_mean(target_width=4, sd=12, groups=2).required_n
    278
    """
    if not target_width > 0:
        raise ValueError(f"target_width must be positive, got {target_width}.")
    if not sd > 0:
        raise ValueError(f"sd must be positive, got {sd}.")
    if groups not in (1, 2):
        raise ValueError(f"groups must be 1 or 2, got {groups}.")
    level = intervals._validate_level(level)
    tail = 0.5 + level / 2.0

    def width_at(n: int) -> float:
        if groups == 1:
            return float(2.0 * stats.t.ppf(tail, n - 1) * sd / np.sqrt(n))
        return float(2.0 * stats.t.ppf(tail, 2 * n - 2) * sd * np.sqrt(2.0 / n))

    low, high = 2, 4
    while width_at(high) > target_width:
        low, high = high, high * 2
        if high > max_n:
            raise ValueError(
                f"an interval of width {target_width} with a standard deviation "
                f"of {sd} needs more than {max_n:,} observations. The target is "
                "too demanding for data this variable."
            )
    while low + 1 < high:
        middle = (low + high) // 2
        if width_at(middle) > target_width:
            low = middle
        else:
            high = middle
    required = high

    marks = sorted(
        {
            max(2, required // 8),
            max(2, required // 4),
            max(2, required // 2),
            required,
            required * 2,
        }
    )
    schedule = np.array([[n, width_at(n)] for n in marks], dtype=float)

    return PrecisionPlan(
        required_n=int(required),
        target_width=float(target_width),
        expected_rate=None,
        level=float(level),
        schedule=schedule,
        prior=None,
        sd=float(sd),
        groups=int(groups),
        unit=unit,
    )
