"""Bayes' rule for a screening test, laid out as whole counts.

:func:`natural_frequencies` turns how often a test flags cases with and
without a condition into how often a flagged case has it: P(condition |
flagged) from P(flagged | condition). It shows the arithmetic as counts of
1,000 imagined cases, the form in which people reason about it correctly
(Gigerenzer and Hoffrage, 1995).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .result import _Report, _wrap

__all__ = ["NaturalFrequencies", "natural_frequencies"]


@dataclass(frozen=True)
class NaturalFrequencies:
    """A 2x2 grid of whole counts, and what it implies.

    :ivar table: ``[[true positive, false negative], [false positive, true
        negative]]`` as integers.
    :ivar n: Total number of imagined cases.
    :ivar base_rate: The prevalence that was assumed.
    :ivar sensitivity: The detection rate that was assumed.
    :ivar specificity: The correct-clearance rate that was assumed.
    :ivar case_label: What one row of the imagined data is.
    :ivar condition_label: The thing being detected.
    :ivar flag_label: What the detector does when it fires.
    """

    table: np.ndarray
    n: int
    base_rate: float
    sensitivity: float
    specificity: float
    case_label: str = "cases"
    condition_label: str = "the condition"
    flag_label: str = "flagged"

    @property
    def true_positives(self) -> int:
        """Cases that have the condition and were flagged."""
        return int(self.table[0, 0])

    @property
    def false_negatives(self) -> int:
        """Cases that have the condition and were missed."""
        return int(self.table[0, 1])

    @property
    def false_positives(self) -> int:
        """Cases that do not have the condition but were flagged anyway."""
        return int(self.table[1, 0])

    @property
    def true_negatives(self) -> int:
        """Cases that do not have the condition and were correctly cleared."""
        return int(self.table[1, 1])

    @property
    def flagged(self) -> int:
        """Total number of cases the detector flagged."""
        return self.true_positives + self.false_positives

    @property
    def with_condition(self) -> int:
        """Total number of cases that actually have the condition."""
        return self.true_positives + self.false_negatives

    @property
    def posterior_given_flag(self) -> float:
        """Share of flagged cases that actually have the condition.

        This is the number the exercise is about, and it is obtained by
        dividing one count by another -- no formula required.
        """
        return self.true_positives / self.flagged if self.flagged else float("nan")

    @property
    def posterior_given_no_flag(self) -> float:
        """Share of un-flagged cases that have the condition anyway."""
        cleared = self.false_negatives + self.true_negatives
        return self.false_negatives / cleared if cleared else float("nan")

    def bayes_rule_check(self) -> float:
        """Compute the same answer from the formula, for comparison.

        Returns
        -------
        float
            ``P(condition | flag)`` by Bayes' rule. Agrees with
            :attr:`posterior_given_flag` up to the rounding needed to keep the
            grid in whole numbers, which is the point: the counting and the
            formula are the same operation.
        """
        hit = self.base_rate * self.sensitivity
        false_alarm = (1.0 - self.base_rate) * (1.0 - self.specificity)
        return hit / (hit + false_alarm)

    def summary(self) -> _Report:
        """Print the grid and read the answer off it.

        Returns
        -------
        _Report
            Printable text with no probability in the table itself.
        """
        flagged_col = self.flag_label
        cleared_col = f"not {self.flag_label}"

        # The condition is named once in a caption rather than repeated down
        # the stub, so a long label cannot push the table past terminal width.
        stub = 7
        col = max(len(flagged_col), len(cleared_col), 9) + 3
        line = "  " + "-" * (stub + 3 * col)

        rows = [
            f"IMAGINE {self.n:,} {self.case_label.upper()}",
            "",
            "Nothing below is a probability. Every number is a count of "
            f"{self.case_label}.",
            f"Rows: does it have {self.condition_label}?",
            "",
            f"  {'':<{stub}}{flagged_col:>{col}}{cleared_col:>{col}}{'total':>{col}}",
            f"  {'yes':<{stub}}{self.true_positives:>{col},}"
            f"{self.false_negatives:>{col},}{self.with_condition:>{col},}",
            f"  {'no':<{stub}}{self.false_positives:>{col},}"
            f"{self.true_negatives:>{col},}"
            f"{self.n - self.with_condition:>{col},}",
            line,
            f"  {'total':<{stub}}{self.flagged:>{col},}"
            f"{self.n - self.flagged:>{col},}{self.n:>{col},}",
            "",
        ]
        rows += _wrap(
            f"Of the {self.flagged:,} {self.case_label} the tool "
            f"{self.flag_label}, {self.true_positives:,} actually have "
            f"{self.condition_label}. So a {self.flag_label} case has "
            f"{self.condition_label} {self.true_positives:,} times out of "
            f"{self.flagged:,} — about {self.posterior_given_flag:.0%}.",
            prefix="  ",
        )
        rows += [""]
        rows += _wrap(
            f"Before the tool looked at anything, {self.with_condition:,} of "
            f"{self.n:,} {self.case_label} had {self.condition_label}: about "
            f"{self.base_rate:.0%}. Being {self.flag_label} moves that to "
            f"{self.posterior_given_flag:.0%}.",
            prefix="  ",
        )
        rows += [""]
        rows += _wrap(self._moral(), prefix="  ")
        return _Report("\n".join(rows))

    def _moral(self) -> str:
        """State what this particular set of numbers should teach."""
        post = self.posterior_given_flag
        if post < 0.5:
            return (
                "Read that again: even after the tool fires, it is still more "
                "likely than not that the case is fine. A detector can be "
                "accurate and still be wrong most of the time it fires, and "
                "the reason is the base rate — there are simply far more cases "
                "without the condition for it to make mistakes on. Anyone "
                "acting on the flag alone is acting on a coin flip or worse."
            )
        if post < 0.8:
            return (
                "The flag is informative but not decisive: a meaningful share "
                "of flagged cases are fine. Whether that is good enough "
                "depends entirely on what happens to a case once it is "
                "flagged, which is a policy question and not a statistical one."
            )
        return (
            "Here the flag is strong evidence. Worth noticing what makes it "
            "so: not the detector's accuracy alone, but that accuracy "
            "combined with a base rate high enough that false alarms cannot "
            "swamp the true ones. Change the base rate and the same detector "
            "tells you much less."
        )

    def __repr__(self) -> str:
        return (
            f"<NaturalFrequencies: {self.true_positives:,} of "
            f"{self.flagged:,} {self.flag_label} {self.case_label} have "
            f"{self.condition_label} ({self.posterior_given_flag:.0%}); "
            f"base rate {self.base_rate:.0%}>"
            "\nCall .summary() to see the grid."
        )


def natural_frequencies(
    base_rate: float,
    sensitivity: float,
    specificity: float,
    n: int = 1000,
    case_label: str = "cases",
    condition_label: str = "the condition",
    flag_label: str = "flagged",
) -> NaturalFrequencies:
    """Lay out a detection problem as whole counts instead of probabilities.

    People are far better at reasoning about "144 of these 312" than about
    ``P(A|B)``, and the two are mathematically identical. This builds the grid
    of counts so a class can find the answer by dividing one number by another,
    and only afterwards be told they have just applied Bayes' rule.

    Parameters
    ----------
    base_rate : float
        Share of cases that actually have the condition, in (0, 1).
    sensitivity : float
        Share of cases *with* the condition that get flagged, in (0, 1].
    specificity : float
        Share of cases *without* the condition that correctly do not get
        flagged, in (0, 1].
    n : int, default 1000
        How many cases to imagine. A round number is the point; 1,000 keeps
        every cell a whole number for most realistic inputs.
    case_label : str, default 'cases'
        Plural noun for one row of the imagined data, e.g. ``"permits"``.
    condition_label : str, default 'the condition'
        The thing being detected, e.g. ``"a code violation"``.
    flag_label : str, default 'flagged'
        Past-tense verb for what the detector does, e.g. ``"flagged"``.

    Returns
    -------
    NaturalFrequencies
        Call ``.summary()`` to print the grid.

    Examples
    --------
    An inspection-targeting tool that is 90% accurate both ways, looking for a
    violation that 5% of permits actually have:

    >>> import bayesplain as bp
    >>> grid = bp.natural_frequencies(
    ...     base_rate=0.05, sensitivity=0.90, specificity=0.90,
    ...     n=1000, case_label="permits", condition_label="a violation",
    ... )
    >>> grid.flagged
    140
    >>> round(grid.posterior_given_flag, 3)
    0.321

    Ninety percent accurate both ways, and yet only about a third of the
    permits it flags actually have a violation. Raise the base rate to 16% and
    the same tool gets it right 63% of the time — the detector did not change,
    the world did.

    Notes
    -----
    Counts are rounded so that every row and column sums exactly, which means
    :attr:`NaturalFrequencies.posterior_given_flag` can differ from
    :meth:`NaturalFrequencies.bayes_rule_check` in the third decimal place. That
    discrepancy is worth showing rather than hiding: it is the cost of insisting
    on whole permits, and it is smaller than any decision would turn on.
    """
    for name, value in (
        ("base_rate", base_rate),
        ("sensitivity", sensitivity),
        ("specificity", specificity),
    ):
        if not 0.0 < value <= 1.0:
            raise ValueError(f"{name} must be a share between 0 and 1, got {value}.")
    if base_rate >= 1.0:
        raise ValueError(
            f"base_rate must be below 1, got {base_rate}: if every case has "
            "the condition there is nothing to detect."
        )
    n = int(n)
    if n < 100:
        raise ValueError(
            f"n must be at least 100 for the grid to stay in whole numbers, "
            f"got {n}. 1,000 is the conventional choice."
        )

    with_condition = int(round(n * base_rate))
    without_condition = n - with_condition
    true_positives = int(round(with_condition * sensitivity))
    true_negatives = int(round(without_condition * specificity))

    table = np.array(
        [
            [true_positives, with_condition - true_positives],
            [without_condition - true_negatives, true_negatives],
        ],
        dtype=int,
    )
    if table.sum() != n:  # pragma: no cover - guarded by the arithmetic above
        raise RuntimeError("the grid failed to sum to n; this is a bug.")

    return NaturalFrequencies(
        table=table,
        n=n,
        base_rate=float(base_rate),
        sensitivity=float(sensitivity),
        specificity=float(specificity),
        case_label=case_label,
        condition_label=condition_label,
        flag_label=flag_label,
    )
