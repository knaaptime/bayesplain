"""A summary laid out the way statsmodels lays one out, and as data frames.

A centered title, a block of labeled facts in two columns, a table of
estimates with the interval's bounds in columns named lower and upper, the
frequentist row's p-value and the posterior row's Bayes factor beside them,
and numbered notes, between rules 82 characters wide. The same summary
displays as HTML in a notebook and converts to data frames, so the numbers a
reader sees are the numbers a script gets.
"""

from __future__ import annotations

import html
import textwrap

import numpy as np

__all__ = ["Summary"]

WIDTH = 82
_HALF = 39
_NUMBER = 10


def _number(value, decimals: int) -> str:
    """Format one table entry, blank when there is no value."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    if not np.isfinite(value):
        return "inf" if value > 0 else "-inf"
    return f"{value:,.{decimals}f}"


def _format_bf(log_bf: float) -> str:
    """Print a Bayes factor from its log, so that no size overflows.

    ``exp`` overflows past about e^709 and underflows below about e^-745, so a
    Bayes factor beyond 10^±300 is written from its base-10 log instead. An
    ordinary one prints as before, ``1.06e+04``; the correlation of income and
    rent across 2,412 tracts prints ``1.43e+491`` rather than ``inf``.

    Examples
    --------
    >>> _format_bf(0.0)
    '1'
    >>> _format_bf(1129.418)
    '3.16e+490'
    >>> _format_bf(-1129.418)
    '3.16e-491'
    """
    if np.isnan(log_bf):
        return "nan"
    if np.isinf(log_bf):
        return "inf" if log_bf > 0 else "0"
    log10 = log_bf / np.log(10.0)
    if abs(log10) < 300:
        return f"{np.exp(log_bf):.3g}"
    exponent = int(np.floor(log10))
    mantissa = 10.0 ** (log10 - exponent)
    if float(f"{mantissa:.3g}") >= 10.0:
        mantissa, exponent = mantissa / 10.0, exponent + 1
    return f"{mantissa:.3g}e{exponent:+03d}"


def _bf(log_bf10) -> str:
    """Format a Bayes factor cell from its log, blank when there is none."""
    if log_bf10 is None or (isinstance(log_bf10, float) and np.isnan(log_bf10)):
        return ""
    return _format_bf(float(log_bf10))


def _general(value) -> str:
    """Format a statistic or a p-value to four significant figures."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    return f"{value:.4g}"


class Summary:
    """The headline numbers of a result, as text, as HTML, and as data frames.

    What :meth:`bayesplain.Result.summary` returns under the default
    ``'research'`` style. It prints like a statsmodels summary; in a notebook
    it displays as tables; :meth:`to_frame` and :attr:`tables` give the same
    numbers as data frames.

    Parameters
    ----------
    title : str
        Centered above the first rule.
    info : sequence of (str, str)
        Labeled facts for the header block, in order.
    rows : sequence of (str, dict)
        Each row's label and its values by column: ``estimate``, ``sd``,
        ``lower``, ``upper``, ``statistic``, ``p_value``, and ``log_bf10``,
        from which the ``BF10`` column prints. Missing columns are blank.
    level : float
        Credible and confidence level of the interval columns.
    decimals : int
        Decimal places for the estimate, spread, and interval columns.
    test : str, optional
        The conventional test, named under the table.
    notes : sequence of str, optional
        Caveats specific to this data, numbered under the table.
    unit : str, optional
        The unit of the estimate columns.
    """

    COLUMNS = ("estimate", "sd", "lower", "upper", "statistic", "p_value", "bf10")

    def __init__(
        self,
        title: str,
        info,
        rows,
        level: float = 0.95,
        decimals: int | None = None,
        test: str = "",
        notes=(),
        unit: str = "",
    ) -> None:
        self.title = title
        self.info = [(str(label), str(value)) for label, value in info]
        self.rows = [(str(label), dict(values)) for label, values in rows]
        self.level = float(level)
        self.decimals = self._auto_decimals() if decimals is None else int(decimals)
        self.test = test
        self.notes = [
            note if note.rstrip().endswith((".", "?", "!", ":")) else f"{note}."
            for note in notes
            if note
        ]
        self.unit = unit

    def _auto_decimals(self) -> int:
        """Choose decimals from the largest value, as statsmodels shows four.

        Four significant digits on the largest estimate or bound, no fewer
        than none and no more than four places.
        """
        values = [
            abs(float(v))
            for _, row in self.rows
            for k, v in row.items()
            if k in ("estimate", "sd", "lower", "upper")
            and v is not None
            and np.isfinite(v)
        ]
        top = max(values, default=0.0)
        if top == 0:
            return 3
        return int(np.clip(3 - np.floor(np.log10(top)), 0, 4))

    # -- the column headings ------------------------------------------------

    def _headings(self) -> list[str]:
        # Named for what they hold, not by quantiles: the posterior row's
        # interval is highest-density by default, which no pair of tail
        # quantiles describes, and the header block states the level.
        headings = ["estimate", "sd", "lower", "upper", "statistic", "p-value"]
        return headings + ["BF10"] if self._has_bf else headings

    @property
    def _has_bf(self) -> bool:
        """Whether any row carries a Bayes factor, and so the table its column."""
        return any(values.get("log_bf10") is not None for _, values in self.rows)

    def _cells(self, values: dict) -> list[str]:
        d = self.decimals
        return [
            _number(values.get("estimate"), d),
            _number(values.get("sd"), d),
            _number(values.get("lower"), d),
            _number(values.get("upper"), d),
            _general(values.get("statistic")),
            "< 1e-300"
            if values.get("p_value") == 0
            else _general(values.get("p_value")),
        ] + ([_bf(values.get("log_bf10"))] if self._has_bf else [])

    # -- text ----------------------------------------------------------------

    def _info_lines(self) -> list[str]:
        """Pair the labeled facts into two columns; long ones take a line."""
        lines, pending = [], None
        for label, value in self.info:
            text = f"{label}:"
            if len(text) + 1 + len(value) <= _HALF:
                cell = f"{text:<{_HALF - len(value)}}{value}"
                if pending is None:
                    pending = cell
                else:
                    lines.append(f"{pending:<{_HALF}}{'':4}{cell}")
                    pending = None
                continue
            if pending is not None:
                lines.append(pending)
                pending = None
            lines += textwrap.wrap(
                f"{text} {value}",
                width=WIDTH,
                break_on_hyphens=False,
                subsequent_indent=" " * (len(text) + 1),
            )
        if pending is not None:
            lines.append(pending)
        return lines

    def as_text(self) -> str:
        """Lay the summary out as text, 82 characters wide.

        Returns
        -------
        str
            The title, the header block, the table, the test, and the notes.
        """
        label_width = WIDTH - _NUMBER * len(self._headings())
        lines = [self.title.center(WIDTH).rstrip(), "=" * WIDTH]
        lines += self._info_lines()
        lines += ["=" * WIDTH]
        lines += [
            " " * label_width + "".join(f"{h:>{_NUMBER}}" for h in self._headings())
        ]
        lines += ["-" * WIDTH]
        for label, values in self.rows:
            short = (
                label if len(label) < label_width else label[: label_width - 2] + "…"
            )
            lines.append(
                (
                    f"{short:<{label_width}}"
                    + "".join(f"{c:>{_NUMBER}}" for c in self._cells(values))
                ).rstrip()
            )
        lines += ["=" * WIDTH]
        if self.test:
            lines += textwrap.wrap(
                f"Test: {self.test}",
                width=WIDTH,
                break_on_hyphens=False,
                subsequent_indent="      ",
            )
        if self.notes:
            lines += ["Notes:"]
            for i, note in enumerate(self.notes, start=1):
                lines += textwrap.wrap(
                    f"[{i}] {note}",
                    width=WIDTH,
                    break_on_hyphens=False,
                    subsequent_indent="    ",
                )
        return "\n".join(lines)

    @property
    def text(self) -> str:
        """The summary as text, as :meth:`as_text` gives it."""
        return self.as_text()

    def __str__(self) -> str:
        return self.as_text()

    def __repr__(self) -> str:
        return self.as_text()

    # -- HTML ----------------------------------------------------------------

    def as_html(self) -> str:
        """Lay the summary out as HTML tables, for a notebook.

        Returns
        -------
        str
            A captioned table of the labeled facts, a table of estimates with
            row and column headers, then the test and the notes.
        """
        esc = html.escape
        info = "".join(
            f'<tr><th scope="row" style="text-align:left">{esc(label)}</th>'
            f'<td style="text-align:right">{esc(value)}</td></tr>'
            for label, value in self.info
        )
        head = "".join(f'<th scope="col">{esc(h)}</th>' for h in self._headings())
        body = "".join(
            f'<tr><th scope="row" style="text-align:left">{esc(label)}</th>'
            + "".join(
                f'<td style="text-align:right">{esc(c)}</td>'
                for c in self._cells(values)
            )
            + "</tr>"
            for label, values in self.rows
        )
        foot = ""
        if self.test:
            foot += f"<p><small>Test: {esc(self.test)}</small></p>"
        if self.notes:
            foot += (
                "<ol>"
                + "".join(f"<li><small>{esc(note)}</small></li>" for note in self.notes)
                + "</ol>"
            )
        return (
            '<div class="bayesplain-summary">'
            f'<table><caption style="text-align:left;font-weight:bold">'
            f"{esc(self.title)}</caption><tbody>{info}</tbody></table>"
            f"<table><thead><tr><th></th>{head}</tr></thead><tbody>{body}"
            f"</tbody></table>{foot}</div>"
        )

    def _repr_html_(self) -> str:
        return self.as_html()

    # -- data frames ----------------------------------------------------------

    def to_frame(self):
        """Return the table of estimates as a data frame.

        Returns
        -------
        pandas.DataFrame
            One row per line of the table, unrounded, in the units of the
            printed table, with ``log_bf10`` beside ``bf10``, since a Bayes
            factor past about 1e308 is infinite as a float. ``attrs`` holds the
            header block as ``info``, the ``test``, the ``notes``, the
            ``unit``, and the ``level``.
        """
        import pandas as pd

        def entry(values, column):
            if column != "bf10":
                return values.get(column)
            log_bf = values.get("log_bf10")
            if log_bf is None:
                return None
            with np.errstate(over="ignore"):
                return float(np.exp(log_bf))

        frame = pd.DataFrame(
            [
                {
                    **{column: entry(values, column) for column in self.COLUMNS},
                    "log_bf10": values.get("log_bf10"),
                }
                for _, values in self.rows
            ],
            index=pd.Index([label for label, _ in self.rows], name=None),
            dtype=float,
        )
        frame.attrs.update(
            info=dict(self.info),
            test=self.test,
            notes=list(self.notes),
            unit=self.unit,
            level=self.level,
        )
        return frame

    @property
    def tables(self) -> list:
        """The header block and the table of estimates, as two data frames."""
        import pandas as pd

        info = pd.DataFrame(self.info, columns=["", "value"]).set_index("")
        return [info, self.to_frame()]
