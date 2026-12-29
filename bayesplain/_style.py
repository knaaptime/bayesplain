"""Plot colors: the package's own, unless a matplotlib style sets others.

Every plot asks for a color by its role. Under matplotlib's default color
cycle the package draws in its own palette; once a style or an ``rcParams``
change sets a different cycle, as a book's or a course's ``matplotlibrc``
does, the roles take that cycle's colors instead, so a figure matches the
document it sits in without styling code in the cell.
"""

from __future__ import annotations

__all__ = ["_color"]

#: The package's own palette, by role.
_OWN = {
    "main": "#22223b",
    "fill": "#4a4e69",
    "accent": "#c9184a",
    "muted": "#9a8c98",
    "third": "#2a9d8f",
    "fourth": "#e09f3e",
    "fourth_text": "#9c6644",
}

#: matplotlib's default cycle, whose presence means no style has been set.
_DEFAULT_CYCLE = ("#1f77b4", "#ff7f0e", "#2ca02c", "#d62728")


def _color(role: str) -> str:
    """Return the color for a plot role, from the active style if one is set.

    Examples
    --------
    >>> import matplotlib as mpl
    >>> book = {"axes.prop_cycle": mpl.cycler(color=["#0467a8", "#e0691e"])}
    >>> with mpl.rc_context(book):
    ...     _color("main"), _color("accent")
    ('#0467a8', '#e0691e')
    """
    import matplotlib as mpl

    cycle = [str(c) for c in mpl.rcParams["axes.prop_cycle"].by_key().get("color", [])]
    if not cycle or tuple(c.lower() for c in cycle[:4]) == _DEFAULT_CYCLE:
        return _OWN[role]
    pick = {
        "main": 0,
        "fill": 0,
        "accent": 1,
        "third": 2,
        "fourth": 3,
        "fourth_text": 3,
    }
    if role == "muted":
        return str(mpl.rcParams.get("axes.edgecolor", _OWN["muted"]))
    return cycle[pick[role] % len(cycle)]
