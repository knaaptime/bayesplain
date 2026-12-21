"""Plain text that displays as itself."""

from __future__ import annotations

import functools

__all__ = ["Text", "as_text"]


class Text(str):
    r"""A string whose display is its own text, not its quoted repr.

    Everything a string does still works; only how a notebook or a console
    shows it differs, so a sentence or a description reads as prose without
    ``print()``.

    >>> Text("two\nlines")
    two
    lines
    """

    __slots__ = ()

    def __repr__(self) -> str:
        return str(self)


def as_text(func):
    """Make a function that returns a string return :class:`Text` instead."""

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        return Text(func(*args, **kwargs))

    return wrapper
