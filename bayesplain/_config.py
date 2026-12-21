"""Package-wide defaults: the seed, the number of draws, and the output style.

The seed is fixed by default, so the same analysis gives the same digits on
every run and every machine. That is reproducibility by default, which a
paper needs as much as a classroom does: a reader rerunning the code gets the
numbers that were reported, and a class running the same cell gets one answer
to discuss. Having fixed the Monte Carlo noise, the package reports it: every
summary of a sampled quantity prints its Monte Carlo standard error.

The style decides what :meth:`Result.summary` prints. ``'research'``, the
default, gives the numbers a paper reports, compactly. ``'teaching'`` gives the
full side-by-side document that :meth:`Result.explain` prints, with each
number read in a sentence and the two answers reconciled; a course sets it once,
in its first cell.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "DEFAULT_SEED",
    "DEFAULT_DRAWS",
    "STYLES",
    "get_seed",
    "set_seed",
    "get_draws",
    "set_draws",
    "get_style",
    "set_style",
    "make_rng",
]

DEFAULT_SEED = 12345
DEFAULT_DRAWS = 100_000

#: The output styles :func:`set_style` accepts.
STYLES = ("research", "teaching")

_state = {"seed": DEFAULT_SEED, "draws": DEFAULT_DRAWS, "style": "research"}


def get_seed() -> int | None:
    """Return the current default seed.

    Returns
    -------
    int or None
        The seed used when a call does not supply its own. ``None`` means
        draws are non-reproducible.
    """
    return _state["seed"]


def set_seed(seed: int | None) -> None:
    """Set the default seed for every subsequent analysis.

    Parameters
    ----------
    seed : int or None
        Seed to use. Pass ``None`` for genuinely random draws, which is the
        right choice when demonstrating that Monte Carlo error is real.
    """
    if seed is not None:
        seed = int(seed)
    _state["seed"] = seed


def get_draws() -> int:
    """Return the current default number of posterior draws.

    Returns
    -------
    int
        Draws taken for quantities that require sampling.
    """
    return _state["draws"]


def set_draws(n_draws: int) -> None:
    """Set the default number of posterior draws.

    Parameters
    ----------
    n_draws : int
        Must be at least 1000; below that, Monte Carlo error starts showing up
        in the second decimal place of a reported probability.
    """
    n_draws = int(n_draws)
    if n_draws < 1000:
        raise ValueError(
            f"n_draws must be at least 1000, got {n_draws}. Below that, Monte "
            "Carlo error is large enough to change a reported probability."
        )
    _state["draws"] = n_draws


def get_style() -> str:
    """Return the current output style.

    Returns
    -------
    str
        ``'research'`` or ``'teaching'``; see :func:`set_style`.
    """
    return _state["style"]


def set_style(style: str) -> None:
    """Set what :meth:`Result.summary` prints for every subsequent result.

    Parameters
    ----------
    style : {'research', 'teaching'}
        ``'research'``, the default, prints the numbers a paper reports.
        ``'teaching'`` prints the full document :meth:`Result.explain` gives,
        with each number read in a sentence; set it once at the top of a
        course notebook.

    Examples
    --------
    >>> import bayesplain as bp
    >>> bp.set_style("teaching")
    >>> bp.get_style()
    'teaching'
    >>> bp.set_style("research")
    """
    if style not in STYLES:
        raise ValueError(
            f"style must be one of {', '.join(repr(s) for s in STYLES)}, got {style!r}."
        )
    _state["style"] = style


def make_rng(seed: int | None = "unset") -> np.random.Generator:
    """Build a random generator, honouring the package default.

    Parameters
    ----------
    seed : int, None, or 'unset'
        An explicit seed, ``None`` for non-reproducible draws, or the sentinel
        ``'unset'`` to fall back to the package default.

    Returns
    -------
    numpy.random.Generator
        A fresh generator.
    """
    if isinstance(seed, str) and seed == "unset":
        seed = _state["seed"]
    return np.random.default_rng(seed)
