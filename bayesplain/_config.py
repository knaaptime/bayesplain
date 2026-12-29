"""Package-wide defaults: the seed, the number of draws, and the output style.

No seed is set by default. An analysis uses the seed passed as ``seed=``, or
the one set with :func:`set_seed`, and otherwise draws a fresh seed from the
operating system. Either way the result records the seed it used, as
``Result.seed``, and prints it beside the draws, so any result can be
reproduced after the fact. A script, notebook, or chapter sets its seed in
its first lines, where a reader sees it. Every summary of a sampled quantity
also prints its Monte Carlo standard error.

The style decides what :meth:`Result.summary` prints. ``'research'``, the
default, gives the numbers a paper reports, compactly. ``'teaching'`` gives the
full side-by-side document that :meth:`Result.explain` prints, with each
number read in a sentence and the two answers reconciled; a course sets it once,
in its first cell.
"""

from __future__ import annotations

import functools

import numpy as np

__all__ = [
    "DEFAULT_DRAWS",
    "STYLES",
    "get_seed",
    "set_seed",
    "get_draws",
    "set_draws",
    "get_style",
    "set_style",
    "make_rng",
    "resolve_seed",
    "records_seed",
]

DEFAULT_DRAWS = 100_000

#: The output styles :func:`set_style` accepts.
STYLES = ("research", "teaching")

_state = {"seed": None, "draws": DEFAULT_DRAWS, "style": "research"}


def get_seed() -> int | None:
    """Return the current default seed.

    Returns
    -------
    int or None
        The seed used when a call does not supply its own. ``None``, the
        default, means each analysis draws a fresh seed and records it.
    """
    return _state["seed"]


def set_seed(seed: int | None) -> None:
    """Set the default seed for every subsequent analysis.

    Parameters
    ----------
    seed : int or None
        Seed to use. ``None`` restores the default, under which each analysis
        draws a fresh seed and records it as ``Result.seed``.

    Examples
    --------
    >>> import bayesplain as bp
    >>> bp.set_seed(12345)
    >>> bp.compare_means([4.1, 5.0, 6.2, 5.5], [6.0, 7.1, 6.6, 7.9]).seed
    12345
    >>> bp.set_seed(None)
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
    """Build a random generator, honoring the package default.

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


def resolve_seed(seed: int | None | str = "unset") -> int:
    """Settle the seed an analysis uses, drawing a fresh one if none is set.

    Parameters
    ----------
    seed : int, None, or 'unset'
        An explicit seed; ``None`` for a fresh one; or the sentinel
        ``'unset'`` to take the seed set with :func:`set_seed`, and a fresh one
        if none is set.

    Returns
    -------
    int
        The seed, a non-negative integer that reproduces the draws.
    """
    if isinstance(seed, str) and seed == "unset":
        seed = _state["seed"]
    if seed is None:
        return int(np.random.SeedSequence().generate_state(1)[0])
    return int(seed)


def records_seed(analysis):
    """Settle an analysis's seed once, and record it on the result it returns.

    Every generator the analysis builds, and every refit it offers, then uses
    the same seed, so ``Result.seed`` reproduces the whole result.
    """

    @functools.wraps(analysis)
    def run(*args, seed="unset", **kwargs):
        seed = resolve_seed(seed)
        result = analysis(*args, seed=seed, **kwargs)
        if getattr(result, "seed", "absent") is None:
            result.seed = seed
        return result

    return run
