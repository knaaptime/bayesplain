"""Reading columns out of a data frame by name.

Students meet data as a table long before they meet it as arrays, so every
analysis that takes samples also accepts column names plus ``data=``. Nothing
here imports pandas: anything that can be indexed by a column name and whose
columns have ``.to_numpy()`` works.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "NAN_POLICIES",
    "binary",
    "binary_by",
    "check_nan_policy",
    "column",
    "crosstab",
    "enforce_nan_policy",
    "levels",
    "n_missing",
    "read_weights",
    "split_by",
]

#: What an analysis may do with missing values: drop them and say how many,
#: or refuse to run.
NAN_POLICIES = ("omit", "raise")


def check_nan_policy(nan_policy: str) -> str:
    """Refuse a ``nan_policy`` other than ``'omit'`` or ``'raise'``.

    Parameters
    ----------
    nan_policy : str
        The value passed by the caller.

    Returns
    -------
    str
        The same value, once checked.
    """
    if nan_policy not in NAN_POLICIES:
        raise ValueError(f"nan_policy must be 'omit' or 'raise', got {nan_policy!r}.")
    return nan_policy


def enforce_nan_policy(nan_policy: str, dropped: int, what: str = "missing values"):
    """Raise when values are missing and the caller asked not to drop them.

    Parameters
    ----------
    nan_policy : {'omit', 'raise'}
        The caller's choice.
    dropped : int
        How many cases are missing a value.
    what : str, default 'missing values'
        What is missing, plural, for the message.
    """
    check_nan_policy(nan_policy)
    if nan_policy == "raise" and dropped > 0:
        noun = what[:-1] if dropped == 1 and what.endswith("s") else what
        them = "it" if dropped == 1 else "them"
        raise ValueError(
            f"{dropped:,} {noun} found, and nan_policy='raise'. Drop or fill "
            f"{them} first, or pass nan_policy='omit' to drop {them} and have "
            "the result say how many."
        )


def n_missing(*arrays) -> int:
    """Count the cases missing a value in any of several aligned arrays.

    Parameters
    ----------
    *arrays : array_like
        Arrays of equal length, one entry per case.

    Returns
    -------
    int
        How many cases have at least one missing entry.
    """
    columns = [np.asarray(values, dtype=object).ravel() for values in arrays]
    sizes = {column.size for column in columns}
    if len(sizes) > 1:
        raise ValueError(
            f"got {' and '.join(str(c.size) for c in columns)} entries; the "
            "columns must line up one to one, one entry per case."
        )
    keep = None
    for values in columns:
        present = _present(values)
        keep = present if keep is None else keep & present
    return 0 if keep is None else int((~keep).sum())


def column(value, data, role: str = "x"):
    """Resolve ``value`` to an array, looking it up in ``data`` if it is a name.

    Parameters
    ----------
    value : str or array_like
        A column name, or the values themselves.
    data : data frame or None
        Where to look names up.
    role : str
        Which argument this is, for error messages.

    Returns
    -------
    tuple
        ``(values, name)``, where ``name`` is the column name or ``None``.
    """
    if not isinstance(value, str):
        if data is not None and value is not None:
            raise ValueError(
                f"data= was given, so {role} should be a column name, not values."
            )
        return value, None
    if data is None:
        raise ValueError(
            f"{role}={value!r} looks like a column name, but no data= was given "
            "to look it up in. Pass data=your_frame, or pass the values "
            "themselves."
        )
    try:
        series = data[value]
    except (KeyError, IndexError, TypeError) as err:
        columns = ", ".join(repr(c) for c in list(getattr(data, "columns", []))[:12])
        raise ValueError(
            f"no column named {value!r} in data. Columns include: {columns}."
        ) from err
    values = series.to_numpy() if hasattr(series, "to_numpy") else series
    return np.asarray(values), value


def split_by(values, keys, name: str | None = None):
    """Split one column of values into groups by a second column of labels.

    Parameters
    ----------
    values : array_like
        The observations.
    keys : array_like
        One group label per observation. Rows with a missing label are
        dropped.
    name : str, optional
        The label column's name. Used to name groups whose labels are bare
        booleans, so that ``rowhouse=True`` reads as more than ``True``.

    Returns
    -------
    tuple
        ``(names, samples)``, with groups in sorted order of their labels so
        that the same data always produce the same orientation.
    """
    values = np.asarray(values).ravel()
    keys = np.asarray(keys).ravel()
    if values.size != keys.size:
        raise ValueError(
            f"there are {values.size} values but {keys.size} group labels; they "
            "must line up one to one."
        )
    present = np.array([k is not None and k == k for k in keys], dtype=bool)
    levels = sorted(set(keys[present].tolist()), key=lambda k: (str(type(k)), k))
    names = []
    for level in levels:
        if isinstance(level, (bool, np.bool_)) and name:
            names.append(f"{name}={level}")
        else:
            names.append(str(level))
    samples = [values[present & (keys == level)] for level in levels]
    return names, samples


def _present(keys) -> np.ndarray:
    """Mask of labels that are not missing."""
    return np.array([k is not None and k == k for k in keys], dtype=bool)


def levels(keys, name: str | None = None):
    """Return the distinct labels in a column, sorted, and their display names.

    Parameters
    ----------
    keys : array_like
        One label per observation. Missing labels are skipped.
    name : str, optional
        The column's name, used for bare boolean labels.

    Returns
    -------
    tuple
        ``(levels, names)``: the labels themselves, and how to print them.
    """
    keys = np.asarray(keys, dtype=object).ravel()
    found = sorted(set(keys[_present(keys)].tolist()), key=lambda k: (str(type(k)), k))
    names = [
        f"{name}={level}"
        if isinstance(level, (bool, np.bool_)) and name
        else str(level)
        for level in found
    ]
    return found, names


def binary(values, role: str = "successes") -> np.ndarray:
    """Read a column of yes/no outcomes as booleans, dropping missing values.

    Accepts booleans, 0 and 1, or any two numbers that are 0 and 1. Anything
    else is refused with a message saying how to make it binary, since
    guessing which of two labels counts as a success would be a silent
    choice the analysis depends on.

    Parameters
    ----------
    values : array_like
        One outcome per case.
    role : str
        Which argument this is, for error messages.

    Returns
    -------
    ndarray of bool
        One entry per non-missing case.
    """
    arr = np.asarray(values, dtype=object).ravel()
    arr = arr[_present(arr)]
    try:
        numbers = arr.astype(float)
    except (TypeError, ValueError) as err:
        raise ValueError(
            f"{role} should be yes/no outcomes — True/False or 1/0 — but it "
            f"holds labels such as {arr[0]!r}. Turn them into a yes/no column "
            "first, e.g. df.severity == 'severe injury'."
        ) from err
    if not np.isin(numbers, (0.0, 1.0)).all():
        raise ValueError(
            f"{role} should be yes/no outcomes — True/False or 1/0 — but it "
            "holds other numbers. For counts out of a total, pass the counts "
            "and the totals instead."
        )
    return numbers.astype(bool)


def crosstab(rows, columns, row_name=None, column_name=None, weights=None):
    """Count how often each pair of labels occurs, skipping missing ones.

    Parameters
    ----------
    rows, columns : array_like
        One label each per observation.
    row_name, column_name : str, optional
        Column names, for bare boolean labels.
    weights : array_like, optional
        One weight per observation; each cell then holds the sum of its
        weights rather than a count.

    Returns
    -------
    tuple
        ``(row_names, column_names, counts)``.
    """
    rows = np.asarray(rows, dtype=object).ravel()
    columns = np.asarray(columns, dtype=object).ravel()
    if rows.size != columns.size:
        raise ValueError(
            f"there are {columns.size} outcomes but {rows.size} group labels; "
            "they must line up one to one."
        )
    keep = _present(rows) & _present(columns)
    if weights is None:
        w = np.ones(rows.size)
    else:
        w = np.asarray(weights, dtype=float).ravel()
        keep &= np.isfinite(w)
    rows, columns, w = rows[keep], columns[keep], w[keep]
    row_levels, row_names = levels(rows, row_name)
    col_levels, col_names = levels(columns, column_name)
    counts = np.zeros((len(row_levels), len(col_levels)))
    row_index = {level: i for i, level in enumerate(row_levels)}
    col_index = {level: j for j, level in enumerate(col_levels)}
    for row, col, weight in zip(rows.tolist(), columns.tolist(), w.tolist()):
        counts[row_index[row], col_index[col]] += weight
    return row_names, col_names, counts


def binary_by(values, keys, name: str | None = None):
    """Count yes/no outcomes within each group.

    Parameters
    ----------
    values : array_like
        One yes/no outcome per case.
    keys : array_like
        One group label per case. Cases missing either are dropped.
    name : str, optional
        The label column's name, for bare boolean labels.

    Returns
    -------
    tuple
        ``(names, successes, n)``, groups in sorted order of their labels.
    """
    values = np.asarray(values, dtype=object).ravel()
    keys = np.asarray(keys, dtype=object).ravel()
    if values.size != keys.size:
        raise ValueError(
            f"there are {values.size} outcomes but {keys.size} group labels; "
            "they must line up one to one."
        )
    keep = _present(values) & _present(keys)
    outcomes = binary(values[keep])
    keys = keys[keep]
    found, names = levels(keys, name)
    successes = [int(outcomes[keys == level].sum()) for level in found]
    n = [int((keys == level).sum()) for level in found]
    return names, successes, n


def read_weights(weights, data, size: int):
    """Resolve ``weights=`` to an array of one weight per case, or ``None``.

    Parameters
    ----------
    weights : str, array_like, or None
        A column name in ``data``, or the weights themselves.
    data : data frame or None
        Where to look a column name up.
    size : int
        The number of cases the weights must line up with.

    Returns
    -------
    ndarray or None
        The weights as floats, missing ones as NaN, or ``None`` when no
        weights were given.
    """
    if weights is None:
        return None
    if isinstance(weights, str):
        values, _ = column(weights, data, "weights")
    else:
        values = weights
    w = np.asarray(values, dtype=float).ravel()
    if w.size != size:
        raise ValueError(
            f"there are {size} cases but {w.size} weights; pass one weight per case."
        )
    return w
