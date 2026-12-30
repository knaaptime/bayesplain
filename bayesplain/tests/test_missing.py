"""Missing values: how many each analysis used, how many it dropped, and
nan_policy='raise' for anyone who would rather be told."""

import numpy as np
import pytest

import bayesplain as bp

pd = pytest.importorskip("pandas")

NAN = np.nan

FRAME = pd.DataFrame(
    {
        "y": [3.0, 4, NAN, 6, 2, 5, 7, 4, 3, 6],
        "x": [1.0, 2, 3, NAN, 5, 6, 7, 8, 9, 10],
        "t": [1.0, 1, 1, 1, NAN, 1, 1, 1, 1, 1],
        "g2": ["a", "b", "a", "b", None, "a", "b", "a", "b", "a"],
        "g3": ["a", "b", "c", "a", "b", None, "c", "a", "b", "c"],
        "yes": [True, False, None, True, True, False, True, NAN, False, True],
        "est": [10.0, 12, NAN, 15, 11, 13, 12, 14, 9, 10],
        "moe": [1.0, 1, 1, NAN, 1, 1, 1, 1, 1, 1],
    }
)

# Each case: the call with its missing values, how many cases it should use,
# and how many it should drop.
CASES = {
    "estimate_proportion": (
        lambda **k: bp.estimate_proportion("yes", data=FRAME, **k),
        8,
        2,
    ),
    "compare_proportions": (
        lambda **k: bp.compare_proportions("yes", by="g2", data=FRAME, **k),
        7,
        3,
    ),
    "estimate_mean": (lambda **k: bp.estimate_mean("y", data=FRAME, **k), 9, 1),
    "compare_means": (
        lambda **k: bp.compare_means("y", by="g2", data=FRAME, **k),
        8,
        2,
    ),
    "compare_means_paired": (
        lambda **k: bp.compare_means("y", "x", paired=True, data=FRAME, **k),
        8,
        2,
    ),
    "estimate_rate": (
        lambda **k: bp.estimate_rate("y", exposure="t", threshold=4, data=FRAME, **k),
        8,
        2,
    ),
    "compare_rates": (
        lambda **k: bp.compare_rates("y", exposure="t", by="g2", data=FRAME, **k),
        8,
        2,
    ),
    "compare_shares": (
        lambda **k: bp.compare_shares("g3", by="g2", data=FRAME, **k),
        8,
        2,
    ),
    "estimate_shares": (lambda **k: bp.estimate_shares("g3", data=FRAME, **k), 9, 1),
    "estimate_correlation": (
        lambda **k: bp.estimate_correlation("x", "y", data=FRAME, **k),
        8,
        2,
    ),
    "estimate_regression": (
        lambda **k: bp.estimate_regression("y", "x", data=FRAME, **k),
        8,
        2,
    ),
    "compare_groups": (
        lambda **k: bp.compare_groups("y", by="g3", data=FRAME, **k),
        8,
        2,
    ),
}


@pytest.mark.parametrize("name", list(CASES))
def test_result_counts_what_it_used_and_dropped(name):
    call, n, dropped = CASES[name]
    res = call()
    assert (res.n, res.n_dropped) == (n, dropped)
    out = res.to_dict()
    assert (out["n"], out["n_dropped"]) == (n, dropped)
    info = res.summary().to_frame().attrs["info"]
    assert info["Observations"] == f"{n:,}"
    assert info.get("Dropped", "0") == f"{dropped:,}"


@pytest.mark.parametrize("name", list(CASES))
def test_raise_refuses_missing_values(name):
    call, _, _ = CASES[name]
    with pytest.raises(ValueError, match="nan_policy='raise'"):
        call(nan_policy="raise")


@pytest.mark.parametrize("name", list(CASES))
def test_unknown_policy_is_refused(name):
    call, _, _ = CASES[name]
    with pytest.raises(ValueError, match="nan_policy must be"):
        call(nan_policy="drop")


def test_estimates_report_rows_dropped():
    res = bp.compare_estimates("est", moe="moe", data=FRAME)
    assert res.n is None and res.n_dropped == 2
    assert any("rows missing an estimate or a margin" in note for note in res.notes)
    with pytest.raises(ValueError, match="nan_policy='raise'"):
        bp.compare_estimates("est", moe="moe", data=FRAME, nan_policy="raise")


def test_complete_data_raise_runs():
    res = bp.estimate_mean([1.0, 2, 3, 4], nan_policy="raise")
    assert (res.n, res.n_dropped) == (4, 0)
    assert "dropped" not in res.summary().text


def test_counts_with_no_cases_are_none():
    assert bp.estimate_rate(14, exposure=4, threshold=2.0).n is None
    assert bp.compare_rates([31, 9], [4, 2]).n is None
    assert bp.compare_proportions([34, 51], [220, 240]).n == 460


def test_one_missing_value_reads_in_the_singular():
    with pytest.raises(ValueError, match="1 missing value found"):
        bp.estimate_mean([1.0, NAN, 3], nan_policy="raise")


def test_report_states_the_sample():
    text = " ".join(bp.estimate_mean("y", data=FRAME).report().text.split())
    assert "9 observations" in text
    assert "1 case with a missing value was dropped" in text


def test_options_are_keyword_only():
    with pytest.raises(TypeError):
        bp.estimate_proportion(34, 220, "skeptical")
    with pytest.raises(TypeError):
        bp.compare_means([1.0, 2, 3], [2.0, 3, 4], "reference")


def test_several_groups_note_what_was_dropped():
    res = bp.compare_proportions("yes", by="g3", data=FRAME)
    assert res.n_dropped == 3
    assert any("dropped" in note for note in res.notes)


def test_rate_threshold_must_be_positive():
    with pytest.raises(ValueError, match="threshold must be a positive rate"):
        bp.estimate_rate(14, exposure=4, threshold=-1)
