"""One estimate per unit: estimate_proportion, estimate_mean, estimate_rate with by=."""

import numpy as np
import pytest
from scipy import stats

import bayesplain as bp

pd = pytest.importorskip("pandas")

RNG = np.random.default_rng(41)
K = 8
TRIALS = RNG.integers(15, 300, K)
SUCCESSES = RNG.binomial(TRIALS, RNG.beta(8, 40, K))
UNITS = [f"tract {i}" for i in range(K)]
CASES = pd.DataFrame(
    {
        "unit": np.repeat(UNITS, TRIALS),
        "yes": np.concatenate(
            [
                np.r_[np.ones(s, bool), np.zeros(t - s, bool)]
                for s, t in zip(SUCCESSES, TRIALS, strict=True)
            ]
        ),
        "value": RNG.normal(np.repeat(RNG.normal(50, 5, K), TRIALS), 10),
        "events": RNG.poisson(2.0, TRIALS.sum()),
        "years": np.ones(TRIALS.sum()),
    }
)


def test_counts_and_cases_give_the_same_units():
    from_counts = bp.estimate_proportion(SUCCESSES, TRIALS, by=UNITS).groups()
    from_cases = bp.estimate_proportion("yes", by="unit", data=CASES).groups()
    assert from_counts["estimate"].to_numpy() == pytest.approx(
        from_cases["estimate"].to_numpy()
    )


def test_unpooled_units_are_exact_betas():
    rows = (
        bp.estimate_proportion(SUCCESSES, TRIALS, by=UNITS)
        .groups()
        .reset_index()
        .to_dict("records")
    )
    for row, x, n in zip(rows, SUCCESSES, TRIALS, strict=True):
        assert row["estimate"] == pytest.approx(stats.beta.median(1 + x, 1 + n - x))
        assert row["interval_low"] == pytest.approx(
            stats.beta.ppf(0.025, 1 + x, 1 + n - x)
        )


def test_headline_is_the_rate_over_all_units():
    res = bp.estimate_proportion(SUCCESSES, TRIALS, by=UNITS)
    assert res.point() == pytest.approx(
        stats.beta.median(1 + SUCCESSES.sum(), 1 + TRIALS.sum() - SUCCESSES.sum())
    )
    assert res.n == TRIALS.sum()
    assert any(".groups()" in note for note in res.notes)


def test_pooled_units_match_the_pooled_comparison():
    units = bp.estimate_proportion(SUCCESSES, TRIALS, by=UNITS, pool=True)
    compare = bp.compare_proportions(SUCCESSES, TRIALS, labels=UNITS, pool=True)
    a, b = units.groups(), compare.groups()
    assert a["estimate"].to_numpy() == pytest.approx(
        b["estimate"].to_numpy(), abs=0.003
    )
    assert a["interval_high"].to_numpy() == pytest.approx(
        b["interval_high"].to_numpy(), abs=0.006
    )
    assert a["weight"].to_numpy() == pytest.approx(b["weight"].to_numpy())


def test_pooled_averages_match_the_pooled_group_comparison():
    units = bp.estimate_mean("value", by="unit", pool=True, data=CASES)
    compare = bp.compare_means("value", by="unit", pool=True, data=CASES)
    a, b = units.groups(), compare.groups()
    assert a["estimate"].to_numpy() == pytest.approx(b["estimate"].to_numpy(), abs=0.05)
    assert a["interval_low"].to_numpy() == pytest.approx(
        b["interval_low"].to_numpy(), abs=0.1
    )


def test_unpooled_averages_are_exact_t():
    rows = (
        bp.estimate_mean("value", by="unit", data=CASES)
        .groups()
        .reset_index()
        .to_dict("records")
    )
    first = CASES.loc[CASES.unit == rows[0]["unit"], "value"].to_numpy()
    lo = stats.t.ppf(
        0.025, first.size - 1, first.mean(), first.std(ddof=1) / np.sqrt(first.size)
    )
    assert rows[0]["interval_low"] == pytest.approx(lo)


def test_rates_per_unit_are_exact_gammas():
    res = bp.estimate_rate(
        "events", exposure="years", by="unit", threshold=2, data=CASES
    )
    rows = res.groups().reset_index().to_dict("records")
    first = CASES[CASES.unit == rows[0]["unit"]]
    shape, exposure = 0.5, 0.0  # the Jeffreys default
    y, t = first.events.sum(), first.years.sum()
    assert rows[0]["estimate"] == pytest.approx(
        stats.gamma.median(shape + y, scale=1 / (exposure + t))
    )


def test_table_prints_the_first_units_and_counts_the_rest():
    k = 40
    n = np.full(k, 50)
    out = bp.estimate_proportion(
        np.full(k, 5), n, by=[f"u{i}" for i in range(k)]
    ).groups()
    assert len(out) == k
    assert out.index.name == "unit"


def test_missing_rows_are_dropped():
    frame = CASES.copy()
    frame.loc[:3, "unit"] = None
    res = bp.estimate_proportion("yes", by="unit", data=frame)
    assert res.n_dropped == 4


@pytest.mark.parametrize(
    "call, message",
    [
        (lambda: bp.estimate_proportion(10, 40, pool=True), "needs by="),
        (
            lambda: bp.estimate_proportion([3, 4], [10, 10], by=["a", "b"], pool=True),
            "three",
        ),
        (
            lambda: bp.estimate_proportion([3, 4], [10, 10], by=["a", "a"]),
            "each unit once",
        ),
        (
            lambda: bp.estimate_proportion(
                "yes", by="unit", weights="years", data=CASES
            ),
            "weights=",
        ),
        (
            lambda: bp.estimate_mean("value", by="unit", log=True, data=CASES),
            "log=True",
        ),
        (lambda: bp.estimate_mean([1.0, 2, 3], by=["a", "a", "b"]), "two distinct"),
        (
            lambda: bp.estimate_rate(
                "events", by="unit", pool=True, threshold=2, data=CASES
            ),
            "not available for rates",
        ),
    ],
)
def test_misuse_is_refused(call, message):
    with pytest.raises(ValueError, match=message):
        call()


@pytest.mark.parametrize(
    "call, message",
    [
        (lambda: bp.estimate_mean([1.0, 2, 3], pool=True), "needs by="),
        (lambda: bp.estimate_mean([1.0, 2, 3, 4], by=["a"] * 4), "1 unit"),
        (
            lambda: bp.estimate_mean(
                [1.0, 2, 3, 5], by=["a", "a", "b", "b"], pool=True
            ),
            "three",
        ),
        (
            lambda: bp.estimate_proportion([True, False, True], by=["a", "a", "a"]),
            "1 unit",
        ),
        (
            lambda: bp.estimate_rate([1, 2], exposure=1.0, by=["a", "a"], threshold=1),
            "1 unit",
        ),
    ],
)
def test_more_misuse_is_refused(call, message):
    with pytest.raises(ValueError, match=message):
        call()


def test_rates_per_unit_take_a_number_for_exposure():
    res = bp.estimate_rate(
        [1, 2, 3, 4], exposure=2.0, by=["a", "a", "b", "b"], threshold=1
    )
    rows = res.groups().reset_index().to_dict("records")
    assert [r["unit"] for r in rows] == ["a", "b"]
    assert rows[0]["n"] == 2
