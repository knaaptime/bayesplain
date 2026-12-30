"""Survey weights: Kish's effective sample size in every weighted analysis."""

import numpy as np
import pytest

import bayesplain as bp
from bayesplain.core import weights as W

pd = pytest.importorskip("pandas")

RNG = np.random.default_rng(11)
N = 300
FRAME = pd.DataFrame(
    {
        "yes": RNG.random(N) < 0.35,
        "value": RNG.normal(30, 8, N),
        "after": RNG.normal(31, 8, N),
        "g2": RNG.choice(["a", "b"], N),
        "g3": RNG.choice(["a", "b", "c"], N),
        "kind": RNG.choice(["x", "y", "z"], N),
        "w": RNG.uniform(0.5, 3.0, N),
        "one": np.ones(N),
    }
)

# Each weighted call, written once so the same call runs with real weights,
# with equal weights, and with none.
CALLS = {
    "estimate_proportion": lambda w: bp.estimate_proportion(
        "yes", weights=w, data=FRAME, threshold=0.3
    ),
    "compare_proportions": lambda w: bp.compare_proportions(
        "yes", by="g2", weights=w, data=FRAME
    ),
    "several_proportions": lambda w: bp.compare_proportions(
        "yes", by="g3", weights=w, data=FRAME
    ),
    "estimate_mean": lambda w: bp.estimate_mean(
        "value", weights=w, data=FRAME, threshold=29
    ),
    "compare_means": lambda w: bp.compare_means(
        "value", by="g2", weights=w, data=FRAME
    ),
    "paired_means": lambda w: bp.compare_means(
        "value", "after", paired=True, weights=w, data=FRAME
    ),
    "compare_groups": lambda w: bp.compare_groups(
        "value", by="g3", weights=w, data=FRAME
    ),
    "compare_shares": lambda w: bp.compare_shares(
        "kind", by="g2", weights=w, data=FRAME
    ),
    "estimate_shares": lambda w: bp.estimate_shares("kind", weights=w, data=FRAME),
}


@pytest.mark.parametrize("name", list(CALLS))
def test_equal_weights_change_nothing_bayesian(name):
    call = CALLS[name]
    equal, plain = call("one"), call(None)
    # Equal weights reach the posterior as share x effective size, which can
    # land a rounding error away from the whole count.
    assert equal.interval() == pytest.approx(plain.interval(), rel=1e-6, abs=1e-9)
    assert equal.point() == pytest.approx(plain.point(), rel=1e-6, abs=1e-9)
    if plain.log_bf10 is not None:
        assert equal.log_bf10 == pytest.approx(plain.log_bf10, rel=1e-6, abs=1e-9)
    assert equal.n_effective == pytest.approx(plain.n)


@pytest.mark.parametrize("name", list(CALLS))
def test_weights_are_reported(name):
    res = CALLS[name]("w")
    assert res.n == N
    assert res.n_effective < N
    assert res.to_dict()["n_effective"] == res.n_effective
    info = res.summary().to_frame().attrs["info"]
    assert info["Effective n"] == f"{res.n_effective:,.1f}"
    assert any(note.startswith("weighted:") for note in res.notes)
    assert "effective sample size" in res.frequentist.test


@pytest.mark.parametrize("name", list(CALLS))
def test_weighted_sensitivity_refits(name):
    res = CALLS[name]("w")
    if res._refit is not None and res.prior_ladder:
        rows = res.sensitivity().reset_index().to_dict("records")
        assert rows[0]["interval_low"] == pytest.approx(res.interval()[0], rel=1e-6)


def test_effective_n_is_kish():
    w = FRAME["w"].to_numpy()
    res = bp.estimate_mean("value", weights="w", data=FRAME)
    assert res.n_effective == pytest.approx(w.sum() ** 2 / (w**2).sum())


def test_weighted_estimates_are_the_weighted_statistics():
    w = FRAME["w"].to_numpy()
    y = FRAME["yes"].to_numpy()
    share = (w * y).sum() / w.sum()
    res = bp.estimate_proportion("yes", weights="w", data=FRAME, prior=(1e-6, 1e-6))
    assert res.posterior.mean() == pytest.approx(share, rel=1e-4)
    x = FRAME["value"].to_numpy()
    res = bp.estimate_mean("value", weights="w", data=FRAME)
    assert res.point() == pytest.approx((w * x).sum() / w.sum())


def test_equal_weights_reproduce_the_t_tests():
    a = bp.compare_means("value", by="g2", weights="one", data=FRAME).frequentist
    b = bp.compare_means("value", by="g2", data=FRAME).frequentist
    assert (a.statistic, a.pvalue) == pytest.approx((b.statistic, b.pvalue))


def test_weights_that_vary_widen_the_interval():
    plain = bp.estimate_mean("value", data=FRAME)
    weighted = bp.estimate_mean("value", weights="w", data=FRAME)
    lo, hi = weighted.interval()
    lo0, hi0 = plain.interval()
    ratio = (hi - lo) / (hi0 - lo0)
    sd_ratio = np.std(FRAME.value, ddof=1)
    assert ratio > 1.0 or sd_ratio == 0  # the weighted spread differs a little


def test_missing_weights_are_dropped_and_counted():
    frame = FRAME.copy()
    frame.loc[:4, "w"] = np.nan
    res = bp.estimate_mean("value", weights="w", data=frame)
    assert (res.n, res.n_dropped) == (N - 5, 5)
    with pytest.raises(ValueError, match="nan_policy='raise'"):
        bp.estimate_mean("value", weights="w", data=frame, nan_policy="raise")


@pytest.mark.parametrize(
    "call, message",
    [
        (
            lambda: bp.estimate_proportion(10, 40, weights=[1] * 40),
            "one outcome per case",
        ),
        (lambda: bp.compare_proportions([3, 5], [10, 12], weights=[1, 1]), "by="),
        (
            lambda: bp.compare_means([1.0, 2, 3], [2.0, 3, 4], weights=[1, 1, 1]),
            "x_weights",
        ),
        (
            lambda: bp.estimate_shares([10, 12, 9], weights=[1, 1, 1]),
            "one label per case",
        ),
        (lambda: bp.estimate_mean([1.0, 2, 3], weights=[1, 1]), "one weight per case"),
        (lambda: bp.estimate_mean([1.0, 2, 3], weights=[1, -1, 1]), "negative"),
        (
            lambda: bp.compare_shares(
                "kind", by="g2", weights="w", data=FRAME, scheme="hypergeometric"
            ),
            "hypergeometric",
        ),
    ],
)
def test_bad_weights_are_refused(call, message):
    with pytest.raises(ValueError, match=message):
        call()


def test_core_formulas():
    assert W.effective_n([2, 2, 2]) == pytest.approx(3.0)
    n, mean, sd = W.weighted_mean_sd([1.0, 2, 3, 4], [1, 1, 1, 1])
    assert (n, mean) == (4.0, 2.5)
    assert sd == pytest.approx(np.std([1, 2, 3, 4], ddof=1))
    with pytest.raises(ValueError, match="sum to zero"):
        W.effective_n([0, 0])
    with pytest.raises(ValueError, match="less than two"):
        W.weighted_mean_sd([1.0, 2], [1, 0])


def test_weighted_intervals_cover_the_population():
    # A population sampled with unequal probabilities unrelated to the
    # outcome, the case Kish's approximation is built for. 95% intervals for
    # the share and the mean should cover the truth close to 95% of the time.
    rng = np.random.default_rng(2027)
    reps, n = 400, 250
    hits_share = hits_mean = 0
    for _ in range(reps):
        w = rng.lognormal(0.0, 0.7, n)
        y = rng.random(n) < 0.3
        x = rng.normal(50, 10, n)
        lo, hi = bp.estimate_proportion(y, weights=w, n_draws=2000).interval()
        hits_share += lo <= 0.3 <= hi
        lo, hi = bp.estimate_mean(x, weights=w, n_draws=2000).interval()
        hits_mean += lo <= 50 <= hi
    assert 0.92 <= hits_share / reps <= 0.98
    assert 0.92 <= hits_mean / reps <= 0.98


def test_forecast_research_summary_and_html():
    forecast = bp.estimate_mean([31.0, 28, 35, 30, 33, 29, 34]).predict()
    text = forecast.summary().text
    assert "textbook" in text and "Read:" not in text
    assert "<caption" in forecast._repr_html_()
    bp.set_style("teaching")
    try:
        assert forecast._repr_html_() is None
    finally:
        bp.set_style("research")


def test_core_weight_checks():
    with pytest.raises(ValueError, match="no weights"):
        W.validate_weights([])
    with pytest.raises(ValueError, match="finite"):
        W.validate_weights([1.0, np.nan])
    with pytest.raises(ValueError, match="outcomes but"):
        W.weighted_share([True, False], [1.0])
    with pytest.raises(ValueError, match="values but"):
        W.weighted_mean_sd([1.0, 2.0], [1.0])


def test_groups_from_three_aligned_arrays():
    x, g, w = FRAME["value"].to_numpy(), FRAME["g3"].to_numpy(), FRAME["w"].to_numpy()
    res = bp.compare_groups(x, by=g, weights=w)
    framed = bp.compare_groups("value", by="g3", weights="w", data=FRAME)
    assert res.n_effective == pytest.approx(framed.n_effective)
    with pytest.raises(ValueError, match="one row per case"):
        bp.compare_groups(
            {"a": [1.0, 2], "b": [2.0, 3], "c": [3.0, 4]}, weights=[1] * 6
        )


def test_weighted_categories_follow_labels():
    res = bp.estimate_shares("kind", weights="w", data=FRAME, labels=["z", "y", "x"])
    assert list(res.shares_table) == ["z", "y", "x"]
    with pytest.raises(ValueError, match="not in labels"):
        bp.estimate_shares("kind", weights="w", data=FRAME, labels=["x", "y"])
