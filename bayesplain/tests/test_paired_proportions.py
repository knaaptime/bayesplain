"""compare_proportions(paired=True): two yes/no measurements on the same cases."""

import numpy as np
import pytest
from scipy import integrate, special, stats

import bayesplain as bp
from bayesplain.core.two_rates import log_bayes_factor_paired

pd = pytest.importorskip("pandas")

RNG = np.random.default_rng(31)
BEFORE = RNG.random(400) < 0.30
AFTER = np.where(BEFORE, RNG.random(400) < 0.85, RNG.random(400) < 0.12)
FRAME = pd.DataFrame({"owner_2020": BEFORE, "owner_2024": AFTER})
N10 = int((BEFORE & ~AFTER).sum())
N01 = int((~BEFORE & AFTER).sum())


@pytest.fixture(scope="module")
def res():
    return bp.compare_proportions("owner_2020", "owner_2024", paired=True, data=FRAME)


def test_twin_is_mcnemar(res):
    assert res.frequentist.pvalue == pytest.approx(
        stats.binomtest(N01, N10 + N01, 0.5).pvalue
    )
    assert res.frequentist.statistic == pytest.approx((N01 - N10) ** 2 / (N01 + N10))
    assert res.frequentist.estimate == pytest.approx(AFTER.mean() - BEFORE.mean())


def test_posterior_centers_on_the_paired_difference(res):
    assert res.point() == pytest.approx(AFTER.mean() - BEFORE.mean(), abs=0.003)
    lo, hi = res.interval()
    flo, fhi = res.frequentist.interval
    assert lo == pytest.approx(flo, abs=0.005) and hi == pytest.approx(fhi, abs=0.005)


def test_labels_counts_and_direction(res):
    assert "owner_2024 − owner_2020" in res.quantity
    assert (res.n, res.n_dropped) == (400, 0)
    assert res.higher_label == "owner_2024"
    assert res.log_bf10 == pytest.approx(log_bayes_factor_paired(N10, N01))


def test_sensitivity_and_effects_run(res):
    assert len(res.sensitivity().reset_index().to_dict("records")) == 4
    names = [
        row["effect"] for row in res.effect_size().reset_index().to_dict("records")
    ]
    assert "ratio of rates" in names


def test_pairs_with_a_missing_answer_are_dropped():
    frame = FRAME.astype(object)
    frame.loc[:2, "owner_2024"] = None
    out = bp.compare_proportions("owner_2020", "owner_2024", paired=True, data=frame)
    assert (out.n, out.n_dropped) == (397, 3)
    with pytest.raises(ValueError, match="nan_policy='raise'"):
        bp.compare_proportions(
            "owner_2020", "owner_2024", paired=True, data=frame, nan_policy="raise"
        )


@pytest.mark.parametrize(
    "kwargs",
    [{"pool": True}, {"weights": "owner_2020"}, {"estimand": "odds_ratio"}],
)
def test_options_that_do_not_apply_are_refused(kwargs):
    with pytest.raises(ValueError, match="paired=True"):
        bp.compare_proportions(
            "owner_2020", "owner_2024", paired=True, data=FRAME, **kwargs
        )


def test_few_changes_get_a_note():
    a = np.array([True] * 20 + [False] * 20)
    b = a.copy()
    b[:3] = False
    out = bp.compare_proportions(a, b, paired=True)
    assert any("changed between the two measurements" in n for n in out.notes)


@pytest.mark.parametrize(
    "n10, n01, scale", [(5, 5, 1.0), (3, 12, 1.0), (40, 90, 0.5), (0, 7, 2.0)]
)
def test_bayes_factor_matches_adaptive_quadrature(n10, n01, scale):
    d = n10 + n01

    def integrand(psi):
        return stats.binom.pmf(n01, d, special.expit(psi)) * stats.norm.pdf(
            psi, 0, scale
        )

    m1 = integrate.quad(integrand, -30, 30, limit=500)[0]
    m0 = stats.binom.pmf(n01, d, 0.5)
    assert log_bayes_factor_paired(n10, n01, scale) == pytest.approx(
        np.log(m1 / m0), abs=1e-8
    )


def test_no_change_says_nothing():
    assert log_bayes_factor_paired(0, 0) == 0.0


def test_paired_intervals_cover_the_truth():
    rng = np.random.default_rng(99)
    reps, n, hits = 400, 200, 0
    p_before, keep_yes, become_yes = 0.3, 0.85, 0.12
    truth = (1 - p_before) * become_yes - p_before * (1 - keep_yes)
    for _ in range(reps):
        before = rng.random(n) < p_before
        after = np.where(before, rng.random(n) < keep_yes, rng.random(n) < become_yes)
        lo, hi = bp.compare_proportions(
            before, after, paired=True, n_draws=4000
        ).interval()
        hits += lo <= truth <= hi
    assert 0.92 <= hits / reps <= 0.98


def test_pairs_with_nothing_in_common_are_refused():
    with pytest.raises(ValueError, match="no case has both"):
        bp.compare_proportions([True, None], [None, False], paired=True)
    with pytest.raises(ValueError, match="exactly two names"):
        bp.compare_proportions(
            [True, False, True],
            [True, True, False],
            paired=True,
            labels=["a", "b", "c"],
        )


@pytest.mark.parametrize(
    "args, message", [((-1, 3), "negative"), ((1, 3, 0.0), "positive")]
)
def test_paired_bayes_factor_refuses_bad_input(args, message):
    with pytest.raises(ValueError, match=message):
        log_bayes_factor_paired(*args)
