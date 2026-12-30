"""Do the 95% intervals contain the truth 95% of the time?

Every other test checks a formula against a reference value. These check the
property a reader relies on: simulate data from a known truth, run the
analysis, and count how often the reported interval covers that truth. A
formula can match its reference to six digits and still produce intervals
that are far too narrow, which is how 0.2.0's partial pooling reported 40
events in 400 trials as 9.98% to 10.02%.

Where the analysis uses a proper prior, the truth is drawn from that prior,
and coverage is then exactly 95% on average for any correct posterior. Where
the prior is flat, the truth is fixed, and coverage is the frequentist
property of the interval. Each case runs a few hundred replications, so its
coverage carries a binomial standard error of about 1.3 points; the bands
below allow for that and for the small, measured approximations named beside
each case.
"""

import numpy as np
import pytest

import bayesplain as bp

pytestmark = pytest.mark.coverage

DRAWS = 2000
LEVEL = 0.95


def covered(interval, truth) -> bool:
    lo, hi = interval
    return bool(lo <= truth <= hi)


def coverage(replicate, reps: int, seed: int) -> float:
    """Run ``replicate(rng)`` ``reps`` times; each returns hits and trials."""
    rng = np.random.default_rng(seed)
    hits = trials = 0
    for _ in range(reps):
        h, t = replicate(rng)
        hits, trials = hits + h, trials + t
    return hits / trials


def check(rate, low=0.92, high=0.98):
    assert low <= rate <= high, f"coverage {rate:.3f} outside [{low}, {high}]"


# ---------------------------------------------------------------------------
# Proportions and rates
# ---------------------------------------------------------------------------


def test_proportion():
    def one(rng):
        theta = rng.uniform()
        res = bp.estimate_proportion(int(rng.binomial(40, theta)), 40, n_draws=DRAWS)
        return covered(res.interval(LEVEL), theta), 1

    check(coverage(one, 400, 1))


def test_compare_proportions_two_groups():
    def one(rng):
        p = rng.uniform(size=2)
        x = rng.binomial(60, p)
        res = bp.compare_proportions(x, [60, 60], n_draws=DRAWS, seed=None)
        return covered(res.interval(LEVEL), p[1] - p[0]), 1

    check(coverage(one, 400, 2))


def test_compare_proportions_several_unpooled():
    def one(rng):
        p = rng.uniform(size=5)
        res = bp.compare_proportions(
            rng.binomial(50, p), [50] * 5, n_draws=DRAWS, seed=None
        )
        hits = sum(
            covered(np.quantile(res.group_draws[g], [0.025, 0.975]), p[i])
            for i, g in enumerate(res.group_names)
        )
        return hits, 5

    check(coverage(one, 200, 3))


@pytest.mark.parametrize("spread", [0.1, 0.5])
def test_compare_proportions_pooled(spread):
    # Groups whose log odds vary around a typical rate of 15%. The pooled
    # model integrates over that spread on a grid; measured coverage across
    # three to twenty groups and rates from 0.3% to 50% is 93-99%.
    def one(rng):
        p = 1 / (1 + np.exp(-(np.log(0.15 / 0.85) + rng.normal(0, spread, 8))))
        res = bp.compare_proportions(
            rng.binomial(80, p), [80] * 8, pool=True, n_draws=DRAWS, seed=None
        )
        hits = sum(
            covered(np.quantile(res.group_draws[g], [0.025, 0.975]), p[i])
            for i, g in enumerate(res.group_names)
        )
        return hits, 8

    check(coverage(one, 150, 4), high=0.995)


def test_rate():
    # Fixed truth under the improper Jeffreys prior: frequentist coverage.
    def one(rng):
        res = bp.estimate_rate(
            int(rng.poisson(3.0 * 10)), exposure=10, threshold=3.0, n_draws=DRAWS
        )
        return covered(res.interval(LEVEL), 3.0), 1

    check(coverage(one, 400, 5))


def test_compare_rates():
    def one(rng):
        events = rng.poisson([2.0 * 8, 3.0 * 6])
        res = bp.compare_rates(events, exposure=[8, 6], n_draws=DRAWS, seed=None)
        return covered(res.interval(LEVEL), 1.5), 1

    check(coverage(one, 400, 6))


# ---------------------------------------------------------------------------
# Tables and categories
# ---------------------------------------------------------------------------


def test_contingency_log_odds_ratio():
    # A flat Dirichlet prior over four cells, with the truth drawn from it.
    def one(rng):
        p = rng.dirichlet(np.ones(4))
        table = rng.multinomial(200, p).reshape(2, 2)
        if (table == 0).any():
            return 0, 0
        res = bp.compare_shares(table, n_draws=DRAWS, seed=None)
        truth = np.log(p[0] * p[3] / (p[1] * p[2]))
        return covered(res.interval(LEVEL), truth), 1

    check(coverage(one, 400, 7))


def _checkerboard(rows, cols, strength):
    p = np.full((rows, cols), 1 / (rows * cols))
    signs = np.array([1, -1] * 5)
    pattern = np.outer(signs[:rows] - signs[:rows].mean(), signs[:cols])
    return p * (1 + strength * pattern / np.abs(pattern).max())


@pytest.mark.parametrize(
    ("shape", "n", "strength"), [((4, 5), 300, 0.35), ((3, 3), 400, 0.3)]
)
def test_contingency_cramers_v(shape, n, strength):
    # Measured coverage when an association exists is 92-99% across the
    # tables tried. Under exact independence V is 0, on the boundary, where
    # no interval of a positive quantity can cover it; the next test checks
    # that case instead.
    p = _checkerboard(*shape, strength)
    truth = float(bp.core.dirichlet_multinomial.cramers_v(p))

    def one(rng):
        table = rng.multinomial(n, p.ravel()).reshape(shape)
        res = bp.compare_shares(table, n_draws=DRAWS, seed=None)
        return covered(res.interval(LEVEL, method="eti"), truth), 1

    check(coverage(one, 250, 8), low=0.90, high=0.995)


def test_contingency_does_not_find_association_in_noise():
    # The 0.2.0 defect: a 4x5 table of 150 independent observations reported
    # P(V > 0.1) above 0.95 every time.
    def one(rng):
        table = rng.multinomial(150, np.full(20, 1 / 20)).reshape(4, 5)
        res = bp.compare_shares(table, n_draws=DRAWS, seed=None)
        return int(res.probability(">", 0.1) > 0.95), 1

    assert coverage(one, 200, 9) < 0.03


def test_categories_shares_and_effect_size():
    # Shares drawn around even ones. Measured coverage is 94-98% for both
    # the shares and Cohen's w.
    def one(rng):
        expected = np.full(6, 1 / 6)
        p = rng.dirichlet(50 * expected)
        res = bp.estimate_shares(rng.multinomial(150, p), n_draws=DRAWS, seed=None)
        w = float(bp.core.dirichlet_multinomial.cohens_w(p, expected)[0])
        hits = covered(res.interval(LEVEL, method="eti"), w)
        for i, row in enumerate(res.shares_table.values()):
            hits += covered((row["interval_low"], row["interval_high"]), p[i])
        return hits, 7

    check(coverage(one, 200, 10))


# ---------------------------------------------------------------------------
# Averages
# ---------------------------------------------------------------------------


def test_mean_reference_prior():
    def one(rng):
        res = bp.estimate_mean(rng.normal(5, 2, 12), n_draws=DRAWS)
        return covered(res.interval(LEVEL), 5.0), 1

    check(coverage(one, 400, 11))


def test_mean_informed_prior():
    # The truth drawn from the prior on the average.
    def one(rng):
        mu = rng.normal(3, 1)
        res = bp.estimate_mean(
            rng.normal(mu, 2, 8), prior=(3, 1), n_draws=DRAWS, seed=None
        )
        return covered(res.interval(LEVEL), mu), 1

    check(coverage(one, 400, 12))


@pytest.mark.parametrize(
    "options", [{}, {"equal_var": True}, {"paired": True}, {"log": True}]
)
def test_compare_means(options):
    def one(rng):
        if options.get("paired"):
            base = rng.normal(50, 10, 15)
            x, y = base + rng.normal(0, 2, 15), base + 1.5 + rng.normal(0, 2, 15)
            truth = 1.5
        elif options.get("log"):
            x, y = rng.lognormal(3, 0.5, 20), rng.lognormal(3.2, 0.7, 25)
            truth = np.exp(0.2)
        else:
            sd = 1.0 if options.get("equal_var") else 2.5
            x, y = rng.normal(0, 1, 12), rng.normal(1, sd, 18)
            truth = 1.0
        res = bp.compare_means(x, y, n_draws=DRAWS, seed=None, **options)
        return covered(res.interval(LEVEL), truth), 1

    check(coverage(one, 400, 13), high=0.985)


def test_compare_means_informed_prior():
    def one(rng):
        delta = rng.normal(0, 0.5)
        x, y = rng.normal(0, 1, 10), rng.normal(delta, 1.5, 10)
        res = bp.compare_means(x, y, prior=(0, 0.5), n_draws=DRAWS, seed=None)
        return covered(res.interval(LEVEL), delta), 1

    check(coverage(one, 150, 14), low=0.9, high=0.99)


@pytest.mark.parametrize("pool", [False, True])
def test_compare_groups(pool):
    # Group averages spread around zero with sd 0.4, ten observations each.
    # Pooled coverage measured at 93-97%, with the small-sample correction
    # to each group's standard error.
    def one(rng):
        mu = rng.normal(0, 0.4, 6)
        data = {f"g{i}": rng.normal(m, 1, 10) for i, m in enumerate(mu)}
        res = bp.compare_means(data, pool=pool, n_draws=DRAWS, seed=None)
        hits = sum(
            covered(np.quantile(res.group_draws[g], [0.025, 0.975]), mu[i])
            for i, g in enumerate(res.group_names)
        )
        return hits, 6

    check(coverage(one, 200, 15))


def test_pooled_pairs_rarely_separate_identical_groups():
    # The claim the pairwise note makes. Unpooled, one of the fifteen
    # intervals among six identical groups excludes zero about a third of
    # the time; pooled, about one time in twenty-five.
    def one(rng):
        data = {f"g{i}": rng.normal(0, 1, 30) for i in range(6)}
        res = bp.compare_means(data, pool=True, n_draws=DRAWS, seed=None)
        names = res.group_names
        for i in range(6):
            for j in range(i + 1, 6):
                diff = res.group_draws[names[i]] - res.group_draws[names[j]]
                lo, hi = np.quantile(diff, [0.025, 0.975])
                if lo > 0 or hi < 0:
                    return 1, 1
        return 0, 1

    assert coverage(one, 200, 16) < 0.08


# ---------------------------------------------------------------------------
# Relationships
# ---------------------------------------------------------------------------


def test_correlation():
    # The truth drawn from the flat prior on (-1, 1).
    def one(rng):
        rho = rng.uniform(-1, 1)
        xy = rng.multivariate_normal([0, 0], [[1, rho], [rho, 1]], size=30)
        res = bp.estimate_correlation(xy[:, 0], xy[:, 1], n_draws=DRAWS, seed=None)
        return covered(res.interval(LEVEL), rho), 1

    check(coverage(one, 300, 17))


@pytest.mark.parametrize("informed", [False, True])
def test_regression(informed):
    def one(rng):
        slope = rng.normal(2, 0.5) if informed else 2.0
        x = rng.uniform(0, 10, 15)
        y = 1 + slope * x + rng.normal(0, 4, 15)
        prior = (2, 0.5) if informed else "reference"
        res = bp.estimate_regression(y, x, prior=prior, n_draws=DRAWS, seed=None)
        return covered(res.interval(LEVEL), slope), 1

    check(coverage(one, 400, 18))


@pytest.mark.parametrize("pool", [False, True])
def test_compare_estimates(pool):
    # Published estimates scattered around true values with known standard
    # errors, reported as 90% margins of error.
    def one(rng):
        truth = rng.normal(50_000, 3_000, 5)
        se = rng.uniform(1_000, 4_000, 5)
        est = rng.normal(truth, se)
        res = bp.compare_estimates(
            est, moe=1.6448536 * se, pool=pool, n_draws=DRAWS, seed=None
        )
        hits = sum(
            covered(np.quantile(res.group_draws[g], [0.025, 0.975]), truth[i])
            for i, g in enumerate(res.group_names)
        )
        return hits, 5

    check(coverage(one, 200, 19))
