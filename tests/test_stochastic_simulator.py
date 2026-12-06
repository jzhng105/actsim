"""Statistical and reproducibility tests for StochasticSimulator.

Tolerances are expressed in Monte Carlo standard errors (4 SE), so a correct
implementation fails by chance far less than once in 10,000 runs; seeds are
fixed, so in practice the suite is deterministic.
"""
import numpy as np
import pytest
from scipy import stats
from statsmodels.distributions.copula.api import (
    ClaytonCopula, FrankCopula, GumbelCopula)

from actsim.core.actsimulator import StochasticSimulator

LAM, MU, SIGMA = 10.0, 0.0, 0.5
EX = np.exp(MU + SIGMA ** 2 / 2)
EX2 = np.exp(2 * MU + 2 * SIGMA ** 2)

DEPENDENCE_CASES = [
    {},
    {"correlation": 0.6},
    {"correlation": -0.4, "copula_type": "gaussian"},
    {"copula_type": "frank", "theta": 5.0},
    {"copula_type": "gumbel", "theta": 2.0},
    {"copula_type": "clayton", "theta": 2.0},
]


def make_sim(n=20_000, seed=1234, keep_all=True, **kw):
    return StochasticSimulator("poisson", (LAM,), "lognormal", (MU, SIGMA),
                               n, keep_all, seed, **kw)


# --------------------------------------------------------------------------- #
#  Reproducibility                                                             #
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("kw", DEPENDENCE_CASES)
def test_same_seed_is_reproducible(kw):
    a = make_sim(n=2_000, **kw)
    b = make_sim(n=2_000, **kw)
    np.testing.assert_array_equal(a.gen_agg_simulations(), b.gen_agg_simulations())
    assert a.all_simulations.equals(b.all_simulations)


def test_different_seeds_differ():
    a = make_sim(n=2_000, seed=1).gen_agg_simulations()
    b = make_sim(n=2_000, seed=2).gen_agg_simulations()
    assert not np.array_equal(a, b)


@pytest.mark.parametrize("kw", DEPENDENCE_CASES)
def test_global_numpy_state_is_not_used(kw):
    np.random.seed(0)
    before = np.random.get_state()[1].copy()
    make_sim(n=500, **kw).gen_agg_simulations()
    np.testing.assert_array_equal(before, np.random.get_state()[1])


def test_multivariate_is_reproducible(tmp_path):
    corr = tmp_path / "corr.csv"
    corr.write_text("m,A,B\nA,1,0.5\nB,0.5,1\n")
    dists = tmp_path / "dists.json"
    dists.write_text('[{"dist_name":"A","dist_type":"gamma","dist_param":[2,1]},'
                     '{"dist_name":"B","dist_type":"lognormal","dist_param":[0,1]}]')
    runs = [make_sim(n=1_000).gen_multivariate_corr_simulations(corr, dists, True)
            for _ in range(2)]
    np.testing.assert_array_equal(*runs)


# --------------------------------------------------------------------------- #
#  Independent compound Poisson: exact moments                                #
# --------------------------------------------------------------------------- #

def test_independent_aggregate_moments():
    n = 100_000
    s = np.asarray(make_sim(n=n, keep_all=False).gen_agg_simulations())
    mean, var = LAM * EX, LAM * EX2          # compound Poisson: Var(S) = lambda E[X^2]
    assert abs(s.mean() - mean) < 4 * np.sqrt(var / n)
    assert abs(s.var() / var - 1) < 0.03


def test_keep_all_is_consistent_with_results():
    sim = make_sim(n=3_000)
    results = sim.gen_agg_simulations()
    events = sim.all_simulations
    per_year = events.groupby("year")["amount"].sum().reindex(range(1, 3_001), fill_value=0)
    np.testing.assert_allclose(per_year.to_numpy(), results)
    counts = events.groupby("year")["yearly_event_id"].agg(["max", "count"])
    assert (counts["max"] == counts["count"]).all()
    assert events["event_id"].is_unique


# --------------------------------------------------------------------------- #
#  Frequency-severity dependence                                               #
# --------------------------------------------------------------------------- #

def test_zero_correlation_reproduces_independence():
    """Regression: the former implementation inflated severities by ~50% here."""
    sim = make_sim(n=50_000, correlation=0.0)
    sim.gen_agg_simulations()
    x = sim.all_simulations["amount"]
    assert abs(x.mean() - EX) < 4 * x.std() / np.sqrt(len(x))


@pytest.mark.parametrize("copula_type, param, tau", [
    ("gaussian", 0.6, 2 / np.pi * np.arcsin(0.6)),
    ("gaussian", -0.5, 2 / np.pi * np.arcsin(-0.5)),
    ("frank", 5.0, FrankCopula(5.0).tau()),
    ("frank", -3.0, FrankCopula(-3.0).tau()),
    ("gumbel", 2.0, GumbelCopula(2.0).tau()),
    ("clayton", 2.0, ClaytonCopula(2.0).tau()),
])
def test_conditional_copula_sampler(copula_type, param, tau):
    """_gen_copula: v = h^{-1}(w | u) must be Uniform(0,1) and (u, v) must have the copula's tau."""
    kw = {"correlation": param} if copula_type == "gaussian" else {"theta": param}
    sim = make_sim(copula_type=copula_type, **kw)
    u = np.random.default_rng(7).uniform(size=20_000)
    v = np.concatenate(sim._gen_copula(u, np.ones(20_000, dtype=int)))   # one claim per year
    assert stats.kstest(v, "uniform").pvalue > 1e-3
    assert abs(stats.kendalltau(u, v).statistic - tau) < 0.02


def test_gaussian_dependence_matches_exact_mean():
    """Closed form: E[S] = E[N(Z) E[X | Z]] = E[X] * sum_k k [Phi(b_k - c) - Phi(a_k - c)],
    with c = sigma * rho and (a_k, b_k] = (Phi^-1(F_N(k-1)), Phi^-1(F_N(k))] the Z-range giving N = k."""
    rho, n = 0.6, 100_000
    k = np.arange(0, 200)
    a = stats.norm.ppf(stats.poisson.cdf(k - 1, LAM))
    b = stats.norm.ppf(stats.poisson.cdf(k, LAM))
    c = SIGMA * rho
    exact = EX * np.sum(k * (stats.norm.cdf(b - c) - stats.norm.cdf(a - c)))

    s = np.asarray(make_sim(n=n, keep_all=False, correlation=rho).gen_agg_simulations())
    assert exact > LAM * EX                      # dependence raises the mean
    assert abs(s.mean() - exact) < 4 * s.std() / np.sqrt(n)


@pytest.mark.parametrize("kw", DEPENDENCE_CASES[1:])
def test_dependence_preserves_frequency_marginal(kw):
    sim = make_sim(n=50_000, keep_all=True, **kw)
    sim.gen_agg_simulations()
    counts = sim.all_simulations.groupby("year").size().reindex(range(1, 50_001), fill_value=0)
    assert abs(counts.mean() - LAM) < 4 * np.sqrt(LAM / 50_000)


@pytest.mark.parametrize("kw, sign", [
    ({"correlation": 0.6}, 1),
    ({"correlation": -0.6}, -1),
    ({"copula_type": "frank", "theta": 5.0}, 1),
    ({"copula_type": "gumbel", "theta": 2.0}, 1),
    ({"copula_type": "clayton", "theta": 2.0}, 1),
])
def test_dependence_direction(kw, sign):
    sim = make_sim(n=20_000, **kw)
    sim.gen_agg_simulations()
    yearly = sim.all_simulations.groupby("year")["amount"].agg(["size", "mean"])
    assert sign * yearly["size"].corr(yearly["mean"]) > 0.1


def test_archimedean_copula_does_not_need_correlation():
    """Regression: an Archimedean copula was silently ignored unless correlation was set."""
    indep = np.mean(make_sim(n=50_000, keep_all=False).gen_agg_simulations())
    frank = np.mean(make_sim(n=50_000, keep_all=False, copula_type="frank", theta=8.0).gen_agg_simulations())
    assert frank > indep * 1.05


@pytest.mark.parametrize("kw", [
    {"copula_type": "student"},
    {"copula_type": "gaussian"},
    {"copula_type": "clayton", "theta": 0.0},
    {"copula_type": "gumbel", "theta": 0.5},
    {"copula_type": "frank", "theta": 0.0},
    {"correlation": 1.5},
])
def test_invalid_dependence_raises(kw):
    with pytest.raises(ValueError):
        make_sim(n=10, **kw).gen_agg_simulations()
