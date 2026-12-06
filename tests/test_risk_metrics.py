"""Tests for the TVaR estimator used by analyze_results and the CLI."""
import numpy as np
import pytest
from scipy import stats

from actsim import StochasticSimulator
from actsim.cli import _tvar as cli_tvar
from actsim.core.risk_metrics import tvar


def test_hand_worked_examples():
    x = [0] * 7 + [10, 20, 30]
    # n(1-q) = 5: average of the 5 largest values (30, 20, 10, 0, 0)
    assert tvar(x, 0.5) == pytest.approx(12.0)
    # n(1-q) = 2.5: (30 + 20 + 0.5 * 10) / 2.5
    assert tvar(x, 0.75) == pytest.approx(22.0)
    # q = 0 gives the mean
    assert tvar(x, 0.0) == pytest.approx(np.mean(x))


def test_atom_at_zero_regression():
    """Regression: with VaR_q = 0 the old estimator returned the mean of the
    non-zero losses (20 here) at every such q."""
    x = [0] * 7 + [10, 20, 30]
    values = [tvar(x, q) for q in (0.1, 0.25, 0.5)]
    assert values == pytest.approx([60 / 9, 60 / 7.5, 60 / 5])
    assert all(v < 20 for v in values)


def test_matches_integral_definition():
    """TVaR_q = 1/(1-q) * integral_q^1 VaR_u du, with VaR the empirical quantile."""
    rng = np.random.default_rng(3)
    x = np.where(rng.uniform(size=997) < 0.6, 0.0, rng.lognormal(0, 1, size=997))
    for q in (0.1, 0.5, 0.9, 0.99):
        u = np.linspace(q, 1, 400_001)[:-1] + 0.5 * (1 - q) / 400_000   # midpoints
        integral = np.quantile(x, u, method="inverted_cdf").mean()
        assert tvar(x, q) == pytest.approx(integral, rel=1e-4)


def test_continuous_case_matches_lognormal_closed_form():
    mu, sigma, n = 0.0, 0.5, 2_000_000
    x = np.random.default_rng(5).lognormal(mu, sigma, size=n)
    for q in (0.9, 0.99):
        exact = np.exp(mu + sigma ** 2 / 2) * stats.norm.cdf(sigma - stats.norm.ppf(q)) / (1 - q)
        assert tvar(x, q) == pytest.approx(exact, rel=0.01)


def test_monotone_and_at_least_var():
    x = np.random.default_rng(1).pareto(2.5, size=5_000)
    qs = np.linspace(0, 0.995, 50)
    t = np.array([tvar(x, q) for q in qs])
    assert np.all(np.diff(t) >= -1e-12)
    assert np.all(t >= np.quantile(x, qs, method="inverted_cdf") - 1e-12)


def test_cli_uses_same_estimator():
    x = np.random.default_rng(2).gamma(2.0, size=1_000)
    for q in (0.5, 0.95):
        assert cli_tvar(x, q) == tvar(x, q)


def test_analyze_results_layered_losses():
    """Layered annual losses: below the zero-loss share, TVaR_q = E[loss] / (1 - q)."""
    sim = StochasticSimulator("poisson", (10,), "lognormal", (10, 0.5),
                              10_000, True, 1234, 0.6, "frank", 0.6)
    sim.gen_agg_simulations()
    gross = sim.apply_deductible_and_limit(1000, 10000, 100000, 300000)
    gross["amount"] = gross["gross_loss"]
    out = sim.analyze_results(quantiles=[0.1, 0.25, 0.5, 0.99], all_simulations=gross)

    losses = gross["amount"].to_numpy()
    assert (losses == 0).mean() > 0.5
    for q in (0.1, 0.25, 0.5):
        assert out.loc[q, "VaR"] == 0
        assert out.loc[q, "TVaR"] == pytest.approx(losses.mean() / (1 - q), abs=0.01)
    assert out["TVaR"].is_monotonic_increasing


# --------------------------------------------------------------------------- #
#  analyze_results                                                             #
# --------------------------------------------------------------------------- #

def _sim(keep_all, freq=10.0, n=5_000):
    sim = StochasticSimulator("poisson", (freq,), "lognormal", (0.0, 0.5), n, keep_all, 99)
    sim.gen_agg_simulations()
    return sim


def test_var_and_tvar_are_of_the_annual_aggregate_loss():
    """Regression: VaR/TVaR used to be computed over individual claims."""
    sim = _sim(keep_all=True)
    agg = np.asarray(sim.results)
    qs = [0.5, 0.9, 0.99]
    out = sim.analyze_results(quantiles=qs)
    for q in qs:
        assert out.loc[q, "VaR"] == pytest.approx(np.percentile(agg, q * 100), abs=0.01)
        assert out.loc[q, "TVaR"] == pytest.approx(tvar(agg, q), abs=0.01)
    assert out["VaR"].equals(out["aep"])


def test_keep_all_false_runs_and_matches_keep_all_true():
    """Regression: keep_all=False raised NameError."""
    qs = [0.5, 0.95]
    without = _sim(keep_all=False).analyze_results(quantiles=qs)
    with_events = _sim(keep_all=True).analyze_results(quantiles=qs)
    for col in ("VaR", "TVaR", "aep"):
        assert without[col].equals(with_events[col])
    assert without["oep"].isna().all()
    assert with_events["oep"].notna().all()


def test_years_without_losses_count_as_zero():
    """With Poisson(0.5) about 61% of years have no claim; they must be included."""
    sim = _sim(keep_all=True, freq=0.5, n=20_000)
    out = sim.analyze_results(quantiles=[0.5, 0.6, 0.99])
    assert out.loc[0.5, "VaR"] == 0 and out.loc[0.5, "oep"] == 0
    assert out.loc[0.99, "aep"] == pytest.approx(np.percentile(np.asarray(sim.results), 99), abs=0.01)

    events = sim.all_simulations
    layered = events.assign(amount=events["amount"].clip(upper=1.0))
    out2 = sim.analyze_results(quantiles=[0.5], all_simulations=layered)
    assert out2.loc[0.5, "VaR"] == 0


def test_after_multivariate_simulation(tmp_path):
    corr = tmp_path / "corr.csv"
    corr.write_text("m,A,B\nA,1,0.5\nB,0.5,1\n")
    dists = tmp_path / "dists.json"
    dists.write_text('[{"dist_name":"A","dist_type":"gamma","dist_param":[2,1]},'
                     '{"dist_name":"B","dist_type":"lognormal","dist_param":[0,1]}]')
    sim = StochasticSimulator("poisson", (1,), "normal", (0, 1), 5_000, True, 4)
    agg = sim.gen_multivariate_corr_simulations(corr, dists, gen_marginal=True)
    out = sim.analyze_results(quantiles=[0.9])
    assert out.loc[0.9, "VaR"] == pytest.approx(np.percentile(agg, 90), abs=0.01)
    assert out["oep"].isna().all()


def test_all_simulations_missing_columns_raises():
    sim = _sim(keep_all=True, n=100)
    with pytest.raises(ValueError, match="missing columns"):
        sim.analyze_results(all_simulations=sim.all_simulations.drop(columns="year"))
