"""Tests for ClaimSimulator: reproducibility, group independence and exposure."""
import numpy as np
import pandas as pd
import pytest

from actsim import ClaimSimulator

LDFS = {0: 2.0, 3: 1.5, 6: 1.2, 12: 1.0}


def make_policies(n=200, freq=(0.7,), start="2023-01-01", end="2023-12-31", **cols):
    df = pd.DataFrame({
        "policy_id": range(1, n + 1),
        "freq_dist": "poisson",
        "freq_params": [freq] * n,
        "sev_dist": "lognormal",
        "sev_params": [(1.0, 0.5)] * n,
        "start_date": pd.Timestamp(start),
        "end_date": pd.Timestamp(end),
    })
    for k, v in cols.items():
        df[k] = v
    return df


def full_run(policies, seed=42, **kw):
    sim = ClaimSimulator(policies, seed, **kw)
    sim.simulate_claims()
    sim.simulate_dates_nhpp(10, 0.5, 0, 1)
    sim.simulate_claim_development(LDFS, 0.1, 1.0)
    return sim


def test_full_pipeline_is_reproducible():
    a, b = full_run(make_policies()), full_run(make_policies())
    assert a.claim_data.equals(b.claim_data)
    assert a.claim_development.equals(b.claim_development)


def test_different_seeds_differ():
    a, b = full_run(make_policies(), seed=1), full_run(make_policies(), seed=2)
    assert not a.claim_data["ultimate_loss"].equals(b.claim_data["ultimate_loss"])


def test_global_numpy_state_is_not_used():
    np.random.seed(0)
    before = np.random.get_state()[1].copy()
    full_run(make_policies(n=50))
    np.testing.assert_array_equal(before, np.random.get_state()[1])


def test_policy_groups_use_independent_streams():
    """Regression: every group used to be seeded identically, so groups of the
    same size produced the same claim counts and severities."""
    policies = pd.concat([make_policies(n=100, freq=(2.0,)),
                          make_policies(n=100, freq=(2.000001,))], ignore_index=True)
    policies["policy_id"] = range(1, 201)
    sim = ClaimSimulator(policies, 42)
    sim.simulate_claims()
    claims = sim.claim_data
    g1 = claims.loc[claims["policy_id"] <= 100, "amount"].to_numpy()
    g2 = claims.loc[claims["policy_id"] > 100, "amount"].to_numpy()
    k = min(len(g1), len(g2))
    assert not np.allclose(g1[:k], g2[:k])


def test_incurred_dates_fall_in_policy_window():
    sim = full_run(make_policies(start="2023-04-01", end="2023-09-30"))
    dates = sim.claim_data["incurred_date"]
    assert dates.min() >= pd.Timestamp("2023-04-01")
    assert dates.max() <= pd.Timestamp("2023-09-30")


@pytest.mark.parametrize("scale, expected", [(False, 2.0), (True, 2.0 * 181 / 365.25)])
def test_exposure_scaling(scale, expected):
    n = 5_000
    policies = make_policies(n=n, freq=(2.0,), start="2023-01-01", end="2023-07-01")
    sim = ClaimSimulator(policies, 7, scale_frequency_by_exposure=scale)
    sim.simulate_claims()
    mean_count = len(sim.claim_data) / n
    assert abs(mean_count - expected) < 4 * np.sqrt(expected / n)


def test_exposure_scaling_negative_binomial():
    n, r, p = 5_000, 3.0, 0.5
    policies = make_policies(n=n, freq=(r, p), start="2023-01-01", end="2023-07-01",
                             freq_dist="negative binomial")
    sim = ClaimSimulator(policies, 7, scale_frequency_by_exposure=True)
    sim.simulate_claims()
    r_eff = r * 181 / 365.25
    mean, var = r_eff * (1 - p) / p, r_eff * (1 - p) / p ** 2
    assert abs(len(sim.claim_data) / n - mean) < 4 * np.sqrt(var / n)


def test_exposure_scaling_rejects_unsupported_frequency():
    policies = make_policies(n=5, freq=(1.0, 0.5), freq_dist="normal")
    with pytest.raises(ValueError, match="Exposure scaling"):
        ClaimSimulator(policies, 1, scale_frequency_by_exposure=True).simulate_claims()


def test_end_date_must_follow_start_date():
    policies = make_policies(n=3, start="2023-06-01", end="2023-06-01")
    with pytest.raises(ValueError, match="end_date"):
        ClaimSimulator(policies, 1).simulate_claims()


def test_copula_dependence_runs_through_claim_simulator():
    a = ClaimSimulator(make_policies(), 3, copula_type="frank", copula_param=5.0)
    b = ClaimSimulator(make_policies(), 3, copula_type="frank", copula_param=5.0)
    a.simulate_claims(); b.simulate_claims()
    assert a.claim_data.equals(b.claim_data)
