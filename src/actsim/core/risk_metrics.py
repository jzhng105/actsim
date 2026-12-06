"""Risk measures computed from simulated losses."""
import numpy as np


def tvar(values, q: float) -> float:
    """
    Tail Value-at-Risk (expected shortfall) at level q of an empirical sample:

        TVaR_q = 1 / (1 - q) * integral_q^1 VaR_u du

    i.e. the average of the largest n(1 - q) values, with the boundary value
    counted fractionally. Unlike "mean of values strictly above VaR_q", this is
    correct when the sample has atoms, e.g. many zero losses after a deductible.
    """
    x = np.sort(np.asarray(values, dtype=float))
    n = len(x)
    if n == 0:
        return float('nan')
    m = round(n * (1 - q), 9)         # size of the tail, in observations
    if m <= 0:
        return float(x[-1])
    k = int(np.floor(m))              # whole observations in the tail
    tail_sum = x[n - k:].sum() if k > 0 else 0.0
    if m > k:                         # fractional share of the next value
        tail_sum += (m - k) * x[n - k - 1]
    return float(tail_sum / m)
