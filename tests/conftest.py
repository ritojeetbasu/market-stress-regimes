import numpy as np
import pandas as pd
import pytest


def simulate(n: int, seed: int = 0) -> tuple[pd.Series, pd.Series, np.ndarray]:
    """Two-regime returns plus a noisy, slow-moving stress series."""
    rng = np.random.default_rng(seed)
    state = np.zeros(n, dtype=int)
    for t in range(1, n):
        state[t] = state[t - 1] if rng.random() < 0.98 else 1 - state[t - 1]
    days = pd.bdate_range("2000-01-03", periods=n)
    returns = pd.Series(rng.normal(0, np.where(state == 1, 2.0, 0.6)), index=days)
    stress = pd.Series(30 + 40 * state + rng.normal(0, 8, n), index=days)
    return returns, stress, state


@pytest.fixture
def simulated():
    return simulate(2500)
