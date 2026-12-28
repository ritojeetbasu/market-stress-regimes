import numpy as np
import pandas as pd
import pytest

from market_stress import evaluate


def test_qlike_is_zero_when_right_and_harsher_on_under_prediction():
    realised = pd.Series([1.0])
    loss = evaluate.qlike(realised, pd.DataFrame({"right": [1.0], "low": [0.5], "high": [2.0]}))
    assert loss["right"][0] == pytest.approx(0)
    assert loss["low"][0] > loss["high"][0] > 0


def test_diebold_mariano_sign_and_size():
    rng = np.random.default_rng(0)
    a, noise = pd.Series(rng.normal(size=2000)), pd.Series(rng.normal(size=2000))
    t, p = evaluate.diebold_mariano(a, a + 0.5 + noise, 5)
    assert t < -5 and p < 0.001

    rejections = [
        evaluate.diebold_mariano(*(pd.Series(rng.normal(size=300)) for _ in range(2)), 5)[1] < 0.05
        for _ in range(400)
    ]
    assert 0.02 < np.mean(rejections) < 0.10


def test_kupiec_matches_published_acceptance_region():
    # Kupiec (1995): at 1% over 1,000 days, 5 to 16 breaches pass a 5% test.
    def p_value(breaches):
        returns = pd.Series(np.zeros(1000))
        returns[np.linspace(0, 999, breaches).astype(int)] = -2.0
        return evaluate.var_backtest(returns, pd.Series(np.ones(1000)), 0.01)["kupiec_p"]

    assert p_value(5) > 0.05 and p_value(16) > 0.05
    assert p_value(4) < 0.05 and p_value(17) < 0.05


def test_independence_test_catches_clustered_breaches():
    clustered, spread = pd.Series(np.zeros(1000)), pd.Series(np.zeros(1000))
    clustered[400:420] = -2.0
    spread[::50] = -2.0
    var = pd.Series(np.ones(1000))
    assert evaluate.var_backtest(clustered, var, 0.01)["independence_p"] < 0.001
    assert evaluate.var_backtest(spread, var, 0.01)["independence_p"] > 0.05


def test_no_breaches_is_handled():
    out = evaluate.var_backtest(pd.Series(np.zeros(1000)), pd.Series(np.ones(1000)), 0.01)
    assert out["breaches"] == 0 and out["kupiec_p"] < 0.001
