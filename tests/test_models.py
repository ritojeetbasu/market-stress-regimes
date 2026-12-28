import numpy as np
import pytest
from scipy.stats import norm

from market_stress.models import (
    Garch,
    Har,
    RegimeModel,
    ewma_variance,
    future_mean,
    trailing_mean,
)


def test_regime_model_recovers_known_states(simulated):
    returns, stress, state = simulated
    x = np.column_stack([returns, stress])
    model = RegimeModel(2).fit(x)
    assert np.sqrt(model.return_vars) == pytest.approx([0.6, 2.0], rel=0.1)
    assert (model.filter(x).argmax(axis=1) == state).mean() > 0.95


def test_regime_forecast_matches_hand_calculation():
    model = RegimeModel(2)
    model.transition = np.array([[0.9, 0.1], [0.2, 0.8]])
    model.return_vars, model.return_means = np.array([1.0, 4.0]), np.zeros(2)
    # From state 0: day one 0.9*1 + 0.1*4 = 1.3; day two 0.83*1 + 0.17*4 = 1.51
    out = model.variance_forecast(np.array([[1.0, 0.0]]), 2)
    assert out[0] == pytest.approx((1.3 + 1.51) / 2)


def test_mixture_var_reduces_to_the_normal_quantile():
    model = RegimeModel(2)
    model.transition = np.full((2, 2), 0.5)
    model.return_vars, model.return_means = np.full(2, 4.0), np.full(2, 0.1)
    out = model.value_at_risk(np.array([[0.3, 0.7]]), 0.01)
    assert out[0] == pytest.approx(-(0.1 + 2 * norm.ppf(0.01)))


def test_garch_recovers_parameters_and_forecasts_by_recursion():
    rng = np.random.default_rng(3)
    omega, alpha, beta = 0.05, 0.10, 0.85
    n, h = 8000, 1.0
    r = np.empty(n)
    for t in range(n):
        r[t] = np.sqrt(h) * rng.standard_normal()
        h = omega + alpha * r[t] ** 2 + beta * h
    model = Garch().fit(r)
    assert model.params[1] == pytest.approx(alpha, abs=0.03)
    assert model.params[2] == pytest.approx(beta, abs=0.05)

    omega, alpha, beta = model.params
    expected = [model.variance_forecast(r, 1)[-1]]
    for _ in range(4):
        expected.append(omega + (alpha + beta) * expected[-1])
    assert model.variance_forecast(r, 5)[-1] == pytest.approx(np.mean(expected))


def test_windows_line_up():
    x = np.arange(6.0)
    np.testing.assert_allclose(trailing_mean(x, 2), [np.nan, 0.5, 1.5, 2.5, 3.5, 4.5])
    np.testing.assert_allclose(future_mean(x, 2), [1.5, 2.5, 3.5, 4.5, np.nan, np.nan])


def test_ewma_recursion():
    r = np.random.default_rng(0).normal(size=50)
    out = ewma_variance(r, 0.9)
    assert out[-1] == pytest.approx(0.9 * out[-2] + 0.1 * r[-1] ** 2)


def test_har_forecast_never_goes_below_what_was_seen():
    design = np.column_stack([np.ones(50), np.arange(50.0)])
    model = Har().fit(design, 1 + np.arange(50.0))
    assert model.variance_forecast(np.array([[1.0, -100.0]]))[0] == pytest.approx(1.0)
