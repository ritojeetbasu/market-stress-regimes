"""Changing the future must not change anything already reported."""

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM

from market_stress import index, walkforward
from market_stress.models import RegimeModel


def make_panel(n=900, seed=1):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2000-01-03", periods=n)
    walk = lambda scale: rng.normal(0, scale, n).cumsum()  # noqa: E731
    return pd.DataFrame(
        {
            "equity_return": rng.normal(0, 1, n),
            "tsy_3m": 3 + walk(0.02),
            "tsy_10y": 5 + walk(0.05),
            "cp_aa_nonfin_30d": 3 + walk(0.02),
            "cp_a2p2_nonfin_30d": 3.3 + walk(0.02),
            "cp_aa_fin_90d": 3.1 + walk(0.02),
        },
        index=days,
    )


def compute(panel):
    return index.stress_index(index.percentile_ranks(index.indicators(panel)))


def test_stress_index_is_unchanged_when_later_data_arrives():
    panel = make_panel()
    full = compute(panel)
    assert full.notna().sum() > 300
    pd.testing.assert_series_equal(full.iloc[:700], compute(panel.iloc[:700]))


def test_filter_is_causal_and_ends_where_smoothing_ends(simulated):
    returns, stress, _ = simulated
    x = np.column_stack([returns, stress])
    model = RegimeModel(2).fit(x)
    probs = model.filter(x)
    np.testing.assert_allclose(probs[:1000], model.filter(x[:1000]))

    # On the last day there is no future left, so filtered must equal smoothed.
    reference = GaussianHMM(2, covariance_type="diag")
    reference.n_features = 2
    reference.startprob_, reference.transmat_ = model.start, model.transition
    reference.means_, reference.covars_ = model.z_means, model.z_vars
    smoothed = reference.predict_proba(model._scale(x))
    np.testing.assert_allclose(probs[-1], smoothed[-1], atol=1e-8)
    assert np.abs(probs - smoothed).max() > 0.05  # and earlier days must differ


def test_walk_forward_ignores_later_returns(simulated):
    returns, stress, _ = simulated
    base = walkforward.run(returns, stress, n_states=2, first_test_year=2007)
    cut = returns.index[returns.index.year == 2008][100]
    shocked_r, shocked_s = returns.copy(), stress.copy()
    shocked_r[shocked_r.index > cut] *= 5
    shocked_s[shocked_s.index > cut] = 99.0
    shocked = walkforward.run(shocked_r, shocked_s, n_states=2, first_test_year=2007)

    pd.testing.assert_frame_equal(base.variance.loc[:cut], shocked.variance.loc[:cut])
    for level in base.var:
        pd.testing.assert_frame_equal(base.var[level].loc[:cut], shocked.var[level].loc[:cut])
    assert not np.allclose(base.variance.loc[cut:].iloc[1:], shocked.variance.loc[cut:].iloc[1:])
