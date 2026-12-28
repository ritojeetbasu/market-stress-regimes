"""Scoring: forecast losses, Diebold-Mariano tests, VaR backtests, regime summaries."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import chi2, norm

REGIMES = ("Calm", "Elevated", "Crisis")


def qlike(realised: pd.Series, forecast: pd.DataFrame) -> pd.DataFrame:
    """QLIKE loss: zero for a perfect forecast, harsher on under-prediction.

    It ranks models correctly even though realised variance is a noisy measure of
    the true variance (Patton, 2011).
    """
    ratio = forecast.rdiv(realised, axis=0)
    return ratio - np.log(ratio) - 1


def diebold_mariano(loss_a: pd.Series, loss_b: pd.Series, lags: int) -> tuple[float, float]:
    """t-statistic and two-sided p-value for equal loss; negative favours a.

    Newey-West errors, because overlapping forecast windows make losses correlated.
    """
    d = (loss_a - loss_b).dropna().to_numpy()
    n = len(d)
    e = d - d.mean()
    long_run = e @ e / n
    for lag in range(1, lags + 1):
        long_run += 2 * (1 - lag / (lags + 1)) * (e[lag:] @ e[:-lag]) / n
    t = d.mean() / np.sqrt(long_run / n)
    return float(t), float(2 * norm.sf(abs(t)))


def score_forecasts(
    realised: pd.Series, forecast: pd.DataFrame, reference: str, lags: int
) -> pd.DataFrame:
    data = pd.concat([realised.rename("_realised"), forecast], axis=1).dropna()
    actual, models = data["_realised"], data.drop(columns="_realised")
    loss = qlike(actual, models)
    rows = {}
    for name in models:
        t, p = (
            (np.nan, np.nan)
            if name == reference
            else diebold_mariano(loss[name], loss[reference], lags)
        )
        error = np.sqrt(252) * (np.sqrt(models[name]) - np.sqrt(actual))
        rows[name] = {
            "qlike": loss[name].mean(),
            "rmse_vol": np.sqrt((error**2).mean()),
            "dm_t": t,
            "dm_p": p,
        }
    return pd.DataFrame(rows).T


def _log_likelihood(hits: float, total: float, rate: float) -> float:
    misses = total - hits
    return (hits * np.log(rate) if hits else 0.0) + (misses * np.log(1 - rate) if misses else 0.0)


def var_backtest(next_return: pd.Series, var: pd.Series, level: float) -> dict[str, float]:
    """Breach rate with Kupiec (right number?) and Christoffersen (clustered?) p-values."""
    data = pd.concat([next_return, var], axis=1).dropna()
    hit = (data.iloc[:, 0] < -data.iloc[:, 1]).to_numpy()
    n, x = len(hit), int(hit.sum())
    kupiec = (
        2 * (_log_likelihood(x, n, x / n) - _log_likelihood(x, n, level))
        if x
        else (-2 * n * np.log(1 - level))
    )

    before, after = hit[:-1], hit[1:]
    n0, n1 = int((~before).sum()), int(before.sum())
    x0, x1 = int(after[~before].sum()), int(after[before].sum())
    pooled = (x0 + x1) / (n0 + n1)
    independence = 0.0
    if n1 and pooled:
        separate = _log_likelihood(x0, n0, x0 / n0) + _log_likelihood(x1, n1, x1 / n1)
        independence = 2 * (separate - _log_likelihood(x0 + x1, n0 + n1, pooled))
    return {
        "days": n,
        "breaches": x,
        "expected": n * level,
        "breach_rate": x / n,
        "kupiec_p": float(chi2.sf(max(kupiec, 0), 1)),
        "independence_p": float(chi2.sf(max(independence, 0), 1)),
    }


def regime_summary(probs: pd.DataFrame, next_return: pd.Series) -> pd.DataFrame:
    """Describe the return on the day *after* each regime call."""
    label = pd.Series(probs.to_numpy().argmax(axis=1), index=probs.index)
    spell = (label != label.shift()).cumsum()
    rows = {}
    for state, name in enumerate(REGIMES):
        inside = label == state
        after = next_return[inside].dropna()
        spells = spell[inside].nunique()
        rows[name] = {
            "share_of_days": inside.mean(),
            "spells": spells,
            "mean_spell_days": inside.sum() / spells if spells else np.nan,
            "next_day_vol": np.sqrt(252 * (after**2).mean()),
            "worst_next_day": after.min(),
        }
    return pd.DataFrame(rows).T
