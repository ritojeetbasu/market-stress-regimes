"""Expanding-window test: refit every January, then forecast that year unseen."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import norm

from .models import Garch, Har, RegimeModel, ewma_variance, future_mean, trailing_mean

HORIZON = 21
FIRST_TEST_YEAR = 2005
VAR_LEVELS = (0.01, 0.05)
HISTORICAL_WINDOW = 500


@dataclass
class WalkForward:
    variance: pd.DataFrame  # mean daily variance forecast for the next HORIZON days
    realised: pd.Series  # what that variance turned out to be
    var: dict[float, pd.DataFrame]  # next-day value at risk, by tail level
    next_return: pd.Series
    probs: dict[str, pd.DataFrame]  # filtered state probabilities, by regime model


def run(
    returns: pd.Series,
    stress: pd.Series,
    n_states: int = 3,
    first_test_year: int = FIRST_TEST_YEAR,
    benchmarks: bool = True,
) -> WalkForward:
    """``returns`` (percent) and ``stress`` share an index and hold no gaps."""
    r = returns.to_numpy()
    s = stress.to_numpy()
    inputs = {"HMM": r[:, None], "HMM + stress": np.column_stack([r, s])}
    target = future_mean(r**2, HORIZON)
    years = returns.index.year

    blocks: list[pd.DataFrame] = []
    var_blocks: dict[float, list[pd.DataFrame]] = {level: [] for level in VAR_LEVELS}
    prob_blocks: dict[str, list[pd.DataFrame]] = {name: [] for name in inputs}

    for year in range(first_test_year, years.max() + 1):
        test = np.flatnonzero(years == year)
        if len(test) == 0:
            continue
        cut, stop = test[0], test[-1] + 1
        dates = returns.index[test]
        forecast: dict[str, np.ndarray] = {}
        var: dict[float, dict[str, np.ndarray]] = {level: {} for level in VAR_LEVELS}

        if benchmarks:
            seen = r[:stop]
            forecast["Trailing 21-day"] = trailing_mean(seen**2, 21)[test]
            forecast["EWMA"] = ewma_variance(seen)[test]
            garch = Garch().fit(r[:cut])
            forecast["GARCH(1,1)"] = garch.variance_forecast(seen, HORIZON)[test]

            # A target dated t needs returns through t + HORIZON, so the last
            # HORIZON training rows are dropped: their outcome lies in the test year.
            known = slice(0, cut - HORIZON)
            for name, extra in (("HAR", None), ("HAR + stress", s[:stop])):
                design = Har.design(seen, extra)
                har = Har().fit(design[known], target[known])
                forecast[name] = har.variance_forecast(design[test])

            window = pd.Series(seen).rolling(HISTORICAL_WINDOW)
            garch_sd = np.sqrt(garch.variance_forecast(seen, 1)[test])
            for level in VAR_LEVELS:
                var[level]["Historical, 500-day"] = -window.quantile(level).to_numpy()[test]
                var[level]["EWMA, normal"] = -norm.ppf(level) * np.sqrt(forecast["EWMA"])
                var[level]["GARCH, normal"] = -norm.ppf(level) * garch_sd

        for name, x in inputs.items():
            model = RegimeModel(n_states).fit(x[:cut])
            probs = model.filter(x[:stop])[test]
            prob_blocks[name].append(pd.DataFrame(probs, index=dates))
            forecast[name] = model.variance_forecast(probs, HORIZON)
            if benchmarks:
                for level in VAR_LEVELS:
                    var[level][name] = model.value_at_risk(probs, level)

        blocks.append(pd.DataFrame(forecast, index=dates))
        for level in VAR_LEVELS:
            var_blocks[level].append(pd.DataFrame(var[level], index=dates))

    variance = pd.concat(blocks)
    return WalkForward(
        variance=variance,
        realised=pd.Series(target, index=returns.index).reindex(variance.index),
        var={level: pd.concat(parts) for level, parts in var_blocks.items()},
        next_return=returns.shift(-1).reindex(variance.index),
        probs={name: pd.concat(parts) for name, parts in prob_blocks.items()},
    )
