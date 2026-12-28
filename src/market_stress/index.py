"""The stress index: an average of five indicators, each ranked against its own past."""

from __future__ import annotations

import numpy as np
import pandas as pd

WINDOW = 21  # trading days in the realised-volatility windows
BURN_IN = 504  # history needed before a percentile rank is reported
MIN_COMPONENTS = 4  # days with fewer live indicators get no index value

COMPONENTS = {
    "equity_vol": "Equity volatility",
    "equity_drawdown": "Equity drawdown",
    "rates_vol": "10-year yield volatility",
    "credit_spread": "Credit: A2/P2 minus AA paper",
    "funding_spread": "Funding: AA bank paper minus T-bill",
}


def indicators(panel: pd.DataFrame) -> pd.DataFrame:
    """Raw indicators, signed so that a higher value always means more stress."""
    out = pd.DataFrame(index=panel.index)
    returns = panel["equity_return"]
    out["equity_vol"] = np.sqrt(252 * (returns**2).rolling(WINDOW).mean())

    wealth = (1 + returns / 100).cumprod()
    out["equity_drawdown"] = 100 * (1 - wealth / wealth.rolling(252, min_periods=1).max())

    yield_change = 100 * panel["tsy_10y"].diff()
    out["rates_vol"] = np.sqrt(
        252 * (yield_change**2).rolling(WINDOW, min_periods=WINDOW - 5).mean()
    )

    # Commercial-paper rates are averages of that day's trades and jump around,
    # so take a trailing five-day median.
    credit = panel["cp_a2p2_nonfin_30d"] - panel["cp_aa_nonfin_30d"]
    funding = panel["cp_aa_fin_90d"] - panel["tsy_3m"]
    out["credit_spread"] = 100 * credit.rolling(5, min_periods=1).median().where(credit.notna())
    out["funding_spread"] = 100 * funding.rolling(5, min_periods=1).median().where(funding.notna())
    return out[list(COMPONENTS)]


def percentile_ranks(raw: pd.DataFrame, burn_in: int = BURN_IN) -> pd.DataFrame:
    """Rank each value among all values seen up to that day (0 to 100)."""
    return 100 * raw.expanding(burn_in).rank(pct=True)


def stress_index(ranks: pd.DataFrame) -> pd.Series:
    """Equal-weighted mean of the available ranks."""
    enough = ranks.notna().sum(axis=1) >= MIN_COMPONENTS
    return ranks.mean(axis=1).where(enough).rename("stress")
