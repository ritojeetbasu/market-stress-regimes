# Market stress and volatility regimes

A daily US market-stress index and a hidden Markov regime model, built on public data
and tested out of sample from 2005 to 2026.

The question: **does a cross-market stress index improve volatility and value-at-risk
forecasts that already use equity returns?** Here, it does not.

![Stress index and regimes](reports/figures/stress_regimes.png)

## Findings

- **The index describes stress well.** It peaks in 2008, 2020 and 2022, and its rank correlation
  with the US Office of Financial Research's Financial Stress Index is 0.79. The two share some
  underlying markets, so this is a sanity check, not independent proof.
- **The regimes separate risk.** Annualised volatility on the day after a call was 12% in the calm
  regime, 16% in elevated and 33% in crisis.
- **The index does not help forecasts.** Adding it raised 21-day forecast loss for both the
  regime model (p = 0.03) and a HAR regression (p = 0.05). GARCH(1,1) had the lowest loss of the
  seven models, though its lead over HAR and the returns-only regime model is not statistically
  significant.
- **Every model understates tail risk.** At 99% VaR, losses exceeded the limit on 1.7% to 2.3% of
  days instead of 1%, and every model fails the Kupiec test. At 95%, GARCH is well calibrated (5.2%).

![Forecast scores](reports/figures/forecast_scores.png)

Much of the damage from adding the index comes in 2008 and 2020. A likely reason is that a
percentile rank stops at 100: it can say "worst on record" but not how much worse. I have not
tested that explanation.

All tables, including results with 2 and 4 regimes, are in [reports/report.md](reports/report.md).

## Method

**Stress index.** Five indicators, each ranked against its own history up to that day, then averaged.

| Indicator | Definition |
| --- | --- |
| Equity volatility | 21-day realised volatility of the US market |
| Equity drawdown | Fall from the 252-day high |
| Rates volatility | 21-day realised volatility of the 10-year Treasury yield |
| Credit | 30-day A2/P2 minus AA nonfinancial commercial paper rate |
| Funding | 90-day AA financial commercial paper rate minus 3-month Treasury |

**Regime model.** A three-state Gaussian hidden Markov model on daily returns, with and without the
stress index as a second input. States are ordered by return variance.

**Benchmarks.** Trailing 21-day variance, EWMA (decay 0.94), GARCH(1,1), and HAR with and without
the index. For VaR: 500-day historical simulation, EWMA and GARCH with normal tails.

**Scoring.** QLIKE loss with Diebold-Mariano tests (Newey-West errors, 42 lags) for volatility.
Kupiec and Christoffersen tests for VaR.

### Avoiding look-ahead

- Models are refitted each January on earlier data only, then run through the year unseen.
- Regime probabilities are *filtered*, using data up to that day. The `predict_proba` in `hmmlearn`
  is smoothed with future data, so it is not used for signals.
- HAR training drops the last 21 days before each refit, whose outcomes fall in the test year.
- [Tests](tests/test_no_lookahead.py) alter future data and check that past output does not change.

## Run it

Needs Python 3.9 or later. No API keys.

```bash
git clone https://github.com/ritojeetbasu/market-stress-regimes.git
cd market-stress-regimes
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
market-stress run
pytest
```

The first run downloads the data into `data/`. Add `--refresh` to update it later.

## Data

Downloaded from the original publishers and not redistributed here.

| Source | Used for |
| --- | --- |
| [Kenneth R. French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html) | US market return |
| [US Treasury par yield curve](https://home.treasury.gov/resource-center/data-chart-center/interest-rates/TextView?type=daily_treasury_yield_curve) | 3-month and 10-year yields |
| [Federal Reserve commercial paper release](https://www.federalreserve.gov/releases/cp/) | Credit and funding spreads |
| [OFR Financial Stress Index](https://www.financialresearch.gov/financial-stress-index/) | Comparison only |

FRED and the VIX are left out on purpose. FRED's terms prohibit use in training software or
machine-learning systems, and Cboe's prohibit derived indices without permission.

## Limitations

- The French library is updated monthly, so this is a research project, not a live monitor.
- Realised variance comes from daily closes. Intraday data would measure it more precisely.
- Signals assume same-day data. In practice some inputs are published the next business day.
- The hidden Markov model treats days within a regime as independent. The stress index is highly
  persistent, which breaks that assumption and makes the regime probabilities overconfident.
- Commercial paper trading dried up in March 2020, so the funding indicator is missing for part of
  the Covid shock. The index averages the remaining indicators on those days.
- The five indicators were chosen with knowledge of past crises.
- The test period holds only a few severe episodes, and they drive much of the average loss.

Not investment advice.

## License

MIT for the code. Data remains subject to each publisher's terms.
