# When Machine Learning Fails at Tactical Allocation
### Evidence from regime-aware ETF rotation, 2015–2025

Capstone project for *AI for Finance* (Prof. Josep Gisbert). Individual project, Type A (Free Application).

## Summary

Each month, a gradient-boosting model (XGBoost) ranks 10 asset-class ETFs by expected next-month return and the portfolio holds the top 3. The model uses momentum and volatility signals, market-state variables (VIX, yield-curve slope, credit spread) and the probabilities of three market regimes (calm, normal, stress) estimated in real time with a Gaussian mixture model. It is compared with ridge regression, 12-month momentum, equal weight, 60/40 and SPY over a strict walk-forward test period (January 2015 to October 2025, 130 months, net of 10 bp transaction costs).

**Main findings**

| Strategy | Ann. return | Sharpe | Max drawdown | Mean rank IC |
|---|---|---|---|---|
| XGBoost + regimes (main) | -1.1% | -0.18 | -36.9% | -0.073 |
| XGBoost, constrained (pre-declared variant) | 4.2% | 0.23 | -26.9% | 0.004 |
| 12-month momentum, top 3 | 5.7% | 0.39 | -16.2% | 0.025 |
| 60/40 SPY/IEF | 7.8% | 0.62 | -20.5% | – |
| SPY | 12.1% | 0.70 | -24.6% | – |

- The main model ranked ETFs significantly worse than random (IC t-stat -2.06). Its Sharpe ratio is significantly below momentum and 60/40 (block-bootstrap 95% intervals exclude zero). The failure persists at zero transaction costs, so it comes from the signal, not from trading costs.
- SHAP shows the model leaned on high volatility and on macro interactions that are identical across ETFs in a given month, which points to overfitting. The relationships it learned were unstable across retraining years.
- Regime features added nothing: the stress regime, calibrated on 2008, never appeared in the test period, including March 2020.
- One variant was declared in advance (rank target + monotone momentum constraints). It removed the negative skill (Sharpe +0.41, consistent across 5 seeds) but found no positive skill, matching simple momentum and staying below 60/40.

## Repository structure

```
capstone.ipynb           Full pipeline: runs top to bottom and creates every table and figure
app.py                   Streamlit demo (reads results/demo/, no live data calls)
requirements.txt         Exact package versions used
data/                    Frozen data snapshot (prices, FRED series, model panel)
results/                 Tables (CSV), figures (PNG), saved models, tuning log
results/demo/            Files used by the demo app
```

## How to reproduce

1. Open `capstone.ipynb` in Google Colab (File → Open notebook → GitHub tab, paste this repository's URL).
2. In **Cell 00**, set `USE_DRIVE = False`. The cell clones this repository so the notebook uses the frozen data snapshot.
3. Run **Runtime → Run all**. Cells 16 and 18 retrain every model and take a few minutes.
4. All results are written to `results/`. With the snapshot and the fixed seed (42), every number in the manuscript is reproduced exactly. This was verified by re-running from a fresh runtime.

If the snapshot files are removed, Cells 1–2 download the data again. Yahoo Finance revises adjusted prices over time, so a new download can shift results slightly.

## Data sources

| Data | Source | Series |
|---|---|---|
| ETF total-return prices (daily, dividend-adjusted) | Yahoo Finance via `yfinance` | SPY, EFA, EEM, TLT, IEF, LQD, HYG, GLD, VNQ, DBC |
| Implied volatility | FRED | VIXCLS |
| Yield-curve slope | FRED | T10Y2Y |
| Credit spread | FRED | BAA10Y |
| Risk-free rate | FRED | DTB3 |

Sample: April 2007 to November 2025. The data snapshot is included only to make this academic project reproducible.

## Methodology at a glance

- **Target:** each ETF's next-month return relative to the cross-sectional average, measured from the close of the first trading day after the signal (one-day execution lag).
- **Features:** momentum (1, 3, 6, 12-1 months), volatility (1 and 3 months) and distance from the 12-month high, all as monthly cross-sectional ranks; VIX, term spread, credit spread and their 3-month changes; regime probabilities.
- **Validation:** expanding-window walk-forward, retrained every January. Training uses only signals whose outcomes were known before the test year (December is excluded). Hyperparameters are chosen on the last 24 months of each training window by rank IC. Regimes are refitted each year on past data only.
- **Leakage controls:** forward-fill only, automated tests that features are unchanged when future data is deleted, target alignment test, training-window assertion.
- **Evaluation:** Sharpe, max drawdown, Calmar, turnover, rank IC; robustness to transaction costs (0–50 bp), number of ETFs held, sub-periods, regimes and random seeds; block-bootstrap tests of Sharpe differences.

## Limitations

One universe of 10 ETFs; a single test period dominated by US equity outperformance; results vary with the random seed (reported); the stress regime never occurred out of sample; month-end signals only.

## Use of generative AI

Claude (Anthropic) was used to brainstorm project options, draft the methodology, write the Python code and the demo app, and suggest manuscript edits. All design decisions were reviewed by the author, all code was run and its outputs checked by the author, and the author is responsible for every result and interpretation. A dated log of GenAI use accompanies the manuscript.
