# When Machine Learning Fails at Tactical Allocation
### Evidence from regime-aware ETF rotation, 2015–2025

Capstone project for *AI for Finance* (Prof. Josep Gisbert). Individual project, Type A (Free Application).

## Summary

Each month, a gradient-boosting model (XGBoost) ranks 10 asset-class ETFs by expected next-month return and the portfolio holds the top 3. The model uses momentum and volatility signals, market-state variables (VIX, yield-curve slope, credit spread) and the probabilities of three market regimes (calm, normal, stress) estimated in real time with a Gaussian mixture model. It is compared with ridge regression, 12-month momentum, equal weight, 60/40 and SPY over a strict walk-forward test period (130 monthly signals, January 2015 to October 2025, net of 10 bp transaction costs).

**Main findings** (out-of-sample, returns earned February 2015 to November 2025, net of 10 bp)

| Strategy | Ann. return | Sharpe | Max drawdown (month-end) | Mean rank IC |
|---|---|---|---|---|
| XGBoost + regimes (main) | -0.2% | -0.09 | -32.9% | -0.073 |
| XGBoost, constrained (pre-declared variant) | 5.0% | 0.29 | -26.7% | 0.004 |
| 12-month momentum, top 3 | 7.9% | 0.58 | -15.9% | 0.025 |
| 60/40 SPY/IEF | 8.9% | 0.72 | -18.8% | – |
| SPY | 13.8% | 0.78 | -23.8% | – |

- The main model's rank IC was negative in all 6 random seeds tested (t-stat between -2.06 and -0.81). Its Sharpe ratio is significantly below both momentum and 60/40 in all 6 seeds (block-bootstrap 95% intervals). At zero transaction costs its Sharpe is about zero (0.003), so the failure comes from the signal, not from trading costs.
- SHAP shows the first model drew 45% of its importance from macro and regime inputs, which take one value per month for all ETFs and can affect rankings only through interactions. Every model from 2017 to 2024 bet against 12-1 momentum (higher momentum lowered the forecast), a pattern that appeared once 2016, a momentum-crash year, entered the training data and did not pay afterwards.
- Regime features added nothing at seed 42: the stress state (September 2008 to June 2009) never occurred in the test period, and March 2020 was classified as normal.
- One variant was declared in advance (rank target + monotone momentum constraints). It beat the main model in 5 of 6 seeds (average Sharpe gain +0.26) but showed no reliable ranking skill (IC close to zero). It was not significantly different from momentum in 5 of 6 seeds and was significantly below 60/40 in 3 of 6.
- In 2022 every strategy lost money. Momentum lost least (-8.5%) and the three XGBoost models lost most (-21.7% to -26.0%).

## Repository structure

```
capstone.ipynb           Full pipeline: runs top to bottom and creates every table and figure
app/                     Streamlit demo (reads results/demo/, no live data calls)
requirements.txt         Exact package versions used
data/                    Frozen data snapshot (prices, FRED series, model panel)
results/                 Tables (CSV), figures (PNG), saved models, tuning log
results/demo/            Files used by the demo app
```

## How to reproduce

1. Open `capstone.ipynb` in Google Colab (File → Open notebook → GitHub tab, paste this repository's URL).
2. **Cell 00** is set to `USE_DRIVE = False`: it clones this repository so the notebook uses the frozen data snapshot. No manual step is needed.
3. Run **Runtime → Run all**. Cells 16 and 18 retrain every model and take several minutes.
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

- **Target:** each ETF's next-month return relative to the cross-sectional average, measured from the close of the first trading day after the signal (one-day execution lag) to the next month-end.
- **Backtest:** each portfolio is held from the close of the first trading day after signal t to the close of the first trading day after signal t+1, so holding periods connect.
- **Features:** momentum (1, 3, 6 and 12-1 months), volatility (1 and 3 months) and distance from the 12-month high, all as monthly cross-sectional ranks; VIX, term spread, credit spread and their 3-month changes; regime probabilities.
- **Validation:** expanding-window walk-forward, retrained every January. Training uses only signals whose outcomes were known before the test year (December is excluded). Hyperparameters are chosen on the last 24 months of each training window by rank IC. Regimes are refitted each year on past data only.
- **Leakage controls:** forward-fill only, automated tests that features are unchanged when future data is deleted, target alignment test, training-window assertion.
- **Evaluation:** Sharpe, max drawdown (month-end), Calmar, turnover, rank IC; robustness to transaction costs (0–50 bp), number of ETFs held, sub-periods (by the year the return was earned), regimes and 6 random seeds; block-bootstrap tests of Sharpe differences.
- **Independent review:** a separate AI review of the finished notebook found two major errors (the first trading day of each month was unearned in the backtest, and seed claims were overstated) and several smaller ones (sub-period labels, bootstrap block sampling). All were fixed; the models, IC and the pre-declared variant were unchanged. See the post-hoc notes in the notebook. Cell 21 prints every number quoted in the report that earlier cells do not.

## Limitations

One universe of 10 ETFs; a single test period dominated by US equity outperformance; results vary with the random seed (reported per seed); macro and regime inputs can act only through interactions; the stress regime never occurred out of sample; month-end signals only; drawdowns measured on month-end values understate intra-month losses.

## Use of generative AI

Claude (Anthropic) was used to brainstorm project options, draft the methodology, write the Python code and the demo app, and suggest manuscript edits. All design decisions were reviewed by the author, all code was run and its outputs checked by the author, and the author is responsible for every result and interpretation. A dated log of GenAI use accompanies the manuscript.
