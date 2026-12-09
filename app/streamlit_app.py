"""ML Autopsy: demo app for the AI for Finance capstone.

Reads only the frozen files in results/demo/ (written by Cell 19 of capstone.ipynb).
No live data calls, so nothing can break during the presentation.
"""
import json
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

DEMO = Path(__file__).resolve().parent.parent / "results" / "demo"

ETF_NAMES = {"SPY": "US stocks", "EFA": "Developed ex-US stocks", "EEM": "Emerging-market stocks",
             "TLT": "Long Treasuries", "IEF": "Mid Treasuries", "LQD": "Investment-grade corporates",
             "HYG": "High-yield bonds", "GLD": "Gold", "VNQ": "US real estate", "DBC": "Commodities"}
FEATURE_NAMES = {"mom_1m": "1-month momentum", "mom_3m": "3-month momentum", "mom_6m": "6-month momentum",
                 "mom_12_1": "12-month momentum", "vol_1m": "1-month volatility", "vol_3m": "3-month volatility",
                 "dist_high": "Distance from 12-month high", "vix": "VIX level", "term_spread": "Yield-curve slope",
                 "credit_spread": "Credit spread", "vix_chg_3m": "VIX change (3m)",
                 "term_chg_3m": "Yield-curve change (3m)", "credit_chg_3m": "Credit-spread change (3m)",
                 "p_calm": "Calm-regime probability", "p_normal": "Normal-regime probability",
                 "p_stress": "Stress-regime probability"}
REGIME_NAMES = {0: "Calm", 1: "Normal", 2: "Stress"}
MAIN, CON, MOM = "XGBoost + regimes (main)", "XGBoost, constrained (pre-declared fix)", "12-month momentum top 3"
SHOWN = {MAIN: "#1f4e79", CON: "#6fa8dc", MOM: "#e69138", "60/40 SPY/IEF": "#7f7f7f",
         "Equal weight (1/N)": "#b0b0b0", "SPY only": "#2e7d32"}
SHORT = {MAIN: "XGBoost (main)", CON: "XGBoost constrained", MOM: "Momentum",
         "60/40 SPY/IEF": "60/40", "Equal weight (1/N)": "Equal weight", "SPY only": "SPY"}


@st.cache_data
def load():
    meta = json.loads((DEMO / "meta.json").read_text())
    signals = pd.read_csv(DEMO / "signals.csv", parse_dates=["date"]).set_index(["date", "ticker"])
    shap = {"XGBoost (main)": pd.read_csv(DEMO / "shap_main.csv", parse_dates=["date"]).set_index(["date", "ticker"]),
            "XGBoost constrained": pd.read_csv(DEMO / "shap_constrained.csv", parse_dates=["date"]).set_index(["date", "ticker"])}
    regimes = pd.read_csv(DEMO / "regimes.csv", parse_dates=["date"], index_col="date")
    gross = pd.read_csv(DEMO / "strategy_gross.csv", parse_dates=["date"], index_col="date")
    turnover = pd.read_csv(DEMO / "strategy_turnover.csv", parse_dates=["date"], index_col="date")
    rf = pd.read_csv(DEMO / "rf.csv", parse_dates=["date"], index_col="date")["rf"]
    table1 = pd.read_csv(DEMO / "table1_headline.csv", index_col="Strategy")
    return meta, signals, shap, regimes, gross, turnover, rf, table1


def perf(net, rf):
    excess = net - rf.reindex(net.index)
    wealth = (1 + net).cumprod()
    dd = wealth / wealth.cummax() - 1
    ann = wealth.iloc[-1] ** (12 / len(net)) - 1
    return {"Ann. return": ann, "Sharpe": excess.mean() / excess.std() * np.sqrt(12), "Max drawdown": dd.min()}


def next_month_end(idx):
    """Month in which a return is earned (the month after the signal), as a month-end date."""
    return (pd.DatetimeIndex(idx).to_period("M") + 1).to_timestamp(how="end").normalize()


def month_label(d):
    held = (d.to_period("M") + 1).strftime("%b %Y")
    return f"Signal {d.strftime('%d %b %Y')}  ->  held during {held}"


meta, signals, shap, regimes, gross, turnover, rf, table1 = load()
dates = list(signals.index.get_level_values("date").unique().sort_values())
live_date = pd.Timestamp(meta["live_signal_date"])
TOP_K = meta["top_k"]

st.set_page_config(page_title="ML Autopsy: ETF rotation", layout="wide")
st.title("ML Autopsy: when machine learning fails at tactical allocation")
st.caption("Each month, models rank 10 asset-class ETFs and hold the top 3. Out-of-sample walk-forward "
           f"test, signals {dates[0].strftime('%b %Y')} to {pd.Timestamp(meta['test_end']).strftime('%b %Y')}, "
           f"net of {meta['cost_bps']} bp costs. All numbers come from the frozen results of the notebook.")

k = st.columns(4)
for col, name in zip(k, [MAIN, CON, MOM, "60/40 SPY/IEF"]):
    col.metric(SHORT[name] + " Sharpe", f"{table1.loc[name, 'Sharpe']:.2f}",
               help=f"Annual return {table1.loc[name, 'Ann. return']:.1%}, "
                    f"max drawdown {table1.loc[name, 'Max drawdown']:.1%}")

tab1, tab2, tab3 = st.tabs(["1 · Month autopsy", "2 · Costs and performance", "3 · Live signal"])

# ---------------------------------------------------------------- tab 1
with tab1:
    default = pd.Timestamp("2020-02-28")
    default = min(dates, key=lambda d: abs(d - default))
    d = st.select_slider("Pick a month", options=dates, value=default, format_func=month_label)
    month = signals.loc[d]
    is_live = d == live_date

    reg = regimes.loc[d] if d in regimes.index else None
    left, right = st.columns([1.15, 1])
    with left:
        if reg is not None:
            r = int(reg["regime"])
            st.markdown(f"**Regime known at the signal date: {REGIME_NAMES[r]}** "
                        f"(calm {reg['p_calm']:.0%} · normal {reg['p_normal']:.0%} · stress {reg['p_stress']:.0%})")
        tbl = pd.DataFrame({
            "ETF": month.index,
            "Asset": [ETF_NAMES[t] for t in month.index],
            "XGBoost": month["rank_pred_main"].astype(int).values,
            "Constrained": month["rank_pred_constrained"].astype(int).values,
            "Momentum": month["rank_momentum_12_1"].astype(int).values,
            "Next-month return": month["fwd_ret"].values,
        }).sort_values("XGBoost")

        def highlight(v):
            return "background-color: rgba(70, 130, 200, 0.35); font-weight: 700" if v <= TOP_K else ""

        styled = (tbl.style.hide(axis="index")
                  .map(highlight, subset=["XGBoost", "Constrained", "Momentum"])
                  .format({"Next-month return": lambda x: "not known yet" if pd.isna(x) else f"{x:+.1%}"}))
        st.caption("Rank 1 = model's first choice. Shaded = held (top 3).")
        st.dataframe(styled, hide_index=True, width="stretch")

        if is_live:
            st.info("Live month: the outcome is not known yet.")
        else:
            ew = month["fwd_ret"].mean()
            res = {lbl: month.loc[month[col] <= TOP_K, "fwd_ret"].mean()
                   for lbl, col in [("XGBoost", "rank_pred_main"), ("Constrained", "rank_pred_constrained"),
                                    ("Momentum", "rank_momentum_12_1")]}
            c = st.columns(4)
            for col, (lbl, v) in zip(c, res.items()):
                col.metric(f"{lbl} top 3", f"{v:+.1%}", f"{v - ew:+.1%} vs average ETF")
            c[3].metric("Average ETF", f"{ew:+.1%}")

    with right:
        model = st.radio("Explain which model?", list(shap), horizontal=True)
        rank_col = "rank_pred_main" if model == "XGBoost (main)" else "rank_pred_constrained"
        order = month.sort_values(rank_col).index.tolist()
        etf = st.selectbox("Why did the model rank this ETF where it did?", order,
                           format_func=lambda t: f"{t} ({ETF_NAMES[t]}), rank {int(month.loc[t, rank_col])}")
        sv = shap[model].loc[(d, etf)].drop("prediction")
        top = sv.reindex(sv.abs().sort_values(ascending=False).index)
        shown = top.iloc[:7]
        rest = top.iloc[7:].sum()
        df = pd.DataFrame({"Feature": [FEATURE_NAMES[f] for f in shown.index] + ["All other features"],
                           "Contribution": list(shown.values * 100) + [rest * 100]})
        df["Direction"] = np.where(df["Contribution"] >= 0, "Pushed up", "Pushed down")
        df["Order"] = range(len(df))                       # biggest effect at the top, "all other" last
        chart = (alt.Chart(df).mark_bar()
                 .encode(x=alt.X("Contribution:Q", title="Contribution to predicted relative return (% points)"),
                         y=alt.Y("Feature:N", sort=alt.EncodingSortField(field="Order", order="ascending"), title=None,
                                 axis=alt.Axis(labelLimit=260, labelOverlap=False)),
                         color=alt.Color("Direction:N", scale=alt.Scale(domain=["Pushed up", "Pushed down"],
                                                                        range=["#2e7d32", "#c62828"]),
                                         legend=alt.Legend(orient="bottom", title=None)),
                         tooltip=["Feature", alt.Tooltip("Contribution:Q", format="+.3f")])
                 .properties(height=300))
        st.altair_chart(chart, width="stretch")
        st.caption(f"Predicted return vs the average ETF: {shap[model].loc[(d, etf), 'prediction'] * 100:+.2f}% "
                   "points. SHAP splits this prediction into each feature's contribution.")

# ---------------------------------------------------------------- tab 2
with tab2:
    cost = st.slider("Transaction cost (basis points per unit traded)", 0, 50, int(meta["cost_bps"]), step=5)
    net = gross[list(SHOWN)] - turnover[list(SHOWN)] * cost / 1e4
    net.index = next_month_end(net.index)          # plot at the month the return is earned
    rf_shift = rf.copy()
    rf_shift.index = next_month_end(rf_shift.index)
    wealth = (1 + net).cumprod().reset_index().melt(id_vars="date", var_name="Strategy", value_name="Growth of $1")
    wealth["Strategy"] = wealth["Strategy"].map(SHORT)
    line = (alt.Chart(wealth).mark_line()
            .encode(x=alt.X("date:T", title=None, axis=alt.Axis(format="%Y")), y=alt.Y("Growth of $1:Q"),
                    color=alt.Color("Strategy:N", scale=alt.Scale(domain=[SHORT[s] for s in SHOWN],
                                                                  range=list(SHOWN.values())),
                                    legend=alt.Legend(orient="bottom", title=None)),
                    strokeWidth=alt.condition(alt.datum.Strategy == "XGBoost (main)", alt.value(3), alt.value(1.5)),
                    tooltip=["Strategy", alt.Tooltip("date:T", format="%b %Y"),
                             alt.Tooltip("Growth of $1:Q", format=".2f")])
            .properties(height=380))
    st.altair_chart(line, width="stretch")

    stats = pd.DataFrame({SHORT[s]: perf(net[s], rf_shift) for s in SHOWN}).T
    stats["Turnover (ann., one-way)"] = [turnover[s].iloc[1:].mean() / 2 * 12 for s in SHOWN]
    st.dataframe(stats.style.format({"Ann. return": "{:.1%}", "Sharpe": "{:.2f}", "Max drawdown": "{:.1%}",
                                     "Turnover (ann., one-way)": "{:.1f}x"}), width="stretch")
    st.caption("Max drawdown is measured on month-end values. Even at 0 bp the main XGBoost model "
               "does not beat the simple benchmarks: the problem is the signal, not the trading costs.")

# ---------------------------------------------------------------- tab 3
with tab3:
    live = signals.loc[live_date]
    held_month = (live_date.to_period("M") + 1).strftime("%B %Y")
    st.subheader(f"What each model would hold in {held_month}")
    st.caption(f"Uses only data available at the close on {live_date.strftime('%d %B %Y')}. "
               "A true out-of-sample prediction: nobody knows the outcome yet.")
    cols = st.columns(3)
    for col, (lbl, rc) in zip(cols, [("XGBoost (main)", "rank_pred_main"),
                                     ("XGBoost constrained", "rank_pred_constrained"),
                                     ("12-month momentum", "rank_momentum_12_1")]):
        picks = live.sort_values(rc).index[:TOP_K]
        col.markdown(f"**{lbl}**")
        for i, t in enumerate(picks, 1):
            col.markdown(f"{i}. **{t}**: {ETF_NAMES[t]}")
    full = pd.DataFrame({"Asset": [ETF_NAMES[t] for t in live.index],
                         "XGBoost": live["rank_pred_main"].astype(int),
                         "Constrained": live["rank_pred_constrained"].astype(int),
                         "Momentum": live["rank_momentum_12_1"].astype(int),
                         "12-month momentum": live["momentum_12_1"]}).sort_values("Momentum").rename_axis("ETF")
    st.dataframe(full.style.format({"12-month momentum": "{:+.1%}"}), width="stretch")
    st.caption("Tip: pick the last month in tab 1 to see why the models disagree with momentum.")

st.divider()
st.caption("AI for Finance capstone · Code, data snapshot and full methodology in the GitHub repository. "
           "Built with assistance from Claude (Anthropic); all results produced and checked by the author.")
