"""San Francisco Public Market - Agricultural Commodity Price Intelligence Dashboard.

Streamlit app: data exploration, data mining (trend classification + price
forecasting), interactive visualization, interpretation, decision support and
downloadable reporting.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.data_loader import (availability, clean_series, eligible_items, item_groups,
                             load_prices, weekly_panel)
from src.demo_data import generate_demo
from src.features import CLASSES, build_supervised
from src.insights import describe_item, item_stats, priority_table
from src.models import evaluate_and_forecast, predict_latest, train_classifiers
from src.report import build_markdown, markdown_to_html

ROOT = Path(__file__).parent
DEMO_PATH = ROOT / "data" / "demo_weekly_prices_SYNTHETIC.csv"
SAMPLE_PATH = ROOT / "data" / "sample_bantay_presyo_2026-06-18.csv"

SRC_DEMO = "Demo history (synthetic)"
SRC_UPLOAD = "Upload weekly records (CSV)"
SRC_SAMPLE = "June 18, 2026 form (1 week, real)"

GREEN, BLUE, AMBER, RED, GREY = "#1F6F5B", "#2F6DA3", "#D9921E", "#B3321F", "#8A9A92"
TREND_COLORS = {"Rising": "#C4572A", "Stable": GREY, "Falling": BLUE}
ALERT_COLORS = {"High": RED, "Medium": AMBER, "Watch (falling)": BLUE, "Low": GREY}
MIN_WEEKS_FOR_MINING = 30

st.set_page_config(page_title="SF Public Market price monitor", layout="wide",
                   initial_sidebar_state="expanded")
st.markdown("""
<style>
[data-testid="stMetricValue"]{font-size:1.55rem}
[data-testid="stMetricLabel"]{opacity:.75}
.block-container{padding-top:2.2rem}
</style>""", unsafe_allow_html=True)


# ---------------------------------------------------------------- caching --
@st.cache_data(show_spinner="Reading data...")
def read_data(kind: str, raw: bytes | None) -> pd.DataFrame:
    if kind == SRC_DEMO:
        if DEMO_PATH.exists():
            return load_prices(DEMO_PATH)
        demo = generate_demo(pd.read_csv(SAMPLE_PATH))
        demo.to_csv(DEMO_PATH, index=False)
        return load_prices(DEMO_PATH)
    if kind == SRC_SAMPLE:
        return load_prices(SAMPLE_PATH)
    import io
    return load_prices(io.BytesIO(raw))


@st.cache_data(show_spinner=False)
def prepare(df: pd.DataFrame):
    wide = weekly_panel(df)
    rng = weekly_panel(df, "price_range")
    groups = item_groups(df)
    units = df.drop_duplicates("item").set_index("item")["unit"]
    return wide, rng, groups, units


@st.cache_data(show_spinner="Training classification models...")
def run_classification(wide, groups, rng, items, threshold):
    sup = build_supervised(wide, groups, rng, list(items), threshold)
    result = train_classifiers(sup)
    predicted = predict_latest(sup, result)
    return sup, result, predicted


@st.cache_data(show_spinner="Fitting forecasting models...")
def run_forecast(series: pd.Series, horizon: int, holdout: int):
    return evaluate_and_forecast(series, horizon, holdout)


@st.cache_data(show_spinner="Scoring commodities...")
def run_priority(wide, groups, units, items, predicted, horizon, rise_th, vol_pct):
    return priority_table(wide, groups, units, list(items), predicted, horizon, rise_th, vol_pct)


def show_df(data, **kw):
    st.dataframe(data, width="stretch", hide_index=kw.pop("hide_index", True), **kw)


# ---------------------------------------------------------------- sidebar --
with st.sidebar:
    st.header("Market price monitor")
    st.caption("San Francisco Public Market, Agusan del Sur")
    source = st.radio("Data source", [SRC_DEMO, SRC_UPLOAD, SRC_SAMPLE])
    raw_bytes = None
    if source == SRC_UPLOAD:
        up = st.file_uploader("Weekly price CSV", type="csv")
        st.caption("Long format, one row per commodity per week. Required columns: "
                   "`date`, `commodity`, `prevailing_price`. Optional: `commodity_group`, "
                   "`specification`, `unit`, `low_price`, `high_price`, `average_price`.")
        st.download_button("Download CSV template", SAMPLE_PATH.read_bytes(),
                           "bantay_presyo_template.csv", "text/csv")
        if up is None:
            st.info("Upload a CSV to begin, or switch to the demo data.")
            st.stop()
        raw_bytes = up.getvalue()

    try:
        data = read_data(source, raw_bytes)
    except Exception as exc:  # noqa: BLE001
        st.error(f"Could not read the file. {exc}")
        st.stop()

    if "item_type" in data.columns and (data["item_type"] != "Food").any():
        include_inputs = st.checkbox("Include farm inputs (feeds, fertilizer, pesticides)", False)
        if not include_inputs:
            data = data[data["item_type"] == "Food"]

    st.divider()
    st.subheader("Analysis settings")
    min_avail = st.slider("Minimum weekly availability (%)", 50, 100, 80, 5,
                          help="Commodities recorded in fewer weeks than this are left out "
                               "of the data mining models.")
    threshold_pct = st.slider("'Stable' band for trend labels (±%)", 1.0, 10.0, 3.0, 0.5,
                              help="A weekly price change larger than this is labelled "
                                   "Rising or Falling.")
    horizon = st.slider("Forecast horizon (weeks)", 1, 12, 4)

is_demo = source == SRC_DEMO
wide, range_wide, groups, units = prepare(data)
items = eligible_items(wide, min_avail)
n_weeks = len(wide)
can_mine = n_weeks >= MIN_WEEKS_FOR_MINING and len(items) > 0

st.title("Agricultural commodity price intelligence")
st.caption("Trend classification and price forecasting for market monitoring at the "
           "San Francisco Public Market, Agusan del Sur")
if is_demo:
    st.warning("**Demo data.** Prices before June 18, 2026 are synthetic and were generated only "
               "to demonstrate the system. The last week matches the real Bantay Presyo form. "
               "Do not report these results as findings. Upload the real weekly records to "
               "replace them.")
if not can_mine:
    st.info(f"This dataset covers {n_weeks} week(s). Data mining and decision support need at "
            f"least {MIN_WEEKS_FOR_MINING} weeks of history (and commodities recorded in at "
            f"least {min_avail}% of weeks). Data exploration and visualization still work.")

tabs = st.tabs(["Data exploration", "Data mining analysis", "Interactive visualization",
                "Interpretation and insights", "Decision support", "Reporting"])

# Mining results shared by several tabs ------------------------------------
sup = cls = predicted = None
cls_error = None
if can_mine:
    try:
        sup, cls, predicted = run_classification(wide, groups, range_wide, tuple(items),
                                                 threshold_pct / 100)
    except Exception as exc:  # noqa: BLE001
        cls_error = str(exc)

# ====================================================================== 1 ==
with tabs[0]:
    st.subheader("Dataset overview")
    c = st.columns(5)
    c[0].metric("Price records", f"{len(data):,}")
    c[1].metric("Commodities", data["item"].nunique())
    c[2].metric("Commodity groups", data["commodity_group"].nunique())
    c[3].metric("Weeks covered", n_weeks)
    c[4].metric("Period", f"{wide.index.min():%b %Y} - {wide.index.max():%b %Y}")

    left, right = st.columns([1, 1])
    with left:
        st.markdown("**Records by commodity group**")
        by_group = (data.groupby("commodity_group")
                    .agg(Commodities=("item", "nunique"), Records=("item", "size"),
                         **{"Avg price (PHP)": ("prevailing_price", "mean")})
                    .round(2).reset_index().rename(columns={"commodity_group": "Group"}))
        show_df(by_group)
    with right:
        st.markdown("**Missing-value analysis: weekly availability**")
        avail = availability(wide)
        low = avail.head(20).reset_index()
        low.columns = ["Commodity", "Availability (%)"]
        low["Status"] = np.where(low["Availability (%)"] >= min_avail, "Included in models",
                                 "Below threshold")
        fig = px.bar(low, x="Availability (%)", y="Commodity", orientation="h", color="Status",
                     color_discrete_map={"Included in models": GREEN, "Below threshold": AMBER},
                     range_x=[0, 100])
        fig.add_vline(x=min_avail, line_dash="dash", line_color=GREY)
        fig.update_layout(height=380, margin=dict(l=0, r=0, t=10, b=0),
                          yaxis=dict(autorange="reversed"), legend_title=None,
                          legend=dict(orientation="h", y=-0.2))
        st.plotly_chart(fig, width="stretch")
        st.caption(f"Showing the 20 least-available commodities. {len(items)} of "
                   f"{data['item'].nunique()} commodities meet the {min_avail}% threshold. "
                   "A blank in the monitoring form means the commodity was not sold that week, "
                   "so it is treated as unavailable rather than as an error.")

    st.markdown("**Summary statistics (prevailing price, PHP)**")
    stats = (data.groupby(["commodity_group", "item", "unit"])["prevailing_price"]
             .agg(Weeks="count", Mean="mean", Std="std", Min="min", Median="median", Max="max")
             .round(2).reset_index()
             .rename(columns={"commodity_group": "Group", "item": "Commodity", "unit": "Unit"}))
    show_df(stats, height=300)

    st.markdown("**Distributions and trends**")
    d1, d2 = st.columns(2)
    with d1:
        grp = st.selectbox("Price distribution by commodity, for group",
                           sorted(data["commodity_group"].unique()), key="dist_group")
        sub = data[data["commodity_group"] == grp]
        fig = px.box(sub, x="item", y="prevailing_price", color_discrete_sequence=[GREEN])
        fig.update_layout(height=340, margin=dict(l=0, r=0, t=10, b=0),
                          xaxis_title=None, yaxis_title="Prevailing price (PHP)")
        st.plotly_chart(fig, width="stretch")
    with d2:
        if n_weeks > 1:
            idx = wide.apply(lambda s: s / s.dropna().iloc[0] * 100 if s.notna().any() else s)
            gi = idx.T.groupby(groups.reindex(idx.columns)).mean().T
            fig = px.line(gi.reset_index().melt("week", var_name="Group", value_name="Index"),
                          x="week", y="Index", color="Group")
            fig.update_layout(height=380, margin=dict(l=0, r=0, t=10, b=0),
                              yaxis_title="Price index (first week = 100)", xaxis_title=None,
                              legend=dict(orientation="h", y=-0.25, title=None))
            st.markdown("**Group price index over time**")
            st.plotly_chart(fig, width="stretch")
        else:
            st.info("Trend charts need more than one week of data.")

# ====================================================================== 2 ==
with tabs[1]:
    if not can_mine:
        st.info("Not enough history for data mining yet. Load more weekly records.")
    else:
        sub_cls, sub_fc = st.tabs(["Trend classification", "Price forecasting"])
        with sub_cls:
            if cls_error:
                st.error(cls_error)
            else:
                st.markdown(
                    f"Each commodity-week is labelled by the price change of the **following week**: "
                    f"**Rising** above +{threshold_pct:.1f}%, **Falling** below "
                    f"-{threshold_pct:.1f}%, otherwise **Stable**. Models learn from recent "
                    "price changes, volatility, price range and season, and are tested on the "
                    "most recent weeks only (no shuffling, so they cannot see the future).")
                a, b = st.columns([1, 2])
                with a:
                    lc = cls["label_counts"].reset_index()
                    lc.columns = ["Trend", "Rows"]
                    fig = px.bar(lc, x="Trend", y="Rows", color="Trend",
                                 color_discrete_map=TREND_COLORS)
                    fig.update_layout(height=300, margin=dict(l=0, r=0, t=30, b=0),
                                      title="Label distribution", showlegend=False)
                    st.plotly_chart(fig, width="stretch")
                with b:
                    st.markdown("**Model comparison on the test period**")
                    show_df(cls["metrics"].round(3).reset_index(), hide_index=True)
                    st.caption(
                        f"Train: {cls['train_period'][0]:%b %d, %Y} to {cls['train_period'][1]:%b %d, %Y} "
                        f"({cls['train_rows']:,} rows). Test: {cls['test_period'][0]:%b %d, %Y} to "
                        f"{cls['test_period'][1]:%b %d, %Y} ({cls['test_rows']:,} rows). "
                        f"Always guessing '{cls['majority_class']}' would score "
                        f"{cls['baseline_accuracy']:.1%} accuracy. Macro F1 treats the three "
                        "classes equally and is the main score.")
                m1, m2 = st.columns(2)
                with m1:
                    choice = st.selectbox("Confusion matrix for", list(cls["confusion"]),
                                          index=2)
                    cm = cls["confusion"][choice]
                    fig = px.imshow(cm, x=CLASSES, y=CLASSES, text_auto=True,
                                    color_continuous_scale=[[0, "#FFFFFF"], [1, GREEN]],
                                    labels=dict(x="Predicted", y="Actual", color="Rows"))
                    fig.update_layout(height=340, margin=dict(l=0, r=0, t=10, b=0),
                                      coloraxis_showscale=False)
                    st.plotly_chart(fig, width="stretch")
                with m2:
                    imp = cls["importance"].head(10).reset_index()
                    imp.columns = ["Feature", "Importance"]
                    fig = px.bar(imp, x="Importance", y="Feature", orientation="h",
                                 color_discrete_sequence=[GREEN])
                    fig.update_layout(height=340, margin=dict(l=0, r=0, t=40, b=0),
                                      title="What the Random Forest relies on",
                                      yaxis=dict(autorange="reversed"))
                    st.plotly_chart(fig, width="stretch")

        with sub_fc:
            f1, f2, f3 = st.columns([2, 1, 1])
            fc_item = f1.selectbox("Commodity", items,
                                   index=items.index("Tomato") if "Tomato" in items else 0)
            holdout = f2.slider("Test weeks", 4, 12, 8)
            series = clean_series(wide[fc_item])
            try:
                fc = run_forecast(series, horizon, holdout)
            except Exception as exc:  # noqa: BLE001
                st.error(str(exc))
                fc = None
            if fc:
                model_pick = f3.selectbox("Show forecast of", list(fc["forecasts"]),
                                          index=list(fc["forecasts"]).index(fc["best"]))
                st.markdown(f"**Model comparison on the last {holdout} weeks (held out)**")
                show_df(fc["metrics"].round(2).reset_index())
                pred, lo, hi = fc["forecasts"][model_pick]
                hist = series.tail(52)
                fig = go.Figure()
                fig.add_scatter(x=hist.index, y=hist, name="Actual", line=dict(color=GREEN))
                hp = fc["holdout_forecasts"].get(model_pick)
                if hp is not None:
                    fig.add_scatter(x=hp.index, y=hp, name="Test-period prediction",
                                    line=dict(color=GREY, dash="dot"))
                if lo is not None:
                    fig.add_scatter(x=list(pred.index) + list(pred.index[::-1]),
                                    y=list(hi) + list(lo[::-1]), fill="toself",
                                    fillcolor="rgba(217,146,30,.18)", line=dict(width=0),
                                    name="80% range", hoverinfo="skip")
                fig.add_scatter(x=pred.index, y=pred, name="Forecast",
                                line=dict(color=AMBER, width=3))
                fig.update_layout(height=380, margin=dict(l=0, r=0, t=10, b=0),
                                  yaxis_title=f"PHP per {units.get(fc_item, 'unit')}",
                                  legend=dict(orientation="h", y=-0.15))
                st.plotly_chart(fig, width="stretch")
                ft = pred.rename("Forecast (PHP)").reset_index()
                ft.columns = ["Week", "Forecast (PHP)"]
                ft["Change vs latest (%)"] = (ft["Forecast (PHP)"] / series.iloc[-1] - 1) * 100
                ft["Week"] = ft["Week"].dt.strftime("%b %d, %Y")
                show_df(ft.round(2))

# ====================================================================== 3 ==
with tabs[2]:
    st.subheader("Explore prices")
    all_groups = sorted(groups.unique())
    v1, v2, v3 = st.columns([1.2, 2, 1])
    sel_groups = v1.multiselect("Commodity group", all_groups, default=all_groups)
    pool = sorted(groups[groups.isin(sel_groups)].index)
    default_items = [i for i in ["Tomato", "Red Onion, Local", "Tilapia"] if i in pool] or pool[:3]
    sel_items = v2.multiselect("Commodities to compare", pool, default=default_items)
    price_col = v3.radio("Price shown", ["prevailing_price", "average_price", "low_price",
                                         "high_price"], format_func=lambda x: x.split("_")[0].title())
    w1, w2 = st.columns([3, 1])
    if n_weeks > 1:
        weeks = list(wide.index)
        start, end = w1.select_slider("Date range", options=weeks,
                                      value=(weeks[0], weeks[-1]),
                                      format_func=lambda d: f"{d:%b %d, %Y}")
    else:
        start = end = wide.index[0]
    rebase = w2.toggle("Rebase to 100", help="Compare commodities with very different price levels.")

    plot = data[data["item"].isin(sel_items) & (data["week"] >= start) & (data["week"] <= end)]
    if plot.empty:
        st.info("Select at least one commodity.")
    else:
        pdat = plot.pivot_table(index="week", columns="item", values=price_col, aggfunc="mean")
        if rebase:
            pdat = pdat / pdat.apply(lambda s: s.dropna().iloc[0]) * 100
        long = pdat.reset_index().melt("week", var_name="Commodity", value_name="Price")
        fig = px.line(long.dropna(), x="week", y="Price", color="Commodity", markers=n_weeks < 15)
        if len(sel_items) == 1 and not rebase:
            one = plot.sort_values("week")
            fig.add_scatter(x=list(one["week"]) + list(one["week"][::-1]),
                            y=list(one["high_price"]) + list(one["low_price"][::-1]),
                            fill="toself", fillcolor="rgba(31,111,91,.12)", line=dict(width=0),
                            name="Low-high range", hoverinfo="skip")
        fig.update_layout(height=400, margin=dict(l=0, r=0, t=10, b=0), xaxis_title=None,
                          yaxis_title="Index" if rebase else "PHP",
                          legend=dict(orientation="h", y=-0.15, title=None))
        st.plotly_chart(fig, width="stretch")

    if n_weeks >= 6 and sel_groups:
        sel_pool = [i for i in pool if wide[i].notna().sum() >= 6]
        chg = {}
        for i in sel_pool:
            s = clean_series(wide[i])
            if len(s) >= 5:
                chg[i] = (s.iloc[-1] / s.iloc[-5] - 1) * 100
        chg = pd.Series(chg).dropna()
        c1, c2 = st.columns(2)
        with c1:
            top = pd.concat([chg.nlargest(8), chg.nsmallest(8)]).drop_duplicates().sort_values()
            bd = top.reset_index()
            bd.columns = ["Commodity", "Change (%)"]
            bd["Direction"] = np.where(bd["Change (%)"] >= 0, "Up", "Down")
            fig = px.bar(bd, x="Change (%)", y="Commodity", orientation="h", color="Direction",
                         color_discrete_map={"Up": TREND_COLORS["Rising"], "Down": BLUE})
            fig.update_layout(height=430, margin=dict(l=0, r=0, t=40, b=0), showlegend=False,
                              title="Biggest 4-week price changes")
            st.plotly_chart(fig, width="stretch")
        with c2:
            wk = wide[sel_pool].apply(lambda s: clean_series(s).reindex(wide.index)).pct_change() * 100
            vol_rank = wk.tail(12).std().nlargest(20).index
            hm = wk.tail(12)[vol_rank].T
            fig = go.Figure(go.Heatmap(z=hm.values, x=[f"{d:%b %d}" for d in hm.columns],
                                       y=list(hm.index), zmid=0, colorscale="RdBu_r",
                                       zmin=-20, zmax=20,
                                       colorbar=dict(title="% change")))
            fig.update_layout(height=430, margin=dict(l=0, r=0, t=40, b=0),
                              title="Weekly change, 20 most volatile commodities",
                              yaxis=dict(autorange="reversed"))
            st.plotly_chart(fig, width="stretch")

    with st.expander("Drill down: group, commodity, weekly records", expanded=False):
        dg = st.selectbox("Group", all_groups, key="drill_group")
        gi = sorted(groups[groups == dg].index)
        rows = []
        for i in gi:
            s = clean_series(wide[i])
            rows.append({"Commodity": i, "Unit": units.get(i, ""),
                         "Latest (PHP)": s.iloc[-1],
                         "4-week change (%)": (s.iloc[-1] / s.iloc[-5] - 1) * 100 if len(s) >= 5 else np.nan,
                         "Weeks recorded": int(wide[i].notna().sum())})
        show_df(pd.DataFrame(rows).round(2))
        di = st.selectbox("Commodity", gi, key="drill_item")
        rec = (data[data["item"] == di][["date", "unit", "low_price", "high_price",
                                          "prevailing_price", "average_price"]]
               .sort_values("date", ascending=False))
        show_df(rec, height=260)

# ====================================================================== 4 ==
with tabs[3]:
    st.subheader("What the numbers mean")
    ipick = st.selectbox("Commodity to interpret", sorted(groups.index), key="interp_item",
                         index=sorted(groups.index).index("Tomato") if "Tomato" in groups.index else 0)
    if wide[ipick].notna().sum() >= 6:
        stt = item_stats(wide[ipick])
        vols = [item_stats(wide[i])["volatility_12w"] for i in groups.index
                if wide[i].notna().sum() >= 20]
        vol_ref = float(np.nanmedian(vols)) if vols else 0.02
        st.markdown(describe_item(ipick, units.get(ipick, ""), stt, vol_ref))
    else:
        st.info("This commodity has too few weekly records to describe.")

    if can_mine and cls is not None:
        st.markdown("**Reading the classification results**")
        best = cls["metrics"]["F1 (macro)"].idxmax()
        row = cls["metrics"].loc[best]
        beats = row["Accuracy"] > cls["baseline_accuracy"]
        st.markdown(
            f"On the most recent weeks held out for testing, **{best}** scored the highest macro "
            f"F1 ({row['F1 (macro)']:.2f}) with {row['Accuracy']:.0%} accuracy. Always predicting "
            f"'{cls['majority_class']}' would be right {cls['baseline_accuracy']:.0%} of the time. "
            + ("The model beats this simple rule, so it adds information beyond the typical "
               "week." if beats else
               "The model's accuracy is below this simple rule because it is built to catch the "
               "less common Rising and Falling weeks, so use its alerts as a prompt to check "
               "prices, not as a certainty.")
            + " The features it relies on most: "
            + ", ".join(f"`{f}`" for f in cls["importance"].head(3).index) + ".")
        if predicted is not None and len(predicted):
            counts = predicted["predicted_trend"].value_counts()
            st.markdown("**Expected next-week trend across commodities (Random Forest)**: "
                        + ", ".join(f"{counts.get(c, 0)} {c.lower()}" for c in CLASSES) + ".")
    elif cls_error:
        st.warning(cls_error)

    if can_mine:
        st.markdown("**Biggest recent movers**")
        mv = {}
        for i in items:
            s = clean_series(wide[i])
            if len(s) >= 5:
                mv[i] = (s.iloc[-1] / s.iloc[-5] - 1) * 100
        mv = pd.Series(mv).dropna().sort_values()
        m1, m2 = st.columns(2)
        m1.markdown("Largest 4-week increases")
        show_df(mv.tail(5).iloc[::-1].round(1).rename("4-week change (%)").reset_index()
                .rename(columns={"index": "Commodity", "item": "Commodity"}))
        m2.markdown("Largest 4-week decreases")
        show_df(mv.head(5).round(1).rename("4-week change (%)").reset_index()
                .rename(columns={"index": "Commodity", "item": "Commodity"}))

    with st.expander("How to use these findings, and their limits"):
        st.markdown(
            "- Forecasts and trend labels are statistical estimates from past weekly prices. "
            "They cannot see sudden shocks such as typhoons, supply disruptions or policy changes.\n"
            "- Commodities with few recorded weeks, or a single quoted price (no variation), "
            "are not modelled.\n"
            "- Use the results to decide **where to look first**. Confirm with vendors, suppliers "
            "and the market administrator before taking action.\n"
            "- One market is covered. Results do not describe other municipalities.")

# ====================================================================== 5 ==
with tabs[4]:
    if not can_mine:
        st.info("Decision support needs enough weekly history. Load more records first.")
    else:
        st.subheader("Which commodities need attention")
        d1, d2 = st.columns(2)
        rise_th = d1.slider("Alert when expected rise reaches (%)", 5, 30, 10) / 100
        vol_pct = d2.slider("'Volatile' means top (% of commodities)", 5, 50, 25)
        vol_pctile = 100 - vol_pct
        prio = run_priority(wide, groups, units, tuple(items), predicted, horizon,
                            rise_th, vol_pctile)
        if prio.empty:
            st.info("No commodity has enough history to score.")
        else:
            counts = prio["Alert level"].value_counts()
            mc = st.columns(4)
            for col, lvl in zip(mc, ["High", "Medium", "Watch (falling)", "Low"]):
                col.metric(lvl, int(counts.get(lvl, 0)))
            levels = st.multiselect("Show alert levels", list(ALERT_COLORS),
                                    default=["High", "Medium", "Watch (falling)"])
            view = prio[prio["Alert level"].isin(levels)]
            fcol = f"Forecast change, {horizon} wk (%)"
            try:
                styled = (view.round(2).style.map(
                    lambda v: f"color:{ALERT_COLORS.get(v, '#000')};font-weight:600",
                    subset=["Alert level"]))
                st.dataframe(styled, width="stretch", hide_index=True, height=380)
            except Exception:  # noqa: BLE001
                show_df(view.round(2), height=380)
            if not view.empty:
                top = view.head(12)
                fig = px.bar(top, x=fcol, y="Commodity", orientation="h", color="Alert level",
                             color_discrete_map=ALERT_COLORS)
                fig.update_layout(height=max(300, 28 * len(top) + 80),
                                  margin=dict(l=0, r=0, t=40, b=0),
                                  title=f"Expected price change over {horizon} weeks (%)",
                                  yaxis=dict(autorange="reversed"), legend_title=None)
                st.plotly_chart(fig, width="stretch")
            st.markdown("**Suggested actions by alert level**")
            for lvl, txt in prio.drop_duplicates("Alert level").set_index("Alert level")[
                    "Recommended action"].items():
                st.markdown(f"- **{lvl}**: {txt}")
            st.caption("Intended users: Municipal Agriculture Office, Public Market Administrator "
                       "and the Local Price Coordinating Council. Alerts are decision aids; "
                       "officials make the final call.")

# ====================================================================== 6 ==
with tabs[5]:
    st.subheader("Download reports")
    if not can_mine:
        st.info("Reports need enough weekly history. You can still download the cleaned data.")
        st.download_button("Cleaned price data (CSV)",
                           data.drop(columns=["week"]).to_csv(index=False).encode("utf-8"),
                           "cleaned_prices.csv", "text/csv")
    else:
        prio = run_priority(wide, groups, units, tuple(items), predicted, horizon,
                            0.10, 75) if "prio" not in globals() else prio
        fcol = f"Forecast change, {horizon} wk (%)"
        if cls is not None:
            best = cls["metrics"]["F1 (macro)"].idxmax()
            cls_text = (f"Best model on the test period: {best} (macro F1 "
                        f"{cls['metrics'].loc[best, 'F1 (macro)']:.2f}, accuracy "
                        f"{cls['metrics'].loc[best, 'Accuracy']:.0%}). Always predicting "
                        f"'{cls['majority_class']}' scores {cls['baseline_accuracy']:.0%}.")
        else:
            cls_text = "Classification could not be run: " + (cls_error or "")
        rising = int((prio[fcol] >= 10).sum()) if not prio.empty else 0
        fc_text = (f"Over the next {horizon} weeks, {rising} of {len(prio)} modelled commodities "
                   "are expected to rise by 10% or more (damped-trend exponential smoothing).")
        meta = {"start": wide.index.min(), "end": wide.index.max(), "weeks": n_weeks,
                "items": len(items)}
        md = build_markdown(meta, prio, cls_text, fc_text, is_demo)
        b = st.columns(4)
        b[0].download_button("Priority table (CSV)", prio.to_csv(index=False).encode("utf-8"),
                             "priority_commodities.csv", "text/csv")
        b[1].download_button("Summary report (HTML)", markdown_to_html(md).encode("utf-8"),
                             "price_monitoring_report.html", "text/html")
        b[2].download_button("Summary report (Markdown)", md.encode("utf-8"),
                             "price_monitoring_report.md", "text/markdown")
        b[3].download_button("Cleaned price data (CSV)",
                             data.drop(columns=["week"]).to_csv(index=False).encode("utf-8"),
                             "cleaned_prices.csv", "text/csv")
        with st.expander("Preview the summary report", expanded=True):
            st.markdown(md)
