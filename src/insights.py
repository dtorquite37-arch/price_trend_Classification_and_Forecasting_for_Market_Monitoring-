"""Plain-language interpretation and decision-support rules."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data_loader import clean_series
from .models import quick_forecast_change

MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]


def item_stats(series: pd.Series) -> dict:
    s = clean_series(series)
    pct = s.pct_change()
    last = s.iloc[-1]
    ago4 = s.iloc[-5] if len(s) >= 5 else s.iloc[0]
    out = {
        "latest": float(last),
        "week": s.index[-1],
        "change_1w": float(pct.iloc[-1]) if len(pct) > 1 else float("nan"),
        "change_4w": float(last / ago4 - 1),
        "volatility_12w": float(pct.tail(12).std()) if len(pct) > 3 else float("nan"),
        "min": float(s.min()), "max": float(s.max()), "mean": float(s.mean()),
        "n_weeks": int(len(s)),
    }
    if len(s) >= 52:
        idx = s.groupby(s.index.month).mean() / s.mean()
        out["peak_month"] = MONTHS[int(idx.idxmax()) - 1]
        out["low_month"] = MONTHS[int(idx.idxmin()) - 1]
        out["seasonal_swing"] = float(idx.max() - idx.min())
    return out


def describe_item(item: str, unit: str, stats: dict, volatility_ref: float) -> str:
    d = stats["change_4w"]
    direction = "up" if d > 0.005 else "down" if d < -0.005 else "about the same"
    text = (f"**{item}** was last recorded at **PHP {stats['latest']:,.2f}/{unit or 'unit'}** "
            f"(week of {stats['week']:%b %d, %Y}). Over the last four weeks the price moved "
            f"{direction}" + (f" by {abs(d) * 100:.1f}%." if direction != "about the same" else "."))
    if not np.isnan(stats["volatility_12w"]):
        level = "higher" if stats["volatility_12w"] > volatility_ref * 1.25 else \
                "lower" if stats["volatility_12w"] < volatility_ref * 0.75 else "similar"
        text += (f" Weekly price swings (typical change {stats['volatility_12w'] * 100:.1f}%) "
                 f"are {level} than the market-wide median.")
    if "peak_month" in stats:
        text += (f" Historically prices tend to peak around **{stats['peak_month']}** and be "
                 f"lowest around **{stats['low_month']}** (seasonal swing about "
                 f"{stats['seasonal_swing'] * 100:.0f}% of the average price).")
    else:
        text += " Less than one year of history is available, so seasonality cannot be assessed yet."
    return text


def priority_table(wide: pd.DataFrame, groups: pd.Series, units: pd.Series, items: list[str],
                   predicted: pd.DataFrame | None, horizon: int, rise_th: float,
                   vol_pctile: float) -> pd.DataFrame:
    rows = []
    for item in items:
        s = clean_series(wide[item])
        if len(s) < 20:
            continue
        pct = s.pct_change()
        rows.append({
            "Commodity": item,
            "Group": groups.get(item, ""),
            "Unit": units.get(item, ""),
            "Latest price (PHP)": float(s.iloc[-1]),
            "4-week change (%)": float(s.iloc[-1] / s.iloc[-5] - 1) * 100,
            f"Forecast change, {horizon} wk (%)": quick_forecast_change(s, horizon) * 100,
            "Volatility, 12 wk (%)": float(pct.tail(12).std()) * 100,
        })
    tbl = pd.DataFrame(rows)
    if tbl.empty:
        return tbl
    if predicted is not None and not predicted.empty:
        tbl = tbl.merge(predicted.rename(columns={"item": "Commodity",
                                                  "predicted_trend": "Next-week trend (model)"})
                        [["Commodity", "Next-week trend (model)"]], on="Commodity", how="left")
    fcol = f"Forecast change, {horizon} wk (%)"
    vol_cut = tbl["Volatility, 12 wk (%)"].quantile(vol_pctile / 100)
    th = rise_th * 100

    def level(r):
        f, c4, v = r[fcol], r["4-week change (%)"], r["Volatility, 12 wk (%)"]
        f = 0 if pd.isna(f) else f
        if f >= th or (c4 >= th and v >= vol_cut):
            return "High"
        if f >= th / 2 or c4 >= th / 2 or v >= vol_cut:
            return "Medium"
        if f <= -th:
            return "Watch (falling)"
        return "Low"

    tbl["Alert level"] = tbl.apply(level, axis=1)
    tbl["Recommended action"] = tbl["Alert level"].map(ACTIONS)
    order = {"High": 0, "Medium": 1, "Watch (falling)": 2, "Low": 3}
    tbl["_o"] = tbl["Alert level"].map(order)
    tbl = tbl.sort_values(["_o", fcol], ascending=[True, False]).drop(columns="_o")
    return tbl.reset_index(drop=True)


ACTIONS = {
    "High": "Prioritize for price monitoring this week; verify with vendors and suppliers, "
            "and refer to the market administrator / LPCC for possible intervention.",
    "Medium": "Keep under close watch; re-check next weekly record and confirm the cause "
              "(supply, weather, demand).",
    "Watch (falling)": "Prices are expected to drop; inform local producers and check if farm-gate "
                       "prices are affected.",
    "Low": "Routine monitoring only.",
}
