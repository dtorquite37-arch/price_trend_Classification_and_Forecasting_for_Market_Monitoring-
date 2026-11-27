"""Synthetic DEMO price history.

IMPORTANT: this is NOT real market data. It is generated so the dashboard can
be demonstrated before the real weekly records are released by the monitoring
office. The final week of every series is anchored on the real prices from the
June 18, 2026 San Francisco Public Market Bantay Presyo form; every earlier
week is simulated. Never report results from this data as findings.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# (weekly volatility, seasonal amplitude, seasonal phase in weeks)
GROUP_PARAMS = {
    "Imported Commercial Rice": (0.006, 0.01, 10),
    "Local Commercial Rice": (0.006, 0.015, 10),
    "Corn": (0.012, 0.03, 20),
    "Legumes": (0.015, 0.04, 20),
    "Fish": (0.02, 0.04, 30),
    "Livestock Meat Products": (0.008, 0.02, 45),
    "Poultry Meat Products": (0.010, 0.02, 45),
    "Poultry Eggs": (0.010, 0.025, 45),
    "Lowland Vegetables": (0.040, 0.10, 35),
    "Highland Vegetables": (0.035, 0.08, 15),
    "Spices": (0.040, 0.07, 25),
    "Fruits": (0.030, 0.07, 28),
    "Rootcrops": (0.020, 0.04, 12),
    "Other Basic Commodities": (0.006, 0.01, 5),
}
DEFAULT_PARAMS = (0.02, 0.03, 20)


def generate_demo(sample: pd.DataFrame, weeks: int = 104, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    food = sample[sample["item_type"] == "Food"].copy()
    end = pd.to_datetime(food["date"]).max()
    dates = pd.DatetimeIndex([end - pd.Timedelta(days=7 * i) for i in range(weeks - 1, -1, -1)])
    woy = dates.isocalendar().week.to_numpy().astype(float)

    out = []
    for _, row in food.iterrows():
        vol, amp, phase = GROUP_PARAMS.get(row["commodity_group"], DEFAULT_PARAMS)
        n = len(dates)
        ret = np.zeros(n)
        x = np.zeros(n)
        for t in range(1, n):
            ret[t] = 0.3 * ret[t - 1] + vol * rng.standard_normal()
            x[t] = 0.93 * x[t - 1] + ret[t]
        seas = amp * np.sin(2 * np.pi * (woy - phase) / 52.0)
        logp = x + seas
        logp += np.log(row["prevailing_price"]) - logp[-1]
        step = 0.25 if row["unit"] == "pc" else 0.5
        prev = np.round(np.exp(logp) / step) * step
        prev[-1] = row["prevailing_price"]  # anchor on the real June 18 value
        prev = np.clip(prev, step, None)

        lo_r = row["low_price"] / row["prevailing_price"]
        hi_r = row["high_price"] / row["prevailing_price"]
        lo_noise = 1 - (1 - lo_r) * rng.uniform(0.6, 1.4, n)
        hi_noise = 1 + (hi_r - 1) * rng.uniform(0.6, 1.4, n)
        low = np.round(prev * np.minimum(lo_noise, 1) / step) * step
        high = np.round(prev * np.maximum(hi_noise, 1) / step) * step
        low[-1], high[-1] = row["low_price"], row["high_price"]
        avg = np.round((low + high + prev) / 3, 2)
        avg[-1] = row["average_price"]

        keep = np.ones(n, dtype=bool)
        if row["commodity_group"] in ("Lowland Vegetables", "Highland Vegetables",
                                     "Fruits", "Fish", "Spices"):
            keep = rng.random(n) > 0.04  # a few "not available" weeks
        keep[-1] = True

        for i in np.where(keep)[0]:
            out.append((dates[i].date().isoformat(), row["commodity_group"], row["commodity"],
                        row["specification"], row["unit"], low[i], high[i], prev[i], avg[i]))

    cols = ["date", "commodity_group", "commodity", "specification", "unit",
            "low_price", "high_price", "prevailing_price", "average_price"]
    demo = pd.DataFrame(out, columns=cols)
    demo["item_type"] = "Food"
    demo["data_source"] = "DEMO-SYNTHETIC"
    return demo
