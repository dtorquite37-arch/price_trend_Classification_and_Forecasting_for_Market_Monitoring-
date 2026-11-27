"""Feature engineering and trend labels for the classification model."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data_loader import clean_series

CLASSES = ["Falling", "Stable", "Rising"]
LAGS = 4


def label_change(pct: float, threshold: float) -> str | float:
    if pd.isna(pct):
        return np.nan
    if pct > threshold:
        return "Rising"
    if pct < -threshold:
        return "Falling"
    return "Stable"


def build_supervised(wide: pd.DataFrame, groups: pd.Series, range_wide: pd.DataFrame,
                     items: list[str], threshold: float) -> pd.DataFrame:
    """One row per (item, week). Target = trend class of NEXT week's price change.

    threshold is a fraction (0.03 = 3%). Rows for the latest week have no
    target (it is unknown) and are kept so the model can score them.
    """
    frames = []
    for item in items:
        s = clean_series(wide[item])
        if len(s) < LAGS + 10:
            continue
        pct = s.pct_change()
        f = pd.DataFrame(index=s.index)
        for k in range(LAGS):
            f[f"change_lag{k + 1}"] = pct.shift(k)
        f["avg_change_4w"] = pct.rolling(4).mean()
        f["volatility_4w"] = pct.rolling(4).std()
        f["price_vs_8w_avg"] = s / s.rolling(8).mean() - 1
        rng = (range_wide[item].reindex(s.index) if item in range_wide else 0)
        f["price_range_pct"] = (rng / s).fillna(0)
        f["month"] = s.index.month
        f["week_of_year"] = s.index.isocalendar().week.astype(int).to_numpy()
        f["next_change"] = s.shift(-1) / s - 1
        f["item"] = item
        f["group"] = groups.get(item, "Uncategorized")
        frames.append(f)
    if not frames:
        return pd.DataFrame()
    sup = pd.concat(frames)
    sup.index.name = "week"
    sup = sup.reset_index()
    sup["target"] = sup["next_change"].apply(lambda v: label_change(v, threshold))
    return sup


FEATURE_COLUMNS = [
    "change_lag1", "change_lag2", "change_lag3", "change_lag4",
    "avg_change_4w", "volatility_4w", "price_vs_8w_avg",
    "price_range_pct", "month", "week_of_year",
]


def model_matrix(sup: pd.DataFrame, group_cols: list[str] | None = None):
    """Numeric feature matrix (+ one-hot commodity group)."""
    X = sup[FEATURE_COLUMNS].copy()
    dummies = pd.get_dummies(sup["group"], prefix="group", dtype=float)
    if group_cols is not None:
        dummies = dummies.reindex(columns=group_cols, fill_value=0.0)
    X = pd.concat([X, dummies], axis=1)
    return X, list(dummies.columns)
