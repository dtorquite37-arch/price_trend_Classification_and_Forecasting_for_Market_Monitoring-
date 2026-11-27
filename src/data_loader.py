"""Loading, validating and reshaping Bantay Presyo price records."""
from __future__ import annotations

import numpy as np
import pandas as pd

REQUIRED = ["date", "commodity", "prevailing_price"]
NUMERIC = ["low_price", "high_price", "prevailing_price", "average_price"]
TEXT_DEFAULTS = {
    "commodity_group": "Uncategorized",
    "specification": "",
    "unit": "",
    "item_type": "Food",
}


def load_prices(src) -> pd.DataFrame:
    """Read a long-format price CSV and return a clean DataFrame.

    Required columns: date, commodity, prevailing_price.
    Optional: commodity_group, specification, unit, low_price, high_price,
    average_price, item_type.
    """
    df = pd.read_csv(src, encoding="utf-8-sig")
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]

    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(
            "Missing required column(s): " + ", ".join(missing)
            + ". Expected at least: date, commodity, prevailing_price."
        )

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"])

    for col in NUMERIC:
        if col not in df.columns:
            df[col] = np.nan
        df[col] = pd.to_numeric(df[col], errors="coerce")
    for col, default in TEXT_DEFAULTS.items():
        if col not in df.columns:
            df[col] = default
        df[col] = df[col].fillna(default).astype(str).str.strip()
    df["commodity"] = df["commodity"].astype(str).str.strip()

    # Blank prices mean "not available during monitoring" -> not a record.
    df = df.dropna(subset=["prevailing_price"])
    df = df[df["prevailing_price"] > 0].copy()
    if df.empty:
        raise ValueError("No valid price rows were found in the file.")

    # Fill missing low/high/average so the range charts always work.
    df["low_price"] = df["low_price"].fillna(df["prevailing_price"])
    df["high_price"] = df["high_price"].fillna(df["prevailing_price"])
    df["average_price"] = df["average_price"].fillna(df["prevailing_price"])

    # A unique, readable item name (commodity names can repeat across groups).
    dup = df.groupby("commodity")["commodity_group"].transform("nunique") > 1
    df["item"] = np.where(
        dup, df["commodity"] + " (" + df["commodity_group"] + ")", df["commodity"]
    )
    spec_dup = df.groupby("item")["specification"].transform("nunique") > 1
    df["item"] = np.where(
        spec_dup & (df["specification"] != ""),
        df["item"] + " - " + df["specification"],
        df["item"],
    )

    # One monitoring week = Monday-start week of the record date.
    df["week"] = df["date"].dt.to_period("W").dt.start_time
    df["price_range"] = (df["high_price"] - df["low_price"]).round(2)
    return df.sort_values(["item", "week"]).reset_index(drop=True)


def weekly_panel(df: pd.DataFrame, value: str = "prevailing_price") -> pd.DataFrame:
    """Wide table: one row per week (complete weekly index), one column per item."""
    wide = df.pivot_table(index="week", columns="item", values=value, aggfunc="mean")
    full = pd.date_range(wide.index.min(), wide.index.max(), freq="7D")
    wide = wide.reindex(full)
    wide.index.name = "week"
    return wide


def item_groups(df: pd.DataFrame) -> pd.Series:
    """Map item -> commodity group."""
    return df.drop_duplicates("item").set_index("item")["commodity_group"]


def availability(wide: pd.DataFrame) -> pd.Series:
    """Share of weeks (0-100) in which each item had a recorded price."""
    return (wide.notna().mean() * 100).sort_values()


def eligible_items(wide: pd.DataFrame, min_availability: float = 80.0,
                   min_weeks: int = 20) -> list[str]:
    avail = availability(wide)
    ok = avail[avail >= min_availability].index
    ok = [c for c in ok if wide[c].notna().sum() >= min_weeks]
    return sorted(ok)


def clean_series(s: pd.Series, limit: int = 2) -> pd.Series:
    """Weekly series with short gaps (<= limit weeks) interpolated."""
    s = s.copy()
    s.index = pd.DatetimeIndex(s.index, freq="7D")
    return s.interpolate(limit=limit, limit_area="inside").dropna()
