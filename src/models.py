"""Data mining models: trend classification and price forecasting."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from .features import CLASSES, model_matrix

# --------------------------------------------------------------------------
# Classification
# --------------------------------------------------------------------------

def _make_models(seed: int):
    return {
        "Logistic Regression (baseline)": make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=2000, class_weight="balanced")),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=5, min_samples_leaf=20, class_weight="balanced",
            random_state=seed),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=8, min_samples_leaf=5,
            class_weight="balanced_subsample", n_jobs=-1, random_state=seed),
    }


def train_classifiers(sup: pd.DataFrame, test_frac: float = 0.25, seed: int = 42) -> dict:
    """Chronological train/test split (no shuffling -> no future leakage)."""
    labelled = sup.dropna(subset=["target"] + ["change_lag4", "volatility_4w",
                                               "price_vs_8w_avg"]).copy()
    if labelled.empty:
        raise ValueError("Not enough history to build training rows.")
    weeks = np.sort(labelled["week"].unique())
    cut = weeks[int(len(weeks) * (1 - test_frac))]
    gap = cut - pd.Timedelta(days=7)  # drop 1 week so labels cannot peek into test
    train = labelled[labelled["week"] < gap]
    test = labelled[labelled["week"] >= cut]
    if train["target"].nunique() < 2:
        raise ValueError("Training data has only one trend class. Lower the "
                         "'stable' threshold or add more weeks of data.")
    if test.empty:
        raise ValueError("Not enough weeks for a test period.")

    X_train, gcols = model_matrix(train)
    X_test, _ = model_matrix(test, gcols)
    y_train, y_test = train["target"], test["target"]

    majority = y_train.value_counts().idxmax()
    baseline_acc = float((y_test == majority).mean())

    results, fitted, cms = [], {}, {}
    for name, model in _make_models(seed).items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        results.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, pred),
            "Precision (macro)": precision_score(y_test, pred, average="macro", zero_division=0),
            "Recall (macro)": recall_score(y_test, pred, average="macro", zero_division=0),
            "F1 (macro)": f1_score(y_test, pred, average="macro", zero_division=0),
        })
        cms[name] = confusion_matrix(y_test, pred, labels=CLASSES)
        fitted[name] = model

    rf = fitted["Random Forest"]
    importance = pd.Series(rf.feature_importances_, index=X_train.columns)
    importance = importance.sort_values(ascending=False)

    return {
        "metrics": pd.DataFrame(results).set_index("Model"),
        "confusion": cms,
        "models": fitted,
        "group_columns": gcols,
        "importance": importance,
        "baseline_accuracy": baseline_acc,
        "majority_class": majority,
        "train_rows": len(train), "test_rows": len(test),
        "train_period": (train["week"].min(), train["week"].max()),
        "test_period": (test["week"].min(), test["week"].max()),
        "label_counts": labelled["target"].value_counts().reindex(CLASSES).fillna(0).astype(int),
    }


def predict_latest(sup: pd.DataFrame, result: dict, model_name: str = "Random Forest") -> pd.DataFrame:
    """Predicted trend class for the most recent week of every item."""
    latest = sup.sort_values("week").groupby("item").tail(1).copy()
    latest = latest.dropna(subset=["change_lag4", "volatility_4w", "price_vs_8w_avg"])
    if latest.empty:
        return pd.DataFrame(columns=["item", "predicted_trend", "confidence"])
    X, _ = model_matrix(latest, result["group_columns"])
    model = result["models"][model_name]
    pred = model.predict(X)
    proba = model.predict_proba(X).max(axis=1)
    return pd.DataFrame({"item": latest["item"].to_numpy(), "predicted_trend": pred,
                         "confidence": proba})


# --------------------------------------------------------------------------
# Forecasting
# --------------------------------------------------------------------------

def _fit_forecast(name: str, train: pd.Series, h: int):
    """Return (forecast Series, lower, upper) for h steps ahead."""
    idx = pd.date_range(train.index[-1] + pd.Timedelta(days=7), periods=h, freq="7D")
    lower = upper = None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if name == "Naive (last price)":
            fc = np.repeat(train.iloc[-1], h)
        elif name == "Seasonal naive (52 wk)":
            if len(train) < 52 + h:
                raise ValueError("need more than a year of weeks")
            fc = np.array([train.iloc[len(train) - 52 + (i % 52)] for i in range(h)])
        elif name == "ARIMA(1,1,1)":
            try:
                res = ARIMA(train.to_numpy(), order=(1, 1, 1)).fit()
            except Exception:
                res = ARIMA(train.to_numpy(), order=(0, 1, 1)).fit()
            f = res.get_forecast(h)
            fc = np.asarray(f.predicted_mean)
            ci = np.asarray(f.conf_int(alpha=0.2))
            lower, upper = ci[:, 0], ci[:, 1]
        elif name == "Holt-Winters (damped trend)":
            seasonal = "add" if len(train) >= 104 else None
            res = ExponentialSmoothing(
                train.to_numpy(), trend="add", damped_trend=True,
                seasonal=seasonal, seasonal_periods=52 if seasonal else None,
                initialization_method="estimated").fit()
            fc = np.asarray(res.forecast(h))
        else:
            raise ValueError(name)
    fc = pd.Series(np.clip(fc, 0, None), index=idx)
    if lower is not None:
        lower = pd.Series(np.clip(lower, 0, None), index=idx)
        upper = pd.Series(np.clip(upper, 0, None), index=idx)
    return fc, lower, upper


FORECAST_MODELS = ["Naive (last price)", "Seasonal naive (52 wk)", "ARIMA(1,1,1)",
                   "Holt-Winters (damped trend)"]


def _scores(actual: np.ndarray, pred: np.ndarray) -> dict:
    err = actual - pred
    return {"MAE": float(np.mean(np.abs(err))),
            "RMSE": float(np.sqrt(np.mean(err ** 2))),
            "MAPE (%)": float(np.mean(np.abs(err) / np.abs(actual)) * 100)}


def evaluate_and_forecast(series: pd.Series, horizon: int = 4, holdout: int = 8) -> dict:
    """Hold out the last `holdout` weeks to score each model, then refit on all
    data and forecast `horizon` weeks ahead."""
    if len(series) < holdout + 20:
        raise ValueError(f"Need at least {holdout + 20} weekly points; found {len(series)}.")
    train, test = series.iloc[:-holdout], series.iloc[-holdout:]
    rows, forecasts, holdout_fc = [], {}, {}
    for name in FORECAST_MODELS:
        try:
            pred, _, _ = _fit_forecast(name, train, holdout)
            rows.append({"Model": name, **_scores(test.to_numpy(), pred.to_numpy())})
            holdout_fc[name] = pred
            fc, lo, hi = _fit_forecast(name, series, horizon)
            forecasts[name] = (fc, lo, hi)
        except Exception:
            continue
    if not rows:
        raise ValueError("No forecasting model could be fitted for this series.")
    metrics = pd.DataFrame(rows).set_index("Model").sort_values("MAPE (%)")
    return {"metrics": metrics, "best": metrics.index[0], "forecasts": forecasts,
            "holdout_forecasts": holdout_fc, "test": test, "train": train}


def quick_forecast_change(series: pd.Series, horizon: int = 4) -> float:
    """Fast % change forecast (damped-trend exponential smoothing, no seasonality)
    used to rank every commodity on the Decision Support tab."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = ExponentialSmoothing(
                series.to_numpy(), trend="add", damped_trend=True,
                initialization_method="estimated").fit()
            fc = float(np.asarray(res.forecast(horizon))[-1])
        return max(fc, 0.0) / float(series.iloc[-1]) - 1
    except Exception:
        return float("nan")
