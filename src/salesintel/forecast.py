"""Monthly revenue forecasting with a backtest against a seasonal-naive baseline."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing


def mape(y, p) -> float:
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float(np.mean(np.abs((y - p) / y)) * 100)


def seasonal_naive(train: pd.Series, h: int, m: int = 12) -> np.ndarray:
    return np.array([train.iloc[-m + (i % m)] for i in range(h)])


def fit_hw(train: pd.Series, seasonal: str = "add") -> ExponentialSmoothing:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return ExponentialSmoothing(train, trend="add", damped_trend=True, seasonal=seasonal,
                                    seasonal_periods=12, initialization_method="estimated").fit()


def backtest(series: pd.Series, holdout: int = 6) -> dict:
    train, test = series.iloc[:-holdout], series.iloc[-holdout:]
    hw = fit_hw(train).forecast(holdout)
    naive = seasonal_naive(train, holdout)
    return {"holdout_months": holdout, "holt_winters_mape": round(mape(test, hw), 2),
            "seasonal_naive_mape": round(mape(test, naive), 2),
            "beats_baseline": bool(mape(test, hw) < mape(test, naive))}


def forecast(series: pd.Series, horizon: int = 6) -> pd.DataFrame:
    """Forecast with an approximate 80% interval from in-sample residual spread (a rough guide, not exact)."""
    fit = fit_hw(series)
    pred = fit.forecast(horizon)
    sigma = float(np.std(fit.resid, ddof=1))
    z = 1.2816
    width = z * sigma * np.sqrt(np.arange(1, horizon + 1))
    return pd.DataFrame({"month": pred.index, "forecast": pred.values.round(2),
                         "lower_80": (pred.values - width).round(2), "upper_80": (pred.values + width).round(2)})
