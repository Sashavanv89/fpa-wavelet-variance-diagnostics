"""
Public Legacy FP&A Baselines (`baselines.py`).

All three baselines run strictly causally (fit on x[:t] ONLY to forecast month t)
so benchmark comparisons against Tool 2 (`causal_monitor.py`) have zero look-ahead:

  1. holt_winters_causal     : Additive Holt-Winters Exponential Smoothing
                               (1-step expanding refit + prior residual sigma).
  2. stl_trailing_ma_causal  : Classical non-robust STL decomposition + 3-month
                               trailing moving average of the deseasonalized trend.
  3. static_materiality_yoy  : Standard corporate FP&A ±5% YoY variance threshold
                               (compares actual[t] against actual[t - 12]).
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.seasonal import STL


def _expanding_prior_std(errors: list[float], min_obs: int = 12, window: int = 24) -> float:
    """Classical sample std strictly over prior innovations (excludes current month)."""
    if len(errors) < min_obs:
        return float("nan")
    tail = np.asarray(errors[-window:], dtype=np.float64)
    return float(np.std(tail, ddof=1))


def holt_winters_causal(
    x: np.ndarray,
    months: np.ndarray | None = None,
    warmup: int = 24,
    seasonal_periods: int = 12,
    alarm_z: float = 3.0,
) -> pd.DataFrame:
    """Strictly causal 1-step-ahead additive Holt-Winters monitor."""
    arr = np.asarray(x, dtype=np.float64)
    n = arr.size
    m_arr = (np.arange(n) % 12) + 1 if months is None else np.asarray(months, dtype=np.int64)

    expected = np.full(n, np.nan)
    innov = np.full(n, np.nan)
    sigma_arr = np.full(n, np.nan)
    z_arr = np.full(n, np.nan)
    alarm = np.zeros(n, dtype=bool)
    prior_errors: list[float] = []

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for t in range(warmup, n):
            hist = arr[:t]
            try:
                model = ExponentialSmoothing(
                    hist,
                    trend="add",
                    seasonal="add",
                    seasonal_periods=seasonal_periods,
                    initialization_method="estimated",
                ).fit(optimized=True)
            except Exception:
                model = ExponentialSmoothing(
                    hist,
                    trend="add",
                    seasonal="add",
                    seasonal_periods=seasonal_periods,
                    initialization_method="heuristic",
                ).fit(optimized=True)

            pred = float(model.forecast(1)[0])
            err = float(arr[t] - pred)

            # Bootstrap innovation sigma with in-sample warmup residuals initially
            if len(prior_errors) < 12:
                base_resid = np.asarray(model.resid, dtype=np.float64)
                sig = float(np.std(base_resid, ddof=1)) if base_resid.size > 2 else float("nan")
            else:
                sig = _expanding_prior_std(prior_errors, min_obs=12, window=24)

            z_t = (err / sig) if (np.isfinite(sig) and sig > 0.0) else 0.0
            prior_errors.append(err)

            expected[t] = pred
            innov[t] = err
            sigma_arr[t] = sig
            z_arr[t] = z_t
            alarm[t] = abs(z_t) >= alarm_z

    return pd.DataFrame(
        {
            "t": np.arange(n, dtype=np.int64),
            "month": m_arr,
            "actual": arr,
            "expected_actual": expected,
            "innovation": innov,
            "sigma": sigma_arr,
            "z_score": z_arr,
            "is_alarm": alarm,
        }
    )


def stl_trailing_ma_causal(
    x: np.ndarray,
    months: np.ndarray | None = None,
    warmup: int = 24,
    period: int = 12,
    ma_window: int = 3,
    alarm_z: float = 3.0,
) -> pd.DataFrame:
    """Strictly causal non-robust STL + trailing 3-month MA baseline."""
    arr = np.asarray(x, dtype=np.float64)
    n = arr.size
    m_arr = (np.arange(n) % 12) + 1 if months is None else np.asarray(months, dtype=np.int64)

    expected = np.full(n, np.nan)
    innov = np.full(n, np.nan)
    sigma_arr = np.full(n, np.nan)
    z_arr = np.full(n, np.nan)
    alarm = np.zeros(n, dtype=bool)
    prior_errors: list[float] = []

    for t in range(warmup, n):
        hist = arr[:t]
        res = STL(hist, period=period, robust=False).fit()
        deseasonalized = hist - res.seasonal
        level_pred = float(np.mean(deseasonalized[-ma_window:]))
        # Last observed seasonal factor for target month t (matches period lag)
        seas_pred = float(res.seasonal[-period])
        pred = level_pred + seas_pred

        err = float(arr[t] - pred)
        if len(prior_errors) < 12:
            sig = float(np.std(res.resid, ddof=1)) if res.resid.size > 2 else float("nan")
        else:
            sig = _expanding_prior_std(prior_errors, min_obs=12, window=24)

        z_t = (err / sig) if (np.isfinite(sig) and sig > 0.0) else 0.0
        prior_errors.append(err)

        expected[t] = pred
        innov[t] = err
        sigma_arr[t] = sig
        z_arr[t] = z_t
        alarm[t] = abs(z_t) >= alarm_z

    return pd.DataFrame(
        {
            "t": np.arange(n, dtype=np.int64),
            "month": m_arr,
            "actual": arr,
            "expected_actual": expected,
            "innovation": innov,
            "sigma": sigma_arr,
            "z_score": z_arr,
            "is_alarm": alarm,
        }
    )


def static_materiality_yoy(
    x: np.ndarray,
    months: np.ndarray | None = None,
    warmup: int = 24,
    pct_threshold: float = 0.05,
    dollar_floor: float = 0.0,
) -> pd.DataFrame:
    """Classic corporate FP&A static materiality rule: flag |YoY %| >= pct_threshold."""
    arr = np.asarray(x, dtype=np.float64)
    n = arr.size
    m_arr = (np.arange(n) % 12) + 1 if months is None else np.asarray(months, dtype=np.int64)

    expected = np.full(n, np.nan)
    innov = np.full(n, np.nan)
    z_arr = np.full(n, np.nan)
    alarm = np.zeros(n, dtype=bool)

    for t in range(warmup, n):
        pred = float(arr[t - 12])
        err = float(arr[t] - pred)
        pct = abs(err) / max(abs(pred), 1e-9)
        expected[t] = pred
        innov[t] = err
        z_arr[t] = pct / max(pct_threshold, 1e-9)
        alarm[t] = bool(pct >= pct_threshold and abs(err) >= dollar_floor)

    return pd.DataFrame(
        {
            "t": np.arange(n, dtype=np.int64),
            "month": m_arr,
            "actual": arr,
            "expected_actual": expected,
            "innovation": innov,
            "sigma": np.full(n, np.nan),
            "z_score": z_arr,
            "is_alarm": alarm,
        }
    )