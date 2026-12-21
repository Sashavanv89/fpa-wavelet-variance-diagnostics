"""
Synthetic 96-Month "Broken Corporate P&L" Benchmark Generator.

Produces five realistic monthly corporate financial lines (2019-01 to 2026-12)
with known mathematical ground truth to stress-test legacy FP&A methods, global
Fourier transforms, and MODWT-RLT models:

  1. rev_stable_seasonal      : Stationary seasonal revenue (control line where
                                global DFT remains strong; tests false alarms).
  2. rev_mutating_seasonality : Q4 peak migrates abruptly to Q2/Q3 at Month 48
                                (2023-01) as customer ordering cadence shifts.
  3. cogs_variance_regime     : Permanent 2.5x volatility regime jump at Month 54
                                (2023-07) with unchanged mean run-rate.
  4. opex_heavy_tail_spikes   : Stable seasonal OpEx hit by four isolated +6 to
                                +8 sigma accounting true-ups / double-postings.
  5. labor_compounding_drift  : Slow +1.2% MoM compounding structural labor drift
                                starting at Month 42 (2022-07) inside noise.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def generate_broken_pnl(
    n_months: int = 96,
    start_date: str = "2019-01-01",
    seed: int = 42,
) -> pd.DataFrame:
    """Generate a reproducible long-format 96-month corporate P&L testbed."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start=start_date, periods=n_months, freq="MS")
    t = np.arange(n_months, dtype=np.float64)
    month_num = dates.month.to_numpy()  # 1..12

    records: list[pd.DataFrame] = []

    def _pack(
        account: str,
        regime_type: str,
        true_trend: np.ndarray,
        true_seasonal: np.ndarray,
        noise_sigma: np.ndarray,
        noise: np.ndarray,
        spike_amount: np.ndarray,
        break_month: int | None,
        structural_active: np.ndarray,
    ) -> pd.DataFrame:
        actual = true_trend + true_seasonal + noise + spike_amount
        return pd.DataFrame(
            {
                "date": dates,
                "t": t.astype(int),
                "month": month_num,
                "account": account,
                "regime_type": regime_type,
                "actual": np.round(actual, 2),
                "true_trend": np.round(true_trend, 2),
                "true_seasonal": np.round(true_seasonal, 2),
                "true_underlying": np.round(true_trend + true_seasonal, 2),
                "true_noise_sigma": np.round(noise_sigma, 2),
                "spike_amount": np.round(spike_amount, 2),
                "is_spike": spike_amount != 0.0,
                "break_t": -1 if break_month is None else break_month,
                "is_structural_shift": structural_active.astype(bool),
            }
        )

    # 1. Stationary Seasonal Revenue (Control Line)
    trend_1 = 500_000.0 + 1_200.0 * t
    seasonal_1 = 42_000.0 * np.sin(2.0 * np.pi * (month_num - 3) / 12.0) + 12_000.0 * np.cos(
        2.0 * np.pi * month_num / 4.0
    )
    sigma_1 = np.full(n_months, 9_500.0)
    noise_1 = rng.normal(0.0, sigma_1)
    records.append(
        _pack(
            account="rev_stable_seasonal",
            regime_type="stationary_control",
            true_trend=trend_1,
            true_seasonal=seasonal_1,
            noise_sigma=sigma_1,
            noise=noise_1,
            spike_amount=np.zeros(n_months),
            break_month=None,
            structural_active=np.zeros(n_months, dtype=bool),
        )
    )

    # 2. Mutating Seasonality Revenue (Q4 peak -> Q2/Q3 peak at t=48)
    break_2 = 48
    trend_2 = 450_000.0 + 1_500.0 * t
    # Pre-break: strong Q4 peak (Nov/Dec). Post-break: phase flips + amplitude grows to Jun/Jul.
    seas_pre = 38_000.0 * np.cos(2.0 * np.pi * (month_num - 11.5) / 12.0)
    seas_post = 62_000.0 * np.cos(2.0 * np.pi * (month_num - 6.0) / 12.0)
    seasonal_2 = np.where(t < break_2, seas_pre, seas_post)
    sigma_2 = np.full(n_months, 10_000.0)
    noise_2 = rng.normal(0.0, sigma_2)
    records.append(
        _pack(
            account="rev_mutating_seasonality",
            regime_type="mutating_seasonality",
            true_trend=trend_2,
            true_seasonal=seasonal_2,
            noise_sigma=sigma_2,
            noise=noise_2,
            spike_amount=np.zeros(n_months),
            break_month=break_2,
            structural_active=(t >= break_2),
        )
    )

    # 3. COGS Variance Regime Switch (Volatility jumps 2.5x at t=54)
    break_3 = 54
    trend_3 = 310_000.0 + 600.0 * t
    seasonal_3 = 18_000.0 * np.sin(2.0 * np.pi * (month_num - 2) / 12.0)
    sigma_3 = np.where(t < break_3, 6_500.0, 16_250.0)
    noise_3 = rng.normal(0.0, sigma_3)
    records.append(
        _pack(
            account="cogs_variance_regime",
            regime_type="variance_regime_switch",
            true_trend=trend_3,
            true_seasonal=seasonal_3,
            noise_sigma=sigma_3,
            noise=noise_3,
            spike_amount=np.zeros(n_months),
            break_month=break_3,
            structural_active=(t >= break_3),
        )
    )

    # 4. OpEx Heavy-Tailed Accounting Spikes (4 isolated +6 to +8 sigma shocks)
    trend_4 = 180_000.0 + 350.0 * t
    seasonal_4 = 9_000.0 * np.cos(2.0 * np.pi * (month_num - 1) / 12.0)
    sigma_4 = np.full(n_months, 4_200.0)
    noise_4 = rng.normal(0.0, sigma_4)
    spikes_4 = np.zeros(n_months)
    spike_spec = {22: 28_000.0, 41: -26_500.0, 63: 33_500.0, 80: 30_000.0}
    for idx, amt in spike_spec.items():
        if idx < n_months:
            spikes_4[idx] = amt
    records.append(
        _pack(
            account="opex_heavy_tail_spikes",
            regime_type="heavy_tail_spikes",
            true_trend=trend_4,
            true_seasonal=seasonal_4,
            noise_sigma=sigma_4,
            noise=noise_4,
            spike_amount=spikes_4,
            break_month=None,
            structural_active=np.zeros(n_months, dtype=bool),
        )
    )

    # 5. Direct Labor Compounding Structural Drift (+1.2% MoM starting at t=42)
    break_5 = 42
    base_5 = 125_000.0
    drift_months = np.maximum(0.0, t - break_5)
    trend_5 = base_5 * (1.012**drift_months)
    seasonal_5 = 7_500.0 * np.sin(2.0 * np.pi * (month_num - 4) / 12.0)
    sigma_5 = np.full(n_months, 3_800.0)
    noise_5 = rng.normal(0.0, sigma_5)
    records.append(
        _pack(
            account="labor_compounding_drift",
            regime_type="compounding_drift",
            true_trend=trend_5,
            true_seasonal=seasonal_5,
            noise_sigma=sigma_5,
            noise=noise_5,
            spike_amount=np.zeros(n_months),
            break_month=break_5,
            structural_active=(t >= break_5),
        )
    )

    return pd.concat(records, ignore_index=True)


def save_broken_pnl(output_path: Path | None = None) -> Path:
    """Generate and persist the synthetic P&L dataset to CSV."""
    if output_path is None:
        # Resolve public_showcase/data/synthetic/broken_pnl_96m.csv from this file
        showcase_root = Path(__file__).resolve().parents[2]
        output_path = showcase_root / "data" / "synthetic" / "broken_pnl_96m.csv"

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df = generate_broken_pnl()
    df.to_csv(output_path, index=False)
    return output_path


if __name__ == "__main__":
    saved = save_broken_pnl()
    df_out = pd.read_csv(saved)
    summary = (
        df_out.groupby(["account", "regime_type"], as_index=False)
        .agg(
            months=("t", "count"),
            mean_actual=("actual", "mean"),
            std_actual=("actual", "std"),
            spikes=("is_spike", "sum"),
            break_t=("break_t", "first"),
        )
    )
    print(f"Saved synthetic P&L dataset -> {saved}\n")
    print(summary.to_string(index=False))