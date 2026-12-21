# fpa-wavelet-variance-diagnostics

Time-localized signal extraction and variance monitoring for non-stationary monthly financial series using the **Maximal Overlap Discrete Wavelet Transform (MODWT)** paired with **scale-normalized Realized Laplace Transform (RLT)** dispersion.

**[Read the Working Paper (PDF)](report/working_paper.pdf)** · [Download PDF](https://raw.githubusercontent.com/Sashavanv89/fpa-wavelet-variance-diagnostics/main/report/working_paper.pdf) · [Research Design Specification](docs/RESEARCH_DESIGN.md)

---

## Overview

Corporate P&L lines rarely behave like stationary textbook series. Monthly accounts routinely exhibit mutating seasonality, abrupt variance regime shifts, compounding drift, and isolated heavy-tailed accounting spikes (pull-forwards, true-ups, one-off write-offs).

This public showcase repository provides:
- **Synthetic 5-Regime P&L Benchmark:** Controlled 96-month testbed covering stable seasonality, variance regime shifts, heavy-tailed accounting spikes, compounding drift, and mutating seasonality (`src/showcase/synthetic_pnl.py`).
- **U.S. Census EITS Macro Panel:** 106-month panel across retail and wholesale trade series (`data/census/census_macro_panel.csv`).
- **Head-to-Head Benchmark Outputs:** Exported CSV tables and figures under `artifacts/`.
- **Working Paper:** Full methodology, empirical calibration, and verification notes rendered via Quarto (`report/working_paper.pdf` and `report/working_paper.html`).

> **Note on Repository Architecture:** This repository is the public showcase (`public_showcase`). Core engine internals live in a separate private repository and are cross-validated against R's `waveslim` package (73/73 `pytest` tests passing, 0 skipped).

---

## Key Benchmark Results

### 5-Regime Multi-Seed Ensemble (100 Seeds, `n = 96`)

Full table exported to [`artifacts/multiseed_5regime_100seeds.csv`](artifacts/multiseed_5regime_100seeds.csv).

| Wavelet | Account | Detect Rate | Median Lag (mo) | Mean Lag (mo) | p90 Lag (mo) | Pre-Break FA Seeds | Mean FA % | Spike Persist % |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `haar` | `rev_stable_seasonal` | — | — | — | — | — | **0.60%** | — |
| `haar` | `cogs_variance_regime` | 95/100 | 9.0 | 11.35 | 26.6 | **12** | — | — |
| `haar` | `opex_heavy_tail_spikes` | — | — | — | — | — | **1.77%** | **2.3%** |
| `haar` | `labor_compounding_drift` | 100/100 | 9.0 | 9.13 | 12.0 | **12** | — | — |
| `haar` | `rev_mutating_seasonality` | 100/100 | 1.0 | **1.83** | 3.0 | **7** | — | — |
| `d4` | `rev_stable_seasonal` | — | — | — | — | — | **0.60%** | — |
| `d4` | `cogs_variance_regime` | **99/100** | 9.0 | **10.39** | **19.2** | 29 | — | — |
| `d4` | `opex_heavy_tail_spikes` | — | — | — | — | — | 4.10% | 4.3% |
| `d4` | `labor_compounding_drift` | 100/100 | **8.0** | **7.43** | **10.1** | 20 | — | — |
| `d4` | `rev_mutating_seasonality` | 100/100 | 1.0 | 1.95 | 3.0 | 18 | — | — |

*Takeaway:* `haar` provides stronger precision as a default monitor—holding OpEx spike escalation to `2.3%` and cutting pre-break false-alarm seeds roughly in half compared to `d4`. `d4` trades higher false-alarm sensitivity for faster detection on gradual variance shifts (`99/100`) and compounding drift (`7.43` mo mean lag).

### U.S. Census EITS Macro Panel Notes

- `MRTS_44000_SM_NSA`: **0 persistent alarms** across the evaluated window.
- `MRTS_44000_SM_SA` & `MWTS_42_SM_SA`: Both first trigger on **`2020-04-01`** (COVID-19 lockdown shock: `z = -28.72` and `z = -20.29`), echo sharply on **`2021-04-01`** (`z = +13.26` and `z = +6.18`), and remain elevated through subsequent calm months due to sustained drift/variance state tracking.

---

## Visual Outputs

![Synthetic P&L Benchmarks](artifacts/fig1_synthetic_benchmarks.png)

![Census EITS Macro Monitors](artifacts/fig2_census_macro_monitors.png)

---

## Repository Structure

```text
.
├── artifacts/          # Benchmark CSVs and rendered figures
├── data/
│   ├── census/         # Cached 106-month U.S. Census EITS macro panel
│   └── synthetic/      # Synthetic P&L benchmark datasets
├── docs/
│   └── RESEARCH_DESIGN.md
├── report/
│   ├── working_paper.pdf
│   ├── working_paper.html
│   └── working_paper.qmd
├── src/
│   └── showcase/       # Baselines, Census loader, and synthetic P&L generator
├── LICENSE
└── pyproject.toml