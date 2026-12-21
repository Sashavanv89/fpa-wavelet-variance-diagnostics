# Research Design Specification: Time-Localized Signal Extraction in Non-Stationary Financial Series via MODWT and Realized Laplace Volatility

**Author:** Alexander Van Voorhis, MBA, MS Data Analytics  
**Status:** Locked Pre-Registration Baseline  
**Target Repository:** `fpa-wavelet-regime-intelligence` *(working title — editable)*  
**Architecture & Licensing:** `[ ] 100% Open-Source (MIT)` / `[x] Dual Repo (Private Engine + Public Showcase)`  
**Implementation Stack:** Python (`numpy`, `scipy`, `pandas`, `duckdb`, `pytest`) with R (`waveslim`) numerical cross-validation  

---

## 1. Research Intent & Problem Statement

Corporate financial time series rarely behave like stationary textbook processes. Monthly P&L lines routinely exhibit **mutating seasonality** (customers shifting from quarterly to monthly ordering), **abrupt variance regime changes** (supply-chain shocks or tariff resets), and **heavy-tailed accounting artifacts** (pull-forwards, true-ups, and one-off write-offs).

* **Where Legacy FP&A Models Fail:** Exponential smoothing (Holt-Winters) and trailing moving averages smear structural breaks across trailing windows and overreact to isolated one-month spikes.
* **Where Global Fourier Methods Hit Their Ceiling:** Global Discrete Fourier Transforms (DFT) assume frequency structure stays stationary across the full history window. When seasonal amplitude grows, shrinks, or shifts phase mid-series, a global harmonic basis compromises across both regimes—degrading run-rate accuracy and masking emerging shifts.
* **Research Objective:** Extend prior Harmonic-RLT work into the time-scale domain using the **Maximal Overlap Discrete Wavelet Transform (MODWT)** paired with **scale-normalized Realized Laplace Transform (RLT)** dispersion, producing an auditable, deployable variance intelligence toolkit for volatile corporate data.

---

## 2. Mathematical Framework

### 2.1 Shift-Invariant MODWT & Multi-Resolution Analysis
Unlike the decimated DWT—which requires power-of-two sample lengths ($N = 2^J$) and alters coefficients whenever the start date shifts—the **MODWT** rescales filter taps ($\tilde{h}_l = h_l / \sqrt{2}$, $\tilde{g}_l = g_l / \sqrt{2}$) and inserts $2^{j-1} - 1$ zeros between taps (*à trous* pyramid algorithm). This yields exact **shift-invariance** on arbitrary corporate sample lengths and an exact additive Multi-Resolution Analysis (MRA):

$$
X_t = \sum_{j=1}^{J} \tilde{D}_{j,t} + \tilde{S}_{J,t}
$$

For a monthly financial series $X_t$, a $J = 3$ decomposition partitions energy across interpretable FP&A horizons:

* **Scale $j = 1$ (2–4 months):** Billing cutoffs, quarter-end pull-forwards, and short-term timing noise.
* **Scale $j = 2$ (4–8 months):** Semi-annual promotions, rebate cadences, and project bursts.
* **Scale $j = 3$ (8–16 months):** Annual seasonality (localized in time so amplitude and phase mutations become observable).
* **Smooth $S_3$ (16+ months):** Underlying multi-year structural run-rate.

### 2.2 Finite-Sample Boundary Width Accounting
For a base filter of length $L$, the effective MODWT filter width at scale $j$ is:

$$
L_j = (2^j - 1)(L - 1) + 1
$$

At the annual scale ($j = 3$), `LA(8)` ($L = 8$) spans $L_3 = 50$ months, `D(4)` ($L = 4$) spans $L_3 = 22$ months, and Haar ($L = 2$) spans $L_3 = 8$ months. To ensure sufficient boundary-free observations for scale-3 variance homogeneity tests while matching realistic multi-year FP&A histories, all primary evaluations use **96-month (8-year)** series, with boundary-affected coefficients explicitly tracked and excluded from unbiased variance estimates.

### 2.3 Scale-Normalized Realized Laplace Volatility
On raw dollar series, squaring wavelet details directly inside $e^{-u \tilde{W}_{j,t}^2}$ causes numerical underflow. Each detail scale $j$ is therefore normalized by a robust pilot scale $s_j = \hat{\sigma}_{j,\text{MAD}}$ ($z_{j,t} = \tilde{W}_{j,t} / s_j$) before computing the empirical Realized Laplace Transform:

$$
\hat{\mathcal{L}}_j(u) = \frac{1}{N_j} \sum_{t} e^{-u z_{j,t}^2}
$$

Because $e^{-u z^2} \in (0, 1]$ has a strictly bounded influence function, isolated heavy-tailed accounting spikes cannot blow up the scale estimate. Inverting the Gaussian Laplace transform recovers a jump-robust standard deviation in native dollar units:

$$
\hat{\sigma}_{j,\text{RLT}} = s_j \sqrt{\frac{1}{2u}\left(\hat{\mathcal{L}}_j(u)^{-2} - 1\right)}
$$

Continuous exponential weights derived from $\hat{\sigma}_{j,\text{RLT}}$ dampen isolated shocks non-destructively—retaining 100% of observations instead of hard-clipping via Gaussian thresholding (`VisuShrink` / `SureShrink`).

---

## 3. Strictly Partitioned Two-Tool Architecture

Retrospective historical diagnosis and live forward monitoring have incompatible mathematical requirements. This project enforces a hard code-level partition between two tools sharing a single pure-NumPy MODWT filter core:

| Dimension | Tool 1: Forensic Look-Back Engine (`forensic_mra.py`) | Tool 2: Causal Look-Forward Monitor (`causal_monitor.py`) |
| :--- | :--- | :--- |
| **Operational Question** | *"What drove volatility last year, and exactly when did seasonality or variance mutate?"* | *"Is this month's close noise, or a live shift requiring a forecast update?"* |
| **Wavelet Filter Family** | Least Asymmetric `LA(8)` with exact zero-phase MRA reconstruction (and phase-aligned $\tilde{W}_j$) | One-sided minimum-phase Haar (fastest reaction, 1 vanishing moment) & Daubechies `D(4)` (annihilates linear drift, 2 vanishing moments) |
| **Boundary Handling** | Reflection padding across full historical record; boundary-free subset used for variance tests | Strictly causal expanding window $[0 \dots t]$; explicit tracking of right-edge boundary width ($L_j - 1$) |
| **Core Guarantee** | Exact additive MRA reconstruction, exact ANOVA variance conservation, and autocorrelation-adjusted degrees of freedom ($\eta_j$) | **Zero future look-ahead** (verified by automated `pytest` future-corruption invariance checks) |
| **Primary Output** | Multi-scale variance autopsy, rolling wavelet variance scalogram, and homogeneity break-date tests | Monthly CFO Close Scorecard (`Noise` / `Watch` / `Persistent Signal`) across regimes + forward run-rate |

---

## 4. Validation Testbed, Baselines & Evaluation Metrics

#### Real-World Macro Proxies (U.S. Census Bureau EITS API, 2018–2026)

Fetched directly from the primary-source U.S. Census Bureau Economic Indicators Time Series JSON API (`api.census.gov/data/timeseries/eits/`) via `public_showcase/src/showcase/census_loader.py` and cached in `public_showcase/data/census/census_macro_panel.csv`:

| Series ID | Label | Survey Endpoint | Category / Data Type | Adj. | FP&A Proxy Role |
| :--- | :--- | :--- | :---: | :---: | :--- |
| `M3_NXA_NO_SA` | `mfg_capgoods_neworders_sa` | `eits/m3` | `NXA` / `NO` | SA | B2B capital-goods demand & cyclical order shocks |
| `MWTS_42_SM_SA` | `wholesale_sales_sa` | `eits/mwts` | `42` / `SM` | SA | B2B wholesale distribution revenue & supply-chain volatility |
| `MRTS_44000_SM_SA` | `retail_sales_sa` | `eits/mrts` | `44000` / `SM` | SA | Broad consumer revenue structural shifts & COVID-era variance |
| `MRTS_44000_SM_NSA` | `retail_sales_nsa` | `eits/mrts` | `44000` / `SM` | NSA | Raw calendar seasonality & post-2020 seasonal drift |
### Head-to-Head Benchmarks
* **Legacy FP&A Baselines (Public):** Holt-Winters (additive/multiplicative), STL + Trailing MA, Static Materiality (±% / ±$).
* **Prior Research Baseline (Private Harness → Public Summary):** Global Harmonic-RLT engine (`fpa-signal-vs-noise`) — explicitly mapping *where global DFT still wins* (stationary seasonality) vs. *where MODWT-RLT takes over* (mutating regimes).
* **Wavelet Literature Baseline:** Standard Gaussian soft-thresholding (`SureShrink` / `VisuShrink`) vs. non-destructive RLT scale weighting.

### Success Metrics
* **Causal Monitor (Tool 2):** False-Alarm Rate (%), Isolated Spike Rejection (%), Step & Drift Detection Latency (months), and Out-of-Sample Underlying Trend MAPE (%).
* **Forensic Engine (Tool 1):** Regime-Break Localization Error (months from true injected break date), Exact Variance Conservation Error ($< 10^{-10}$), and R `waveslim` Oracle Parity ($< 10^{-12}$).

---

## 5. Planned Deliverables & Verification Standards

* **Pure-NumPy Filter Core (`private_engine/src/wavelet_engine/modwt_core.py`):** Written from first principles with `pytest` coverage verifying energy conservation, shift invariance, exact MRA reconstruction, R `waveslim` numerical parity, and strict zero-leakage causality on Tool 2.
* **Reproducible Public Testbed (`public_showcase/src/showcase/`):** Open synthetic "broken P&L" generator, U.S. Census EITS macro loader, and legacy FP&A baseline suite so reviewers can inspect and run the exact benchmark data.
* **Executive Visual Suite:** 4-panel time-scale forensic scalograms, rolling wavelet variance break plots, and head-to-head causal benchmark comparisons.
* **Technical Working Paper (`public_showcase/report/working_paper.qmd` → HTML/PDF):** Full exposition covering methodology, trade-offs between global DFT and MODWT, empirical stress-test results, and limitations—paired with a concise, recruiter-scannable `README.md` on GitHub.