# Formula 1 Tire Degradation Modeling & Monte Carlo Pit-Stop Strategy Optimizer

An end-to-end data science pipeline ingesting live-structured 2025 Formula 1 race timing, stint, pit-stop, weather, and race-control data via the **OpenF1 REST API** to model circuit-specific tire degradation and optimize pit-stop strategy under stochastic race uncertainty.

---

## Key Results

| Component | Metric / Finding |
|---|---|
| **Dataset Scope** | 5 dry 2025 Grand Prix races (Imola, Catalunya, Spielberg, Hungaroring, Monza) — **5,884 raw laps → 5,101 clean green-flag slick laps** |
| **Leak-Free 5-Fold GroupKFold** | **LightGBM:** MAE `0.5123 s` / RMSE `0.7206 s` / R² `0.3914` vs. **Ridge Baseline:** MAE `0.5538 s` / RMSE `0.7495 s` / R² `0.3417` (**7.50% MAE reduction**) |
| **Extreme Degradation Contrast** | Steepest: **Catalunya Soft** (`+77.6 ± 14.4 ms/lap`, p = 7.5e-24) vs. Flattest: **Monza Medium** (`-6.5 ± 4.2 ms/lap`, track evolution offsetting wear) |
| **Explainability (SHAP)** | `tyre_age` is the #1 pace driver (`0.316 s` mean \|SHAP\|), followed by constructor pace and `remaining_laps_ratio` |
| **Monte Carlo Optimizer (Spielberg, N = 1,000)** | Optimal **1-Stop M→H (Lap 36)** saves **4.81 s** vs. best 2-stop M→H→H (`79.3%` win prob) and **14.15 s** vs. early 1-stop (`99.3%` win prob) |
| **Tactical & SC Insights** | 2-lap undercut around the optimal window yields **+2.84 s** track-position gain; a 25% Safety Car probability shifts 2-stop win probability from **20.7% → 23.9%** |

---

## Methodology

1. **Cached OpenF1 Ingestion & Green-Flag Filtering:** Automated rate-limited ingestion across 6 endpoints (`/laps`, `/stints`, `/pit`, `/weather`, `/race_control`, `/drivers`) with local Parquet caching. Strictly excludes Lap 1, pit-in/out laps, rainfall, Safety Car / VSC / Red Flag intervals (via timestamp alignment), and >107% pace outliers.
2. **Fuel-Load Correction & Fixed-Effect Slopes:** Adjusts raw lap times for fuel burn (`0.035 s/lap`) and centers pace by `(session_key, driver_number)` medians to isolate unbiased compound degradation slopes (`ms/lap` with 95% CIs) free from car-speed confounding.
3. **Leak-Free Predictive Modeling & SHAP:** Evaluates Ridge Regression against LightGBM using 5-fold `GroupKFold` grouped by `(session_key, driver_number)`—fitting imputers, scalers, and encoders strictly inside each fold—and decomposes lap-delta drivers via `TreeExplainer`.
4. **Hybrid ML Monte Carlo Strategy Simulator:** Calibrates empirical green-flag net pit loss (`21.35 ± 1.49 s`, n = 29 stops) and within-stint lap noise (`σ = 0.434 s`) on the 70-lap 2025 Austrian GP (Spielberg). Combines LightGBM predictions within observed stint bounds with empirical linear degradation tails to simulate 1,000 stochastic races per candidate 1-stop and 2-stop strategy under FIA two-compound rules.

---

## Visual Analysis

### 1. Fuel-Corrected Tire Degradation Curves Across 5 Circuits
![Tire Degradation Curves](figures/01_tire_degradation_curves.png)

### 2. SHAP Feature Attribution (LightGBM Pace Delta Drivers)
![SHAP Feature Importance](figures/02_shap_feature_importance.png)

### 3. Monte Carlo Pit-Stop Strategy Sweep & Race Time Distributions (2025 Spielberg)
![Pit Strategy Simulation](figures/03_pit_strategy_simulation.png)

---

## Repository Structure

```text
├── 01_f1_tire_degradation_strategy.ipynb   # End-to-end ingestion, modeling, SHAP & Monte Carlo simulation
├── figures/
│   ├── 01_tire_degradation_curves.png
│   ├── 02_shap_feature_importance.png
│   └── 03_pit_strategy_simulation.png
├── requirements.txt
└── README.md
