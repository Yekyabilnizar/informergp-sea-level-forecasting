# Pre-registered protocol: experiments on the full 2025 record

Written and committed **before any model was trained on `data/PasutTJP_2025_perjam.xlsx`**
(see the git history of this file). Every item below is fixed; any deviation will be reported
in the manuscript and in this file, with the reason.

## Why a new run

The first submission and revision iterations 1–2 used 2,064 hours (86 days). The reviewers asked for
a more convincing evaluation, and the short record was the main limitation (Transformer trained on
~1,500 windows, a 10-day test period inside one spring–neap transition). The full year 2025 of the same
BMKG product is now available (`data/README.md`). The results on the 2,064-h record are superseded by this run;
they remain in the git history of this repository, and the repository is reorganized around the 2025 record
once these experiments finish.

## Data

* File `data/PasutTJP_2025_perjam.xlsx`, sheet `Hour`, column **`EST`** (elevation, m).
* 8,753 hourly values, 2025-01-01 07:00 to 2025-12-31 23:00 WIB (hourly means of the BMKG 10-minute series,
  00:00–00:50 UTC = 07:00 WIB for the first row). No gaps (checked: every step is 1 h, 6 ten-minute values per hour).
* The series is the BMKG **tide prediction** (Prakiraan Pasang Surut), not tide-gauge observations. This is
  stated in the manuscript.
* Overlap: the 2,064-h record used before is identical to the rows from 2025-09-01 07:00 WIB.
  The model architectures and the search grid below were fixed earlier on that record; they are reused
  unchanged, and every configuration is selected again on the new validation set only.

## Split (by target hour, chronological, 70 / 15 / 15 %)

| Part | Hours | Period (WIB) |
|---|---|---|
| Train | `[0, 6127)` | 2025-01-01 07:00 – 2025-09-13 13:00 |
| Validation | `[6127, 7440)` | 2025-09-13 14:00 – 2025-11-07 06:00 |
| Test | `[7440, 8753)` | 2025-11-07 07:00 – 2025-12-31 23:00 (≈ 55 days, ≈ 4 spring–neap cycles) |

* No forecast window has targets across a boundary (assertions in `src/exp.py`). 1,290 test windows.
* `StandardScaler` fitted on the training hours only.
* Forecast horizon 24 h; decoder gets 48 h of history plus zero placeholders.

## Models

| Model | Role | Seeds |
|---|---|---|
| InformerGP (GP prior, periodic + SE kernel, β-NLL β = 0.5, λ = 1e-3) | proposed | 41–50 |
| Informer + Gaussian head (no GP prior) | ablation | 41–50 |
| Informer, deterministic (MSE) | ablation | 41–50 |
| LSTM, standard unidirectional, 3 × 64, dropout 0.01 (MSE) | main comparator | 41–50 |
| InformerGP, periodic kernel only / SE kernel only / fixed period 12.42 h | kernel sensitivity | 41–45 |
| Probabilistic LSTM (Gaussian head, β-NLL) | probabilistic comparator | 41–50 |
| DeepAR-style autoregressive LSTM | probabilistic comparator | 41–50 |
| GRU, DLinear | further comparators | 41–50 |
| GP regression (exact GP per lead, lags + time features, every 4th training window) | probabilistic comparator | deterministic |
| SARIMA (24-h season) | statistical comparator | deterministic |
| Harmonic analysis, 12 constituents (as before) and 28 constituents (resolvable over train+val, Rayleigh criterion) | domain baselines | deterministic |
| Seasonal naive 24 h and 25 h | domain baselines | deterministic |

Architectures are those of iteration 2 (InformerGP: d_model 64, 2 heads, 4 encoder layers, 1 decoder layer,
d_z 16, 30 Monte Carlo samples at prediction).

## Selection and training

* Grid, identical for every deep model: input length {96, 168} h × time features {none, tidal 24/12.42/25.82 h}
  × target {raw, 24-h seasonal difference} × learning rate {1e-4, 1e-3} (DeepAR: raw target only).
* Selection **only by validation RMSE**, tuning seed 42, early stopping on validation loss (patience 10),
  at most 150 epochs, batch size 128 for every model (32 before; changed for computing time only, applied to all).
* Ablation and kernel-sensitivity models use the selected InformerGP configuration.
* Final models: refit on train + validation for the best validation epoch count, then one evaluation on the test set.
* Input-length sensitivity (reviewer request): InformerGP and LSTM with their selected configuration and
  L ∈ {24, 48, 96, 168, 336} h, seed 42, **validation set only** (not used to change the selection).
* GP regression: lag length {24, 48} h × time features {none, tide} on validation. SARIMA: (p,d,q) ∈
  {(1,0,1), (2,0,1), (2,1,1)} × (P,D,Q)₂₄ ∈ {(0,1,1), (1,1,1)} on validation.

## Evaluation (test set, all seeds reported)

* Point: RMSE, MAE, MAPE; per lead time 1–24 h.
* Probabilistic: NLL, CRPS, PICP / MPIW / interval score at 80, 90, 95 %; calibration curve.
* Tests: paired Wilcoxon signed-rank over seeds (RMSE, CRPS); Diebold–Mariano per seed and on the
  seed-averaged forecasts (MSE / CRPS per origin, Newey–West, 23 lags), InformerGP against every other model.
* Primary hypothesis: InformerGP vs LSTM, test RMSE, two-sided Wilcoxon over the 10 seeds (α = 0.05).
* Diagnostics: loss curves, Ljung–Box and ACF of residuals, standardized residuals vs N(0,1),
  daily high/low water errors, spring vs neap days, error strata, learned kernel hyperparameters,
  parameter count and inference time.

## Not allowed

Changing the split, the grid, the metrics, the seeds or the set of reported models after the test set has
been evaluated.
