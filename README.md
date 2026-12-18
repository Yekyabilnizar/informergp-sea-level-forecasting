# InformerGP for Probabilistic Sea Level Forecasting (Tanjung Priok)

Code, data and experiment logs for the manuscript *Hybrid Informer–Gaussian Process for
probabilistic multi-step sea level forecasting* (revision in progress).

> **Status:** experiments for the revision are running. The tables below will be filled in
> as each stage finishes. Every run is logged in `results/`.

## Data

`data/PasutTJP.xlsx` (sheet `Hour`): hourly sea level at Tanjung Priok, Jakarta, from the
Indonesian Agency for Meteorology, Climatology, and Geophysics (BMKG).

| Item | Value |
|---|---|
| Period | 2025-09-01 01:00 to 2025-11-26 00:00 (WIB, UTC+7) |
| Observations | 2,064 hourly values, no gaps |
| Target column | `EST` (elevation, m) |
| Other columns | `MSL`, `LAT` (the same series relative to other datums), `Jam` (hour), `Waktu` (index) |

## Evaluation protocol

The protocol is fixed before the test set is used.

* Chronological split by **target hour**: train `[0, 1600)`, validation `[1600, 1832)`,
  test `[1832, 2064)`. No forecast window has targets that cross a split boundary
  (checked with assertions in `src/exp.py`).
* `StandardScaler` is fitted on the training hours only.
* Forecast horizon: 24 h. The decoder gets 48 h of history plus zero placeholders, never the
  target values.
* Configurations are chosen **only by validation RMSE** (tuning seed 42). The same search grid
  is used for InformerGP and LSTM.
* Final models are refitted on train+validation for the best validation epoch count, with
  10 seeds (41–50). Results from every seed are reported.

## Code

| File | Content |
|---|---|
| `notebooks/Kajian_Empiris_GPprior_original.ipynb` | Original notebook (first submission), with outputs |
| `notebooks/Kajian_Empiris_GPprior_revised.ipynb` | Revised notebook: list of changes, data exploration, GP formulation, protocol, tuning, 10-seed results, tests and diagnostics, with outputs |
| `notebooks/Extra_baselines.ipynb` | Additional comparison methods requested by Reviewer A (probabilistic LSTM, DeepAR-style LSTM, GRU, DLinear, GP regression, SARIMA), same protocol; not run yet |
| `src/extra_baselines.py` | Code for these methods; results go to `results/extra/` |
| `src/orig_models.py` | Model code extracted from that notebook, unchanged |
| `src/models.py` | Revised model: temporal embedding `X_time`, optional second periodic kernel, ablation flags |
| `src/exp.py` | Data windows, models (InformerGP, Informer + Gaussian head, Informer, BiLSTM), metrics (RMSE, MAE, MAPE, NLL, CRPS, PICP/MPIW at 80/90/95 %) |
| `src/tune.py` | Stage 1: validation-only search |
| `src/baseline_harmonic.py` | Least-squares harmonic tidal baseline |

### InformerGP in brief

`H_enc = Encoder(X_enc)`. The latent `z ~ q(z|H_enc) = N(mu, D K D)` has a GP prior
`p(z) = GP(0, K)` over the encoder time axis. The kernel is
`K = periodic(12.42 h) [+ periodic(23.93 h)] + squared-exponential + 0.05 I`, and all kernel
hyperparameters are learned. Then `H~ = H_enc + W_z z`, and the decoder outputs the predictive
mean and log-variance. The loss is Gaussian NLL + 1e-3 · KL[q || p]. At prediction time, 30
Monte-Carlo samples of `z` give the total predictive variance.

## Reproduce

```bash
pip install -r requirements.txt
python src/baseline_harmonic.py data/PasutTJP.xlsx
python src/tune.py data/PasutTJP.xlsx InformerGP results/tune.jsonl
python src/tune.py data/PasutTJP.xlsx LSTM results/tune.jsonl
```

## Results so far (test set, 209 windows × 24 h)

| Model | RMSE (m) | MAE (m) |
|---|---|---|
| Seasonal naive (value 24 h earlier) | 0.0382 | 0.0331 |
| Seasonal naive (value 25 h earlier) | 0.0659 | 0.0556 |
| Harmonic, 12 constituents (fitted on train+validation) | 0.0558 | 0.0447 |
| InformerGP, original notebook, 10 seeds | 0.0477 ± 0.0092 | 0.0386 ± 0.0077 |
| BiLSTM, original notebook, 10 seeds | 0.0492 ± 0.0058 | 0.0402 ± 0.0051 |

For the original notebook, the paired Wilcoxon test between InformerGP and BiLSTM RMSE gives
p = 0.557. Results of the revised experiments will be added here.
