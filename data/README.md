# Data

| File | Content |
|---|---|
| `PasutTJP.xlsx` | Series used in the experiments (sheet `Hour`, 2,064 hourly values). |
| `PasutTJP_2025_perjam.xlsx` | Full year 2025, hourly means of the 10-minute values (8,753 hours), same columns as `PasutTJP.xlsx` (`Jam`, `Waktu`, `EST`, `MSL`, `LAT`) plus start/end times in UTC and WIB. Rows 2025-09-01 00:00 UTC onwards reproduce `PasutTJP.xlsx` exactly. |
| `PasutTJP_2025_10menit.xlsx` | Full year 2025 at 10-minute resolution (EST, MSL, LAT; UTC and WIB), hourly means, monthly summary. |
| `raw/bmkg_pasut_TJP_3000000009_20250101_20251231_UTC.json` | Raw response of the BMKG tide chart (`maritim.bmkg.go.id/pasut/data/UTC/3000000009/20250101/20251231`), saved from the browser on 2026-12-18. |

## Provenance check of `PasutTJP.xlsx`

Checked against the raw 10-minute file (script logic: hourly means of the 10-minute values,
compared with `EST` for every alignment between -12 h and +12 h):

* `PasutTJP.xlsx` / `EST` equals the **mean of the six 10-minute values of each hour**
  (HH:00–HH:50) of the BMKG series, to within 3.3e-5 m for all 2,064 rows.
* The first row is the hour **2025-09-01 00:00–00:50 UTC** (= 07:00–07:50 WIB). The README of the
  repository describes the first row as 2025-09-01 01:00 WIB; the time stamps should be corrected.
* The BMKG series comes from the page *Prakiraan Pasang Surut* (tide **prediction**). It is smooth,
  has two decimals, and `EST − MSL = 1.80 m` and `MSL − LAT = −0.67 m` are constant. It is therefore a
  model prediction of the astronomical tide, not tide-gauge observations. This should be stated in
  the manuscript, because forecasting a harmonic prediction is easier than forecasting observed sea
  level (it has no surge or noise component); it also explains why a linear autoregressive model
  fits the validation period so well.
