"""Parameter counts and inference time of the selected models (CPU).

Training times come from results/<iter>/final/runs.jsonl (wall-clock per refit).
usage: python src/cost.py data/PasutTJP.xlsx results/iter2/final/selected_configs.json results/iter2/analysis/table_params.csv
"""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp import *

path, sel, out = sys.argv[1:4]
est, sc, z = load(path)
best = json.load(open(sel))
ARCH = {"LSTM": dict(n_layers=3, d_model=64, dropout=0.01)}
ARCH_INF = dict(d_model=64, n_heads=2, e_layers=4)
rows = []
for kind in ["InformerGP", "Informer-G", "Informer", "LSTM"]:
    b = best[kind]
    D = build_data(z, b["L"], b["time"], b["target"])
    cfg = dict(ARCH.get(kind, ARCH_INF), lr=b["lr"], patience=10, beta=b.get("beta") or 0.0)
    m, _ = fit(kind, cfg, D, 42, 1)                      # one epoch, only to build the weights
    predict(kind, m, D, "test")                           # warm-up (graph tracing)
    t = time.time()
    for _ in range(3):
        predict(kind, m, D, "test")
    secs = (time.time() - t) / 3
    rows.append(dict(kind=kind, params=int(sum(np.prod(v.shape) for v in m.trainable_variables)), test_windows=len(D["test"][0]),
                     mc_samples=30 if kind in ("InformerGP", "Informer-G") else 1,
                     inference_s_test_set=round(secs, 3), inference_ms_per_window=round(1000 * secs / len(D["test"][0]), 2)))
    print(rows[-1], flush=True)
import pandas as pd
pd.DataFrame(rows).to_csv(out, index=False)
