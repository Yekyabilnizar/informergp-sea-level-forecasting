"""Training and validation loss curves for the selected configurations (seed 42).

Each model is trained on the training set with early stopping on the validation set,
exactly as in the tuning stage, and the per-epoch history is saved.
usage: python src/curves.py data/PasutTJP.xlsx results/final/selected_configs.json results/curves
"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp import *

path, sel, outdir = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(outdir, exist_ok=True)
est, sc, z = load(path)
best = json.load(open(sel))
ARCH = {"LSTM": dict(n_layers=3, d_model=64, dropout=0.01)}
ARCH_INF = dict(d_model=64, n_heads=2, e_layers=4)
kinds = sys.argv[4].split(",") if len(sys.argv) > 4 else ["InformerGP", "Informer-G", "Informer", "LSTM"]
for kind in kinds:
    f = f"{outdir}/{kind}.json"
    if os.path.exists(f):
        continue
    b = best[kind]
    D = build_data(z, b["L"], b["time"], b["target"])
    cfg = dict(ARCH.get(kind, ARCH_INF), lr=b["lr"], patience=10, beta=b.get("beta") or 0.0,
               loss_mode=b.get("loss_mode") or "nll", ar_highway=b.get("ar_highway") or False)
    if kind != "LSTM" and (cfg["ar_highway"] or cfg["loss_mode"] == "decoupled"):
        cfg["monitor"] = "val_mse"
    m, hist = fit(kind, cfg, D, 42, b.get("max_epochs", 80), use_val=True)
    json.dump({k: [float(v) for v in vals] for k, vals in hist.items()}, open(f, "w"))
    print(kind, "epochs", len(hist["loss"]), flush=True)
