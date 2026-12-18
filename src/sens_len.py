"""Input-length sensitivity (validation set only; does not change the model selection).

usage: python src/sens_len.py DATA TUNE.jsonl OUT.jsonl KIND [L1,L2,...]
Uses the configuration selected for KIND in TUNE.jsonl and changes only the input length L.
"""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp import *
path, tune_file, out, kind = sys.argv[1:5]
Ls = [int(v) for v in sys.argv[5].split(",")] if len(sys.argv) > 5 else [24, 48, 96, 168, 336]
est, sc, z = load(path)
rows = [json.loads(l) for l in open(tune_file)]
b = min([r for r in rows if r["kind"] == kind], key=lambda r: r["val"]["RMSE"])
ARCH = {"InformerGP": dict(d_model=64, n_heads=2, e_layers=4), "LSTM": dict(n_layers=3, d_model=64, dropout=0.01)}
done = {(r["kind"], r["L"]) for r in map(json.loads, open(out))} if os.path.exists(out) else set()
for L in Ls:
    if (kind, L) in done:
        continue
    D = build_data(z, L, b["time"], b["target"])
    cfg = dict(ARCH[kind], lr=b["lr"], patience=10, beta=b.get("beta") or 0.0)
    t = time.time()
    m, h = fit(kind, cfg, D, 42, b["max_epochs"])
    mu, var, y = predict(kind, m, D, "val", n_mc=10)
    rec = dict(kind=kind, L=L, time=b["time"], target=b["target"], lr=b["lr"], selected_L=b["L"],
               best_epoch=int(np.argmin(h["val_loss"])) + 1, val=metrics(y, mu, var, sc), secs=round(time.time() - t))
    print(json.dumps(rec), flush=True)
    open(out, "a").write(json.dumps(rec) + "\n")
