"""Tahap 1: tuning pada VALIDASI saja (seed 42). Grid yang SAMA untuk InformerGP dan LSTM."""
import sys, os, json, time, itertools
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp import *
path, kind, out = sys.argv[1], sys.argv[2], sys.argv[3]
est, sc, z = load(path)
ARCH = {"InformerGP": dict(d_model=64, n_heads=2, e_layers=4),        # arsitektur terbaik dari tuning sebelumnya
        "LSTM": dict(n_layers=3, d_model=64, dropout=0.01)}
grid = dict(L=[96, 168], time=["none", "tide"], target=["raw", "sdiff"], lr=[1e-4, 1e-3])
done = set()
if os.path.exists(out):                                   # lanjutkan dari konfigurasi yang sudah selesai
    for l in open(out):
        r = json.loads(l); done.add((r["kind"], r["L"], r["time"], r["target"], r["lr"]))
for L, tk, tg, lr in itertools.product(*grid.values()):
    if (kind, L, tk, tg, lr) in done:
        continue
    D = build_data(z, L, tk, tg)
    cfg = dict(ARCH[kind], lr=lr, patience=10)
    t = time.time()
    m, h = fit(kind, cfg, D, 42, 80)
    mu, var, y = predict(kind, m, D, "val", n_mc=10)
    best_ep = int(np.argmin(h["val_loss"])) + 1
    rec = dict(kind=kind, L=L, time=tk, target=tg, lr=lr, best_epoch=best_ep,
               val=metrics(y, mu, var, sc), secs=round(time.time() - t))
    print(json.dumps(rec), flush=True)
    open(out, "a").write(json.dumps(rec) + "\n")
