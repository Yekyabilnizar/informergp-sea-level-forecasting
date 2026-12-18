"""Tahap 1: tuning pada VALIDASI saja (seed 42). Grid yang SAMA untuk InformerGP dan LSTM.

usage: python src/tune.py DATA KIND OUT.jsonl [BETA] [MAX_EPOCHS]
  iteration 1: BETA = 0 (Gaussian NLL), MAX_EPOCHS = 80
  iteration 2: BETA = 0.5 (beta-NLL), MAX_EPOCHS = 150, for both models
"""
import sys, os, json, time, itertools
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp import *
path, kind, out = sys.argv[1], sys.argv[2], sys.argv[3]
BETA = float(sys.argv[4]) if len(sys.argv) > 4 else 0.0
MAX_EP = int(sys.argv[5]) if len(sys.argv) > 5 else 80
est, sc, z = load(path)
ARCH = {"InformerGP": dict(d_model=64, n_heads=2, e_layers=4),        # arsitektur terbaik dari tuning sebelumnya
        "LSTM": dict(n_layers=3, d_model=64, dropout=0.01),
        "BiLSTM": dict(n_layers=3, d_model=64, dropout=0.01)}
grid = dict(L=[96, 168], time=["none", "tide"], target=["raw", "sdiff"], lr=[1e-4, 1e-3])
done = set()
if os.path.exists(out):                                   # lanjutkan dari konfigurasi yang sudah selesai
    for l in open(out):
        r = json.loads(l); done.add((r["kind"], r["L"], r["time"], r["target"], r["lr"]))
PART = os.environ.get("TUNE_PART")                      # "i/n": this worker takes every n-th configuration
for j, (L, tk, tg, lr) in enumerate(itertools.product(*grid.values())):
    if (kind, L, tk, tg, lr) in done:
        continue
    if PART and j % int(PART.split("/")[1]) != int(PART.split("/")[0]):
        continue
    D = build_data(z, L, tk, tg)
    cfg = dict(ARCH[kind], lr=lr, patience=10, beta=BETA)
    t = time.time()
    ck = f"{out}.ckpt/{kind}_L{L}_{tk}_{tg}_{lr}"
    m, h = fit(kind, cfg, D, 42, MAX_EP, ckpt=ck)
    mu, var, y = predict(kind, m, D, "val", n_mc=10)
    best_ep = int(np.argmin(h["val_loss"])) + 1
    rec = dict(kind=kind, L=L, time=tk, target=tg, lr=lr, best_epoch=best_ep,
               beta=BETA if kind == "InformerGP" else None, max_epochs=MAX_EP,
               val=metrics(y, mu, var, sc), secs=round(time.time() - t))
    print(json.dumps(rec), flush=True)
    open(out, "a").write(json.dumps(rec) + "\n")
    import shutil; shutil.rmtree(ck, ignore_errors=True)
