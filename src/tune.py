"""Tahap 1: tuning pada VALIDASI saja (seed 42). Grid yang SAMA untuk InformerGP dan LSTM.

usage: python src/tune.py DATA KIND OUT.jsonl [BETA] [MAX_EPOCHS] [LOSS_MODE]
  iteration 1: BETA = 0 (Gaussian NLL), MAX_EPOCHS = 80
  iteration 2: BETA = 0.5 (beta-NLL), MAX_EPOCHS = 150, for both models
  iteration 3: AR_HIGHWAY = gated (internal linear AR path + zero-initialised gate on the
               Informer branch), LOSS_MODE = nll, early stopping on validation MSE, MAX_EPOCHS = 80
usage (iteration 3): python src/tune.py DATA KIND OUT.jsonl 0 80 nll gated
"""
import sys, os, json, time, itertools
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp import *
path, kind, out = sys.argv[1], sys.argv[2], sys.argv[3]
BETA = float(sys.argv[4]) if len(sys.argv) > 4 else 0.0
MAX_EP = int(sys.argv[5]) if len(sys.argv) > 5 else 80
LOSS_MODE = sys.argv[6] if len(sys.argv) > 6 else "nll"
AR_HW = sys.argv[7] if len(sys.argv) > 7 else ""
AR_HW = {"": False, "none": False, "plain": True, "gated": "gated"}[AR_HW]
MONITOR = "val_mse" if (kind != "LSTM" and (LOSS_MODE == "decoupled" or AR_HW)) else "val_loss"   # LSTM: val_loss = MSE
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
    cfg = dict(ARCH[kind], lr=lr, patience=10, beta=BETA, loss_mode=LOSS_MODE, monitor=MONITOR, ar_highway=AR_HW)
    t = time.time()
    m, h = fit(kind, cfg, D, 42, MAX_EP)
    mu, var, y = predict(kind, m, D, "val", n_mc=10)
    best_ep = int(np.argmin(h[MONITOR])) + 1
    rec = dict(kind=kind, L=L, time=tk, target=tg, lr=lr, best_epoch=best_ep,
               beta=BETA if kind != "LSTM" else None, max_epochs=MAX_EP,
               loss_mode=LOSS_MODE if kind != "LSTM" else None,
               ar_highway=AR_HW if kind != "LSTM" else None,
               val=metrics(y, mu, var, sc), secs=round(time.time() - t))
    print(json.dumps(rec), flush=True)
    open(out, "a").write(json.dumps(rec) + "\n")
