"""Eksperimen revisi: InformerGP vs LSTM vs Informer (ablasi) vs baseline, protokol tetap.

Protokol (dikunci sebelum test dibuka):
  * Split kronologis berbasis jam target: train [0,1600), val [1600,1832), test [1832,2064).
  * Scaler hanya dari train. Konfigurasi dipilih HANYA dari MSE validasi (seed tuning = 42).
  * Model final: refit train+val dengan jumlah epoch terbaik dari validasi, 10 seed (41-50).
  * Test dipakai sekali per seed; semua seed dilaporkan.
"""
import os, sys, json, time, argparse, itertools, random
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np, pandas as pd, tensorflow as tf
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.initializers import Orthogonal, GlorotNormal

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models import InformerGP, predict_mc

TRAIN_N, VAL_N, TEST_N = 1600, 232, 232
PRED_LEN, LABEL_LEN, BATCH = 24, 48, 32
T1, T2, T3 = TRAIN_N, TRAIN_N + VAL_N, TRAIN_N + VAL_N + TEST_N
PERIODS = {"none": [], "hour": [24.0], "tide": [24.0, 12.4206, 25.8193]}   # jam (S1), M2, O1


def reset_seed(seed):
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(seed)


def load(path):
    d = pd.read_excel(path, sheet_name="Hour")
    est = d[["EST"]].values.astype(np.float32)
    assert len(est) == T3
    scaler = StandardScaler().fit(est[:T1])
    return est, scaler, scaler.transform(est).astype(np.float32)


def time_feats(n, kind):
    t = np.arange(n, dtype=np.float32)
    cols = []
    for p in PERIODS[kind]:
        cols += [np.sin(2 * np.pi * t / p), np.cos(2 * np.pi * t / p)]
    return np.stack(cols, 1).astype(np.float32) if cols else np.zeros((n, 0), np.float32)


def make_windows(z, tf_, t_start, t_end, L, target):
    """Encoder: [nilai, fitur waktu] masa lalu. Decoder: LABEL_LEN riwayat + placeholder nol
    (fitur waktu masa depan = kalender, diketahui). target='raw' -> y; 'sdiff' -> y - y(t-24)."""
    Xe, Xd, Y, B, S = [], [], [], [], []
    full = np.concatenate([z, tf_], 1)
    for s in range(max(t_start, L), t_end - PRED_LEN + 1):
        Xe.append(full[s - L:s])
        dec_val = np.concatenate([z[s - LABEL_LEN:s], np.zeros((PRED_LEN, 1), np.float32)])
        Xd.append(np.concatenate([dec_val, tf_[s - LABEL_LEN:s + PRED_LEN]], 1))
        base = z[s - 24:s] if target == "sdiff" else np.zeros((PRED_LEN, 1), np.float32)
        Y.append(z[s:s + PRED_LEN] - base); B.append(base); S.append(s)
    a = lambda v: np.asarray(v, np.float32)
    return a(Xe), a(Xd), a(Y), a(B), np.asarray(S)


AR_ALPHA = 0.1    # ridge penalty of the AR baseline; chosen on validation RMSE from {0.1, 1, 10}


def build_data(z, L, tkind, target):
    """target='ar': two-stage hybrid (Zhang, 2003). A ridge AR model on the last L values, fitted on
    the TRAINING windows only, gives the base forecast; the network models the residual y - base."""
    tf_ = time_feats(len(z), tkind)
    out = {}
    for name, (a, b) in {"train": (0, T1), "val": (T1, T2), "test": (T2, T3), "trval": (0, T2)}.items():
        out[name] = make_windows(z, tf_, a, b, L, "raw" if target == "ar" else target)
    if target == "ar":
        from sklearn.linear_model import Ridge
        ar = Ridge(alpha=AR_ALPHA).fit(out["train"][0][..., 0], out["train"][2][..., 0])
        for name, (Xe, Xd, Y, B, S) in out.items():
            base = ar.predict(Xe[..., 0]).astype(np.float32)[..., None]
            out[name] = (Xe, Xd, Y - base, base, S)
    # pemeriksaan kebocoran
    assert out["train"][4].max() + PRED_LEN <= T1
    assert out["val"][4].min() >= T1 and out["val"][4].max() + PRED_LEN <= T2
    assert out["test"][4].min() >= T2 and out["trval"][4].max() + PRED_LEN <= T2
    return out


# ------------------------------------------------------------------ models
def build_informer(c_in, L, cfg, use_gp, head):
    m = InformerGP(c_in=c_in, c_out=1, seq_len=L, pred_len=PRED_LEN, d_model=cfg["d_model"],
                   n_heads=cfg["n_heads"], e_layers=cfg["e_layers"], d_layers=1,
                   kl_weight=1e-3, period2_init=cfg.get("period2"), use_gp=use_gp, head=head,
                   beta=cfg.get("beta", 0.0), loss_mode=cfg.get("loss_mode", "nll"),
                   ar_highway=cfg.get("ar_highway", False))
    m.compile(optimizer=Adam(cfg["lr"]), jit_compile=True)
    return m


def build_lstm(c_in, L, cfg):
    m = Sequential([tf.keras.Input(shape=(L, c_in))])
    for i in range(cfg["n_layers"]):
        m.add(LSTM(cfg["d_model"], return_sequences=i < cfg["n_layers"] - 1,     # LSTM satu arah (bukan BiLSTM)
                   kernel_initializer=Orthogonal(), recurrent_initializer=Orthogonal()))
        m.add(Dropout(cfg["dropout"]))
    m.add(Dense(PRED_LEN, kernel_initializer=GlorotNormal()))
    m.compile(optimizer=Adam(cfg["lr"]), loss="mse")
    return m


KINDS = {  # nama -> (builder, probabilistik?)
    "InformerGP":  lambda c, L, cfg: build_informer(c, L, cfg, True, "gauss"),
    "Informer-G":  lambda c, L, cfg: build_informer(c, L, cfg, False, "gauss"),   # Informer + Gaussian head
    "Informer":    lambda c, L, cfg: build_informer(c, L, cfg, False, "mse"),     # Informer deterministik
    "LSTM":        build_lstm,
}


def fit(kind, cfg, D, seed, epochs, use_val=True):
    reset_seed(seed)
    c_in = D["train"][0].shape[-1]
    L = D["train"][0].shape[1]
    m = KINDS[kind](c_in, L, cfg)
    if kind == "LSTM":
        xs = lambda k: D[k][0]; ys = lambda k: D[k][2][..., 0]
    else:
        xs = lambda k: [D[k][0], D[k][1]]; ys = lambda k: D[k][2]
    if use_val:
        es = EarlyStopping(monitor=cfg.get("monitor", "val_loss"), mode="min", patience=cfg["patience"],
                           restore_best_weights=True)
        h = m.fit(xs("train"), ys("train"), validation_data=(xs("val"), ys("val")),
                  epochs=epochs, batch_size=BATCH, verbose=0, callbacks=[es])
    else:
        h = m.fit(xs("trval"), ys("trval"), epochs=epochs, batch_size=BATCH, verbose=0)
    return m, h.history


def predict(kind, m, D, split, n_mc=30):
    Xe, Xd, Y, B, S = D[split]
    if kind == "LSTM":
        mu = m.predict(Xe, verbose=0)[..., None]; var = None
    elif kind == "InformerGP":
        f = tf.function(lambda a, b: m.forward([a, b], training=False, sample=True)[:2])
        ms, vs = [], []
        for _ in range(n_mc):          # sampling z dari posterior GP (sama dengan predict_mc)
            o = [f(Xe[i:i + 256], Xd[i:i + 256]) for i in range(0, len(Xe), 256)]
            ms.append(np.concatenate([a.numpy() for a, _ in o])); vs.append(np.concatenate([np.exp(b.numpy()) for _, b in o]))
        ms, vs = np.stack(ms), np.stack(vs)
        mu, var = ms.mean(0), vs.mean(0) + ms.var(0)
    else:
        mu, lv, _, _ = m.predict([Xe, Xd], batch_size=64, verbose=0)
        var = None if kind == "Informer" else np.exp(lv)
    return mu + B, var, Y + B          # kembali ke level (skala standar)


# ------------------------------------------------------------------ metrics (meter)
def metrics(y, mu, var, scaler):
    s, c = scaler.scale_[0], scaler.mean_[0]
    y_m, mu_m = y * s + c, mu * s + c
    e = mu_m - y_m
    out = dict(RMSE=float(np.sqrt(np.mean(e ** 2))), MAE=float(np.mean(np.abs(e))),
               MAPE=float(np.mean(np.abs(e / y_m)) * 100))
    if var is not None:
        from scipy.stats import norm
        sd = np.sqrt(var) * s
        zz = (y_m - mu_m) / sd
        out["NLL"] = float(np.mean(0.5 * np.log(2 * np.pi * sd ** 2) + 0.5 * zz ** 2))
        out["CRPS"] = float(np.mean(sd * (zz * (2 * norm.cdf(zz) - 1) + 2 * norm.pdf(zz) - 1 / np.sqrt(np.pi))))
        for lvl in (0.80, 0.90, 0.95):
            q = norm.ppf(0.5 + lvl / 2)
            lo, hi = mu_m - q * sd, mu_m + q * sd
            out[f"PICP{int(lvl*100)}"] = float(np.mean((y_m >= lo) & (y_m <= hi)))
            out[f"MPIW{int(lvl*100)}"] = float(np.mean(hi - lo))
    return out
