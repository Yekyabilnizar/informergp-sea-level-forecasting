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
from tensorflow.keras.layers import LSTM, Dense, Dropout, Bidirectional
from tensorflow.keras.initializers import Orthogonal, GlorotNormal

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models import InformerGP, predict_mc
from dataset import DATASET, TRAIN_N, VAL_N, TEST_N, T1, T2, T3, BATCH, START_WIB

PRED_LEN, LABEL_LEN = 24, 48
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
    for s in range(max(t_start, L, LABEL_LEN), t_end - PRED_LEN + 1):   # LABEL_LEN: decoder history (matters only for L < 48)
        Xe.append(full[s - L:s])
        dec_val = np.concatenate([z[s - LABEL_LEN:s], np.zeros((PRED_LEN, 1), np.float32)])
        Xd.append(np.concatenate([dec_val, tf_[s - LABEL_LEN:s + PRED_LEN]], 1))
        base = z[s - 24:s] if target == "sdiff" else np.zeros((PRED_LEN, 1), np.float32)
        Y.append(z[s:s + PRED_LEN] - base); B.append(base); S.append(s)
    a = lambda v: np.asarray(v, np.float32)
    return a(Xe), a(Xd), a(Y), a(B), np.asarray(S)


def build_data(z, L, tkind, target):
    tf_ = time_feats(len(z), tkind)
    out = {}
    for name, (a, b) in {"train": (0, T1), "val": (T1, T2), "test": (T2, T3), "trval": (0, T2)}.items():
        out[name] = make_windows(z, tf_, a, b, L, target)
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
                   beta=cfg.get("beta", 0.0), kernel=cfg.get("kernel", "per+se"),
                   learn_period=cfg.get("learn_period", True))
    m.compile(optimizer=Adam(cfg["lr"]), jit_compile=True)
    return m


def build_lstm(c_in, L, cfg, bidirectional=False):
    """Stacked LSTM. bidirectional=True gives the BiLSTM of the original notebook."""
    m = Sequential([tf.keras.Input(shape=(L, c_in))])
    for i in range(cfg["n_layers"]):
        layer = LSTM(cfg["d_model"], return_sequences=i < cfg["n_layers"] - 1,
                     kernel_initializer=Orthogonal(), recurrent_initializer=Orthogonal())
        m.add(Bidirectional(layer) if bidirectional else layer)
        m.add(Dropout(cfg["dropout"]))
    m.add(Dense(PRED_LEN, kernel_initializer=GlorotNormal()))
    m.compile(optimizer=Adam(cfg["lr"]), loss="mse")
    return m


KINDS = {  # nama -> (builder, probabilistik?)
    "InformerGP":  lambda c, L, cfg: build_informer(c, L, cfg, True, "gauss"),
    "Informer-G":  lambda c, L, cfg: build_informer(c, L, cfg, False, "gauss"),   # Informer + Gaussian head
    "Informer":    lambda c, L, cfg: build_informer(c, L, cfg, False, "mse"),     # Informer deterministik
    # kernel sensitivity (InformerGP configuration, only the GP kernel changed)
    "InformerGP-per":   lambda c, L, cfg: build_informer(c, L, dict(cfg, kernel="per"), True, "gauss"),
    "InformerGP-se":    lambda c, L, cfg: build_informer(c, L, dict(cfg, kernel="se"), True, "gauss"),
    "InformerGP-fixp":  lambda c, L, cfg: build_informer(c, L, dict(cfg, learn_period=False), True, "gauss"),
    "LSTM":        build_lstm,                                                     # standard (unidirectional) LSTM
    "BiLSTM":      lambda c, L, cfg: build_lstm(c, L, cfg, bidirectional=True),   # original notebook
}


class _Resumable(tf.keras.callbacks.Callback):
    """Early stopping on val_loss (restore best weights) plus a checkpoint after every epoch,
    so a run stopped by the compute environment continues from its last finished epoch."""

    def __init__(s, path, patience, use_val, state=None):
        super().__init__()
        s.path, s.patience, s.use_val = path, patience, use_val
        st = state or {}
        s.best, s.wait, s.hist = st.get("best", np.inf), st.get("wait", 0), st.get("hist", {})

    def on_epoch_end(s, epoch, logs=None):
        for k, v in (logs or {}).items():
            s.hist.setdefault(k, []).append(float(v))
        stop = False
        if s.use_val:
            v = float(logs["val_loss"])
            if v < s.best:
                s.best, s.wait = v, 0
                if s.path:
                    _save_arrays(f"{s.path}/best.npz", s.model.get_weights())
                else:
                    s.best_w = s.model.get_weights()
            else:
                s.wait += 1
                stop = s.wait >= s.patience
            if stop:
                s.model.stop_training = True
        if s.path:
            _save_arrays(f"{s.path}/cur.npz", s.model.get_weights())
            _save_arrays(f"{s.path}/opt.npz", [v.numpy() for v in s.model.optimizer.variables])
            _write_json(f"{s.path}/state.json", dict(epoch=epoch, best=s.best, wait=s.wait, hist=s.hist, stopped=stop))


def _save_arrays(f, arrs):
    np.savez(f + ".tmp.npz", *arrs)
    os.replace(f + ".tmp.npz", f)


def _load_arrays(f):
    z = np.load(f)
    return [z[f"arr_{i}"] for i in range(len(z.files))]


def _write_json(f, obj):
    json.dump(obj, open(f + ".tmp", "w"))
    os.replace(f + ".tmp", f)


def keras_fit(m, x, y, val, epochs, patience, ckpt=None, batch_size=None):
    """model.fit with early stopping (val given) or a fixed number of epochs (val None), resumable via ckpt dir."""
    use_val = val is not None
    state = None
    if ckpt:
        os.makedirs(ckpt, exist_ok=True)
        if os.path.exists(f"{ckpt}/state.json"):
            state = json.load(open(f"{ckpt}/state.json"))
    xb = [a[:2] for a in x] if isinstance(x, list) else x[:2]
    m(xb)                                            # build the model
    m.optimizer.build(m.trainable_variables)         # build the optimizer state
    start = 0
    if state:
        m.set_weights(_load_arrays(f"{ckpt}/cur.npz"))
        for v, a in zip(m.optimizer.variables, _load_arrays(f"{ckpt}/opt.npz")):
            v.assign(a)
        start = state["epoch"] + 1
    cb = _Resumable(ckpt, patience, use_val, state)
    if not (state and state.get("stopped")) and start < epochs:
        m.fit(x, y, validation_data=val, epochs=epochs, initial_epoch=start, batch_size=batch_size or BATCH,
              verbose=0, callbacks=[cb])
    if use_val:                                      # weights of the best validation epoch
        if ckpt and os.path.exists(f"{ckpt}/best.npz"):
            m.set_weights(_load_arrays(f"{ckpt}/best.npz"))
        elif hasattr(cb, "best_w"):
            m.set_weights(cb.best_w)
    return cb.hist


def fit(kind, cfg, D, seed, epochs, use_val=True, ckpt=None):
    reset_seed(seed)
    c_in = D["train"][0].shape[-1]
    L = D["train"][0].shape[1]
    m = KINDS[kind](c_in, L, cfg)
    if kind in ("LSTM", "BiLSTM"):
        xs = lambda k: D[k][0]; ys = lambda k: D[k][2][..., 0]
    else:
        xs = lambda k: [D[k][0], D[k][1]]; ys = lambda k: D[k][2]
    if use_val:
        hist = keras_fit(m, xs("train"), ys("train"), (xs("val"), ys("val")), epochs, cfg["patience"], ckpt)
    else:
        hist = keras_fit(m, xs("trval"), ys("trval"), None, epochs, cfg["patience"], ckpt)
    return m, hist


def predict(kind, m, D, split, n_mc=30):
    Xe, Xd, Y, B, S = D[split]
    if kind in ("LSTM", "BiLSTM"):
        mu = m.predict(Xe, verbose=0)[..., None]; var = None
    elif kind.startswith("InformerGP"):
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
