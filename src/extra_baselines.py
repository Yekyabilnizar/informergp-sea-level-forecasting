"""Additional comparison methods requested by Reviewer A, under the SAME protocol as src/exp.py.

Methods
  ProbLSTM : standard LSTM (same layers as the LSTM baseline) with a Gaussian output head
             (mean and log-variance per lead time), trained with beta-NLL (beta = 0.5), as InformerGP.
  DeepAR   : DeepAR-style autoregressive LSTM. Input at hour t = [z(t-1), time features(t)],
             Gaussian likelihood per step, teacher forcing in training, ancestral sampling
             (100 paths) for the 24-h forecast.
  GRU      : same as the LSTM baseline, with GRU cells (MSE loss).
  DLinear  : moving-average decomposition (kernel 25) + one linear layer per component (MSE loss).
  GPR      : Gaussian process regression (scikit-learn, exact GP), one GP per lead time,
             inputs = last P hourly values (+ time features of the target hour),
             kernel = Constant * RBF + White, hyperparameters by marginal likelihood.
  SARIMA   : SARIMA(p,d,q)(P,D,Q)_24 (statsmodels), parameters estimated once,
             24-h forecasts from every forecast origin with the fixed parameters.

Protocol (identical to the other models)
  * Splits by target hour: train [0,1600), validation [1600,1832), test [1832,2064).
  * Scaler fitted on train only (exp.load).
  * Selection by validation RMSE only, tuning seed 42, patience 10, max 150 epochs.
    Deep models use the same grid as InformerGP / LSTM: L {96,168} x time {none,tide}
    x target {raw,sdiff} x lr {1e-4,1e-3} (DeepAR: target raw only, see below).
  * Final models: refit on train+validation for the best validation epoch, seeds 41-50.
  * Output: results/extra/final/{KIND}_seed{seed}.npz with mu, sd, y (metres) and starts,
    the same format as results/iter2/final, so the same evaluation code can be used.
    GPR and SARIMA are deterministic and are stored once as seed 0.

usage
  python src/extra_baselines.py tune  KIND [MAX_EPOCHS]     # KIND in ProbLSTM, DeepAR, GRU, DLinear
  python src/extra_baselines.py final KIND
  python src/extra_baselines.py gpr
  python src/extra_baselines.py sarima
  python src/extra_baselines.py smoke                      # quick check, 1 epoch, nothing saved
"""
import os, sys, json, time, itertools
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp import *                     # keras_fit, _save_arrays, _load_arrays, _write_json, load, build_data, time_feats, metrics, reset_seed, T1, T2, T3, PRED_LEN, BATCH
from tensorflow.keras.layers import GRU, Input, Reshape, Lambda, Concatenate
import dataset
from exp import _save_arrays, _load_arrays, _write_json

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = dataset.PATH                                    # IGP_DATASET=2064 (default) or 2025
OUT = os.environ.get("IGP_EXTRA_OUT", os.path.join(ROOT, "results", "extra"))
GPR_STRIDE = 4 if dataset.DATASET == "2025" else 1     # exact GP: every 4th training window for the 8,753-h record
TUNE = os.path.join(OUT, "tune.jsonl")
FINAL = os.path.join(OUT, "final")
SEEDS = range(41, 51)
GRID = dict(L=[96, 168], time=["none", "tide"], target=["raw", "sdiff"], lr=[1e-4, 1e-3])
ARCH = dict(n_layers=3, d_model=64, dropout=0.01)      # same as the LSTM baseline
BETA = 0.5                                             # same beta-NLL as InformerGP (iteration 2)
LV_MIN, LV_MAX = -7.0, 5.0                             # same log-variance clip as InformerGP
DEEP = ("ProbLSTM", "DeepAR", "GRU", "DLinear")
PROB = ("ProbLSTM", "DeepAR", "GPR", "SARIMA")


# ------------------------------------------------------------------ losses
def beta_nll(y, out):
    """out = [mu (24), logvar (24)]; beta-NLL (Seitzer et al., 2022)."""
    mu, lv = out[:, :PRED_LEN], tf.clip_by_value(out[:, PRED_LEN:], LV_MIN, LV_MAX)
    nll = 0.5 * (lv + (y - mu) ** 2 / tf.exp(lv) + np.log(2 * np.pi))
    return tf.reduce_mean(tf.stop_gradient(tf.exp(BETA * lv)) * nll)


# ------------------------------------------------------------------ models
def build_rnn(c_in, L, cfg, cell=LSTM, prob=False):
    m = Sequential([Input(shape=(L, c_in))])
    for i in range(cfg["n_layers"]):
        m.add(cell(cfg["d_model"], return_sequences=i < cfg["n_layers"] - 1,
                   kernel_initializer=Orthogonal(), recurrent_initializer=Orthogonal()))
        m.add(Dropout(cfg["dropout"]))
    m.add(Dense(2 * PRED_LEN if prob else PRED_LEN, kernel_initializer=GlorotNormal()))
    m.compile(optimizer=Adam(cfg["lr"]), loss=beta_nll if prob else "mse")
    return m


def build_dlinear(c_in, L, cfg, k=25):
    """DLinear (Zeng et al., 2023) on the value channel; time features are not used by DLinear."""
    x = Input(shape=(L, c_in))
    v = Lambda(lambda a: a[..., :1])(x)
    pad = Lambda(lambda a: tf.concat([tf.repeat(a[:, :1], (k - 1) // 2, 1), a,
                                      tf.repeat(a[:, -1:], k // 2, 1)], 1))(v)
    trend = tf.keras.layers.AveragePooling1D(k, strides=1, padding="valid")(pad)
    season = tf.keras.layers.Subtract()([v, trend])
    f = lambda a: tf.keras.layers.Flatten()(a)
    y = tf.keras.layers.Add()([Dense(PRED_LEN)(f(trend)), Dense(PRED_LEN)(f(season))])
    m = tf.keras.Model(x, y)
    m.compile(optimizer=Adam(cfg["lr"]), loss="mse")
    return m


class DeepAR(tf.keras.Model):
    """Autoregressive LSTM with a Gaussian likelihood (Salinas et al., 2020), simplified to one series."""

    def __init__(s, cfg):
        super().__init__()
        s.rnns = [LSTM(cfg["d_model"], return_sequences=True, return_state=True,
                       kernel_initializer=Orthogonal(), recurrent_initializer=Orthogonal())
                  for _ in range(cfg["n_layers"])]
        s.drop = Dropout(cfg["dropout"])
        s.head = Dense(2, kernel_initializer=GlorotNormal())

    def step(s, x, states=None, training=False):
        h, new = x, []
        for i, r in enumerate(s.rnns):
            h, hs, cs = r(h, initial_state=None if states is None else states[i], training=training)
            h = s.drop(h, training=training)
            new.append([hs, cs])
        o = s.head(h)
        return o[..., 0], tf.clip_by_value(o[..., 1], LV_MIN, LV_MAX), new

    def call(s, x, training=False):
        mu, lv, _ = s.step(x, training=training)
        return tf.stack([mu, lv], -1)


def deepar_windows(z, tf_, a, b, L):
    """Sequences of length L+24 whose targets lie in [a,b). Input(t) = [z(t-1), tf(t)], target z(t)."""
    X, Y, S = [], [], []
    for s in range(max(a, L + 1), b - PRED_LEN + 1):
        t = np.arange(s - L, s + PRED_LEN)
        X.append(np.concatenate([z[t - 1], tf_[t]], 1)); Y.append(z[t, 0]); S.append(s)
    return np.asarray(X, np.float32), np.asarray(Y, np.float32), np.asarray(S)


def deepar_data(z, L, tkind):
    tf_ = time_feats(len(z), tkind)
    D = {k: deepar_windows(z, tf_, a, b, L) for k, (a, b) in
         {"train": (0, T1), "val": (T1, T2), "test": (T2, T3), "trval": (0, T2)}.items()}
    assert D["train"][2].max() + PRED_LEN <= T1 and D["test"][2].min() >= T2
    return D


def deepar_fit(cfg, D, seed, epochs, use_val=True, ckpt=None):
    reset_seed(seed)
    m = DeepAR(cfg)
    opt = Adam(cfg["lr"])
    m(D["train"][0][:2]); opt.build(m.trainable_variables)

    def loss_fn(x, y, training):
        out = m(x, training=training)
        mu, lv = out[..., 0], out[..., 1]
        nll = 0.5 * (lv + (y - mu) ** 2 / tf.exp(lv) + np.log(2 * np.pi))
        return tf.reduce_mean(tf.stop_gradient(tf.exp(BETA * lv)) * nll)

    @tf.function
    def train_step(x, y):
        with tf.GradientTape() as g:
            l = loss_fn(x, y, True)
        opt.apply_gradients(zip(g.gradient(l, m.trainable_variables), m.trainable_variables))
        return l

    tr = "train" if use_val else "trval"
    X, Y, _ = D[tr]
    hist, best, best_w, wait = {"loss": [], "val_loss": []}, np.inf, None, 0
    start, stopped = 0, False
    if ckpt:
        os.makedirs(ckpt, exist_ok=True)
        if os.path.exists(f"{ckpt}/state.json"):
            st = json.load(open(f"{ckpt}/state.json"))
            m.set_weights(_load_arrays(f"{ckpt}/cur.npz"))
            for v, a in zip(opt.variables, _load_arrays(f"{ckpt}/opt.npz")):
                v.assign(a)
            hist, best, wait, start, stopped = st["hist"], st["best"], st["wait"], st["epoch"] + 1, st["stopped"]
            if os.path.exists(f"{ckpt}/best.npz"):
                best_w = _load_arrays(f"{ckpt}/best.npz")
    for ep in range(start, epochs if not stopped else start):
        rng = np.random.default_rng([seed, ep])
        idx = rng.permutation(len(X))
        ls = [float(train_step(X[idx[i:i + BATCH]], Y[idx[i:i + BATCH]])) for i in range(0, len(X), BATCH)]
        hist["loss"].append(float(np.mean(ls)))
        if use_val:
            vl = float(loss_fn(D["val"][0], D["val"][1], False))
            hist["val_loss"].append(vl)
            if vl < best:
                best, best_w, wait = vl, m.get_weights(), 0
                if ckpt:
                    _save_arrays(f"{ckpt}/best.npz", best_w)
            else:
                wait += 1
                stopped = wait >= cfg["patience"]
        if ckpt:
            _save_arrays(f"{ckpt}/cur.npz", m.get_weights())
            _save_arrays(f"{ckpt}/opt.npz", [v.numpy() for v in opt.variables])
            _write_json(f"{ckpt}/state.json", dict(epoch=ep, best=best, wait=wait, hist=hist, stopped=stopped))
        if stopped:
            break
    if use_val and best_w is not None:
        m.set_weights(best_w)
    if not use_val:
        hist.pop("val_loss", None)
    return m, hist


def deepar_predict(m, D, split, n_paths=100, seed=0):
    """Condition on the L-hour history, then sample 24 steps ahead (ancestral sampling)."""
    X, Y, S = D[split]
    L = X.shape[1] - PRED_LEN
    rng = tf.random.Generator.from_seed(seed)
    _, _, st = m.step(X[:, :L], training=False)
    st = [[tf.repeat(h, n_paths, 0), tf.repeat(c, n_paths, 0)] for h, c in st]
    prev = tf.repeat(tf.constant(X[:, L, :1]), n_paths, 0)          # = z(s-1), known
    tfeat = tf.repeat(tf.constant(X[:, L:, 1:]), n_paths, 0)
    paths = []
    for h in range(PRED_LEN):
        x = tf.concat([prev, tfeat[:, h]], -1)[:, None]
        mu, lv, st = m.step(x, st, training=False)
        smp = mu[:, 0] + tf.exp(0.5 * lv[:, 0]) * rng.normal(tf.shape(mu[:, 0]))
        paths.append(smp); prev = smp[:, None]
    P = tf.stack(paths, 1).numpy().reshape(len(X), n_paths, PRED_LEN)
    return P.mean(1)[..., None], P.var(1)[..., None], Y[:, L:, None]


KINDS_X = {"ProbLSTM": lambda c, L, cfg: build_rnn(c, L, cfg, LSTM, prob=True),
           "GRU": lambda c, L, cfg: build_rnn(c, L, cfg, GRU),
           "DLinear": build_dlinear}


def fit_x(kind, cfg, D, seed, epochs, use_val=True, ckpt=None):
    if kind == "DeepAR":
        return deepar_fit(cfg, D, seed, epochs, use_val, ckpt)
    reset_seed(seed)
    Xe = D["train"][0]
    m = KINDS_X[kind](Xe.shape[-1], Xe.shape[1], cfg)
    y = lambda k: D[k][2][..., 0]
    if use_val:
        h = keras_fit(m, D["train"][0], y("train"), (D["val"][0], y("val")), epochs, cfg["patience"], ckpt)
    else:
        h = keras_fit(m, D["trval"][0], y("trval"), None, epochs, cfg["patience"], ckpt)
    return m, h


def predict_x(kind, m, D, split):
    if kind == "DeepAR":
        return deepar_predict(m, D, split)
    Xe, Xd, Y, B, S = D[split]
    o = m.predict(Xe, batch_size=256, verbose=0)
    if kind == "ProbLSTM":
        mu, var = o[:, :PRED_LEN, None], np.exp(np.clip(o[:, PRED_LEN:, None], LV_MIN, LV_MAX))
    else:
        mu, var = o[..., None], None
    return mu + B, var, Y + B


def data_x(kind, z, L, tk, tg):
    return deepar_data(z, L, tk) if kind == "DeepAR" else build_data(z, L, tk, tg)


def starts_x(kind, D, split):
    return D[split][2] if kind == "DeepAR" else D[split][4]


def save(kind, seed, mu, var, y, starts, sc, secs, hist=None):
    os.makedirs(FINAL, exist_ok=True)
    s, c = sc.scale_[0], sc.mean_[0]
    np.savez(f"{FINAL}/{kind}_seed{seed}.npz", mu=mu * s + c,
             sd=(np.sqrt(var) * s if var is not None else np.zeros(0)), y=y * s + c, starts=starts)
    if hist is not None:
        json.dump({k: [float(v) for v in vals] for k, vals in hist.items()},
                  open(f"{FINAL}/{kind}_seed{seed}_hist.json", "w"))
    rec = dict(kind=kind, seed=seed, **metrics(y, mu, var, sc), secs=round(secs))
    print(json.dumps(rec), flush=True)
    open(f"{FINAL}/runs.jsonl", "a").write(json.dumps(rec) + "\n")
    return rec


# ------------------------------------------------------------------ stage 1: tuning (validation only)
def tune(kind, max_ep=150, grid=GRID):
    os.makedirs(OUT, exist_ok=True)
    est, sc, z = load(DATA)
    done = set()
    if os.path.exists(TUNE):
        for l in open(TUNE):
            r = json.loads(l)
            if "L" in r:                              # SARIMA rows share this file and have no grid keys
                done.add((r["kind"], r["L"], r["time"], r["target"], r["lr"]))
    part = os.environ.get("TUNE_PART")               # "i/n": this worker takes every n-th configuration
    for j, (L, tk, tg, lr) in enumerate(itertools.product(*grid.values())):
        if kind == "DeepAR" and tg != "raw":      # DeepAR models the level autoregressively
            continue
        if (kind, L, tk, tg, lr) in done:
            continue
        if part and j % int(part.split("/")[1]) != int(part.split("/")[0]):
            continue
        D = data_x(kind, z, L, tk, tg)
        cfg = dict(ARCH, lr=lr, patience=10)
        t = time.time()
        ck = f"{OUT}/ckpt/tune_{kind}_L{L}_{tk}_{tg}_{lr}"
        m, h = fit_x(kind, cfg, D, 42, max_ep, ckpt=ck)
        mu, var, y = predict_x(kind, m, D, "val")
        rec = dict(kind=kind, L=L, time=tk, target=tg, lr=lr, best_epoch=int(np.argmin(h["val_loss"])) + 1,
                   max_epochs=max_ep, val=metrics(y, mu, var, sc), secs=round(time.time() - t))
        print(json.dumps(rec), flush=True)
        open(TUNE, "a").write(json.dumps(rec) + "\n")
        import shutil; shutil.rmtree(ck, ignore_errors=True)


def selected(kind):
    rows = [json.loads(l) for l in open(TUNE)] if os.path.exists(TUNE) else []
    cand = [r for r in rows if r["kind"] == kind and "L" in r]
    assert cand, f"run tune {kind} first"
    return min(cand, key=lambda r: r["val"]["RMSE"])


# ------------------------------------------------------------------ stage 2: refit, 10 seeds, test once
def final(kind, seeds=SEEDS):
    est, sc, z = load(DATA)
    b = selected(kind)
    D = data_x(kind, z, b["L"], b["time"], b["target"])
    cfg = dict(ARCH, lr=b["lr"], patience=10)
    for seed in seeds:
        if os.path.exists(f"{FINAL}/{kind}_seed{seed}.npz"):
            continue
        t = time.time()
        ck = f"{OUT}/ckpt/final_{kind}_seed{seed}"
        m, hist = fit_x(kind, cfg, D, seed, b["best_epoch"], use_val=False, ckpt=ck)
        mu, var, y = predict_x(kind, m, D, "test")
        save(kind, seed, mu, var, y, starts_x(kind, D, "test"), sc, time.time() - t, hist)
        import shutil; shutil.rmtree(ck, ignore_errors=True)


# ------------------------------------------------------------------ GP regression (deterministic)
def gpr_features(z, tf_, starts, P, h):
    lags = np.stack([z[s - P:s, 0] for s in starts])
    return np.concatenate([lags, tf_[starts + h]], 1)


def gpr_run(z, tk, P, fit_split, eval_split, n_restarts=2, ckpt=None):
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import ConstantKernel, RBF, WhiteKernel
    tf_ = time_feats(len(z), tk)
    rng = {"train": (0, T1), "val": (T1, T2), "test": (T2, T3), "trval": (0, T2)}
    st = lambda k: np.arange(max(rng[k][0], P), rng[k][1] - PRED_LEN + 1)
    sf, se = st(fit_split)[::GPR_STRIDE], st(eval_split)
    MU, VAR = [], []
    if ckpt:
        os.makedirs(ckpt, exist_ok=True)
    for h in range(PRED_LEN):
        f = f"{ckpt}/h{h}.npz" if ckpt else None
        if f and os.path.exists(f):                  # resume: this lead was fitted before an interruption
            c = np.load(f); MU.append(c["m"]); VAR.append(c["v"]); continue
        k = ConstantKernel(1.0) * RBF(length_scale=np.sqrt(P)) + WhiteKernel(1e-2)
        g = GaussianProcessRegressor(k, normalize_y=True, n_restarts_optimizer=n_restarts, random_state=0)
        g.fit(gpr_features(z, tf_, sf, P, h), z[sf + h, 0])
        m, s = g.predict(gpr_features(z, tf_, se, P, h), return_std=True)
        MU.append(m); VAR.append(s ** 2)
        if f:
            np.savez(f + ".tmp.npz", m=m, v=s ** 2); os.replace(f + ".tmp.npz", f)
    Y = np.stack([z[s:s + PRED_LEN, 0] for s in se])
    return np.stack(MU, 1)[..., None], np.stack(VAR, 1)[..., None], Y[..., None], se


def gpr(grid=dict(P=[24, 48], time=["none", "tide"])):
    est, sc, z = load(DATA)
    os.makedirs(OUT, exist_ok=True)
    recs = {}
    if os.path.exists(TUNE):                         # resume: keep configurations already evaluated
        for l in open(TUNE):
            r = json.loads(l)
            if r["kind"] == "GPR":
                recs[(r["P"], r["time"])] = r
    for P, tk in itertools.product(grid["P"], grid["time"]):
        if (P, tk) in recs:
            continue
        t = time.time()
        mu, var, y, _ = gpr_run(z, tk, P, "train", "val", ckpt=f"{OUT}/ckpt/gpr_val_P{P}_{tk}")
        r = dict(kind="GPR", P=P, time=tk, val=metrics(y, mu, var, sc), secs=round(time.time() - t))
        print(json.dumps(r), flush=True); open(TUNE, "a").write(json.dumps(r) + "\n"); recs[(P, tk)] = r
    b = min(recs.values(), key=lambda r: r["val"]["RMSE"])
    t = time.time()
    mu, var, y, se = gpr_run(z, b["time"], b["P"], "trval", "test", ckpt=f"{OUT}/ckpt/gpr_test")
    return save("GPR", 0, mu, var, y, se, sc, time.time() - t)


# ------------------------------------------------------------------ SARIMA (deterministic)
def sarima_forecasts(params, order, sorder, z, starts):
    """Fixed parameters; the 24-h forecast from origin s uses only the observations before s
    (dynamic prediction from s on a Kalman filter run over the series)."""
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    r = SARIMAX(z[:starts[-1] + PRED_LEN, 0], order=order, seasonal_order=sorder).filter(params)
    MU, VAR = [], []
    for s in starts:
        f = r.get_prediction(start=s, end=s + PRED_LEN - 1, dynamic=True)
        MU.append(f.predicted_mean); VAR.append(f.var_pred_mean)
    Y = np.stack([z[s:s + PRED_LEN, 0] for s in starts])
    return np.asarray(MU)[..., None], np.asarray(VAR)[..., None], Y[..., None]


def sarima(orders=((1, 0, 1), (2, 0, 1), (2, 1, 1)), sorders=((0, 1, 1, 24), (1, 1, 1, 24))):
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    est, sc, z = load(DATA)
    os.makedirs(OUT, exist_ok=True)
    val_st, test_st = np.arange(T1, T2 - PRED_LEN + 1), np.arange(T2, T3 - PRED_LEN + 1)
    recs = []
    for o, so in itertools.product(orders, sorders):
        t = time.time()
        fit = SARIMAX(z[:T1, 0], order=o, seasonal_order=so).fit(disp=False, maxiter=200)
        mu, var, y = sarima_forecasts(fit.params, o, so, z, val_st)
        r = dict(kind="SARIMA", order=o, seasonal_order=so, aic=float(fit.aic),
                 val=metrics(y, mu, var, sc), secs=round(time.time() - t))
        print(json.dumps(r), flush=True); open(TUNE, "a").write(json.dumps(r) + "\n"); recs.append(r)
    b = min(recs, key=lambda r: r["val"]["RMSE"])
    o, so = tuple(b["order"]), tuple(b["seasonal_order"])
    t = time.time()
    fit = SARIMAX(z[:T2, 0], order=o, seasonal_order=so).fit(disp=False, maxiter=200)
    mu, var, y = sarima_forecasts(fit.params, o, so, z, test_st)
    return save("SARIMA", 0, mu, var, y, test_st, sc, time.time() - t)


# ------------------------------------------------------------------ smoke test (nothing saved)
def smoke():
    est, sc, z = load(DATA)
    for kind in DEEP:
        D = data_x(kind, z, 96, "tide", "raw")
        cfg = dict(ARCH, lr=1e-3, patience=10)
        m, h = fit_x(kind, cfg, D, 42, 1)
        mu, var, y = predict_x(kind, m, D, "test")
        n_test = dataset.TEST_N - PRED_LEN + 1
        assert mu.shape == y.shape == (n_test, PRED_LEN, 1), (kind, mu.shape, y.shape)
        assert len(starts_x(kind, D, "test")) == n_test
        print(kind, "ok", {k: round(v, 4) for k, v in metrics(y, mu, var, sc).items()}, flush=True)
    mu, var, y, se = gpr_run(z, "none", 24, "train", "val", n_restarts=0)
    print("GPR ok", mu.shape, round(metrics(y, mu, var, sc)["RMSE"], 4))
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    fit = SARIMAX(z[:T1, 0], order=(1, 0, 1), seasonal_order=(0, 1, 1, 24)).fit(disp=False, maxiter=20)
    mu, var, y = sarima_forecasts(fit.params, (1, 0, 1), (0, 1, 1, 24), z, np.arange(T2, T2 + 3))
    print("SARIMA ok", mu.shape)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "tune":
        tune(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 150)
    elif cmd == "final":
        final(sys.argv[2], [int(v) for v in sys.argv[3].split(",")] if len(sys.argv) > 3 else SEEDS)
    elif cmd == "gpr":
        gpr()
    elif cmd == "sarima":
        sarima()
    elif cmd == "smoke":
        smoke()
