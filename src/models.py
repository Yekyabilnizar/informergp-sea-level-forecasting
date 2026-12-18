import numpy as np
import tensorflow as tf
import math
import numpy as np

class TriangularCausalMask:
    def __init__(self, B, L):
        mask = tf.linalg.band_part(tf.ones((B, 1, L, L)), 0, -1)
        mask = mask - tf.linalg.band_part(tf.ones((B, 1, L, L)), 0, 0)
        self._mask = tf.cast(mask, tf.float32)

    @property
    def mask(self):
        return self._mask

class ProbMask:
    def __init__(self, B, H, L, index, scores):
        _mask = tf.linalg.band_part(tf.ones((L, scores.shape[-1])), 0, -1)
        _mask = _mask - tf.linalg.band_part(tf.ones((L, scores.shape[-1])), 0, 0)
        _mask = tf.broadcast_to(_mask, (B, H, L, scores.shape[-1]))

        indicator = tf.gather(_mask, index, axis=2)
        self._mask = indicator

    @property
    def mask(self):
        return self._mask

class FullAttention(tf.keras.layers.Layer):
    def __init__(self, mask_flag=True, scale=None, attention_dropout=0.1):
        super().__init__()
        self.mask_flag = mask_flag
        self.scale = scale
        self.dropout = tf.keras.layers.Dropout(attention_dropout)

    def call(self, Q, K, V, attn_mask=None):
        d = tf.cast(tf.shape(Q)[-1], tf.float32)
        scale = self.scale or 1.0 / tf.sqrt(d)

        scores = tf.einsum("bhqd,bhkd->bhqk", Q, K) * scale

        if self.mask_flag and attn_mask is not None:
            scores -= 1e9 * attn_mask

        A = tf.nn.softmax(scores, axis=-1)
        A = self.dropout(A)

        return tf.einsum("bhqk,bhkd->bhqd", A, V)

class ProbAttention(tf.keras.layers.Layer):
    def __init__(self, factor=5, scale=None, attention_dropout=0.1):
        super().__init__()
        self.factor = factor
        self.scale = scale
        self.dropout = tf.keras.layers.Dropout(attention_dropout)

    def call(self, Q, K, V, attn_mask=None):
        # Q, K, V: (B, H, L, D)
        B = tf.shape(Q)[0]
        H = tf.shape(Q)[1]
        L = tf.shape(Q)[2]
        D = tf.shape(Q)[3]

        scale = self.scale or 1.0 / tf.sqrt(tf.cast(D, tf.float32))

        # FULL ATTENTION

        scores = tf.einsum("bhld,bhmd->bhlm", Q, K) * scale
        A = tf.nn.softmax(scores, axis=-1)
        A = self.dropout(A)
        full_context = tf.einsum("bhlm,bhmd->bhld", A, V)

        # SPARSITY MEASURE

        sparsity = tf.reduce_max(scores, axis=-1) - tf.reduce_mean(scores, axis=-1)

        n_top = tf.maximum(
            1,
            tf.cast(self.factor * tf.math.log(tf.cast(L, tf.float32)), tf.int32)
        )

        top_idx = tf.math.top_k(sparsity, n_top).indices  # (B, H, n_top)

        # 3. BUILD BOOLEAN MASK

        one_hot = tf.one_hot(top_idx, depth=L)     # (B,H,n_top,L)
        one_hot = tf.cast(one_hot, tf.bool)        # CAST

        top_mask = tf.reduce_any(one_hot, axis=2) # (B,H,L)
        top_mask = tf.expand_dims(top_mask, -1)   # (B,H,L,1)

        # 4. MEAN CONTEXT

        mean_context = tf.reduce_mean(V, axis=2, keepdims=True)
        mean_context = tf.tile(mean_context, [1, 1, L, 1])

        # 5. COMBINE

        context = tf.where(top_mask, full_context, mean_context)

        return context

class AttentionLayer(tf.keras.layers.Layer):
    def __init__(self, attention, d_model, n_heads):
        super().__init__()
        self.attention = attention
        self.n_heads = n_heads
        self.d_head = d_model // n_heads

        self.q = tf.keras.layers.Dense(d_model)
        self.k = tf.keras.layers.Dense(d_model)
        self.v = tf.keras.layers.Dense(d_model)
        self.o = tf.keras.layers.Dense(d_model)

    def call(self, inputs, attn_mask=None):
        Q, K, V = inputs
        B = tf.shape(Q)[0]

        Q = tf.reshape(self.q(Q), (B, -1, self.n_heads, self.d_head))
        K = tf.reshape(self.k(K), (B, -1, self.n_heads, self.d_head))
        V = tf.reshape(self.v(V), (B, -1, self.n_heads, self.d_head))

        Q, K, V = map(lambda x: tf.transpose(x, [0, 2, 1, 3]), (Q, K, V))
        out = self.attention(Q, K, V, attn_mask)
        out = tf.transpose(out, [0, 2, 1, 3])

        return self.o(tf.reshape(out, (B, -1, self.n_heads * self.d_head)))

class PositionalEmbedding(tf.keras.layers.Layer):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = np.zeros((max_len, d_model))
        pos = np.arange(max_len)[:, None]
        div = np.exp(np.arange(0, d_model, 2) * -(math.log(10000.0) / d_model))
        pe[:, 0::2] = np.sin(pos * div)
        pe[:, 1::2] = np.cos(pos * div)
        self.pe = tf.constant(pe[None], tf.float32)

    def call(self, x):
        return self.pe[:, :tf.shape(x)[1]]

class TokenEmbedding(tf.keras.layers.Layer):
    def __init__(self, c_in, d_model):
        super().__init__()
        self.conv = tf.keras.layers.Conv1D(d_model, 3, padding="causal")

    def call(self, x):
        return self.conv(x)

class DataEmbedding(tf.keras.layers.Layer):
    """X_emb = Conv1D(X_value) + PE + Dense(X_time).  Kanal 0..c_val-1 = nilai, sisanya = fitur waktu."""
    def __init__(self, c_in, d_model, dropout=0.1, c_val=1):
        super().__init__()
        self.c_val, self.has_time = c_val, c_in > c_val
        self.val = TokenEmbedding(c_val, d_model)
        self.pos = PositionalEmbedding(d_model)
        if self.has_time:
            self.time = tf.keras.layers.Dense(d_model, use_bias=False)   # [BARU] temporal embedding X_time
        self.dropout = tf.keras.layers.Dropout(dropout)

    def call(self, x):
        e = self.val(x[..., :self.c_val]) + self.pos(x)
        if self.has_time:
            e = e + self.time(x[..., self.c_val:])
        return self.dropout(e)

class EncoderLayer(tf.keras.layers.Layer):
    def __init__(self, attn, d_model, d_ff=4, dropout=0.1):
        super().__init__()
        self.attn = attn
        self.ffn = tf.keras.Sequential([
            tf.keras.layers.Dense(d_model * d_ff, activation="gelu"),
            tf.keras.layers.Dense(d_model)
        ])
        self.norm1 = tf.keras.layers.LayerNormalization()
        self.norm2 = tf.keras.layers.LayerNormalization()
        self.dropout = tf.keras.layers.Dropout(dropout)

    def call(self, x, attn_mask=None):
        x = self.norm1(x + self.dropout(self.attn([x, x, x], attn_mask)))
        return self.norm2(x + self.dropout(self.ffn(x)))

class Encoder(tf.keras.layers.Layer):
    def __init__(self, layers):
        super().__init__()
        self.layers = layers

    def call(self, x, attn_mask=None):
        for layer in self.layers:
            x = layer(x, attn_mask)
        return x

class DecoderLayer(tf.keras.layers.Layer):
    def __init__(self, self_attn, cross_attn, d_model):
        super().__init__()
        self.self_attn = self_attn
        self.cross_attn = cross_attn
        self.ffn = tf.keras.Sequential([
            tf.keras.layers.Dense(4 * d_model, activation="gelu"),
            tf.keras.layers.Dense(d_model)
        ])
        self.norms = [tf.keras.layers.LayerNormalization() for _ in range(3)]

    def call(self, x, enc, self_mask=None, cross_mask=None):
        x = self.norms[0](x + self.self_attn([x, x, x], self_mask))
        x = self.norms[1](x + self.cross_attn([x, enc, enc], cross_mask))
        return self.norms[2](x + self.ffn(x))

class Decoder(tf.keras.layers.Layer):
    def __init__(self, layers):
        super().__init__()
        self.layers = layers

    def call(self, x, enc, self_mask=None, cross_mask=None):
        for layer in self.layers:
            x = layer(x, enc, self_mask, cross_mask)
        return x

class Informer(tf.keras.Model):
    def __init__(self, c_in, c_out, seq_len, pred_len,
                 d_model=512, n_heads=8, e_layers=3, d_layers=2):
        super().__init__()
        self.pred_len = pred_len

        self.enc_emb = DataEmbedding(c_in, d_model)
        self.dec_emb = DataEmbedding(c_in, d_model)

        self.encoder = Encoder([
            EncoderLayer(
                AttentionLayer(ProbAttention(False), d_model, n_heads),
                d_model
            ) for _ in range(e_layers)
        ])

        self.decoder = Decoder([
            DecoderLayer(
                AttentionLayer(FullAttention(True), d_model, n_heads),
                AttentionLayer(FullAttention(False), d_model, n_heads),
                d_model
            ) for _ in range(d_layers)
        ])

        self.proj = tf.keras.layers.Dense(c_out)

    def call(self, inputs):
        x_enc, x_dec = inputs
        enc_out = self.encoder(self.enc_emb(x_enc))
        dec_out = self.decoder(self.dec_emb(x_dec), enc_out)
        return self.proj(dec_out[:, -self.pred_len:])


# >>> [DIUBAH] InformerGP dengan PRIOR GAUSSIAN PROCESS sebelum decoder
# ----------------------------------------------------------------------------
# Alur: H_enc = Encoder(X_enc)
#       z ~ q(z | H_enc) = N(mu, D K D),  prior p(z) = GP(0, K)  (sumbu waktu encoder)
#       H~ = H_enc + W_z z                (⊕ : proyeksi lalu dijumlahkan)
#       Decoder(start token + nol, causal mask, cross-attention ke H~) -> mean, log-varians
# Kernel K = Periodik (periode awal 12,42 jam, konstituen M2) + SE + 0,05*I, semua dilatih.
# Sampel: z = mu + s ⊙ (L eps), L = chol(K).  KL[q||p] dihitung bentuk tertutup.
# Loss  : NLL Gaussian + kl_weight * KL
# ----------------------------------------------------------------------------

class GPPriorLayer(tf.keras.layers.Layer):
    def __init__(self, seq_len, d_model, d_z=16, period_init=12.42,
                 lp_init=1.0, ls_init=24.0, jitter=5e-2, period2_init=None):
        super().__init__()
        self.two_periods = period2_init is not None
        self.seq_len, self.d_z, self.jitter = seq_len, d_z, jitter
        inv_sp = lambda v: float(np.log(np.expm1(v)))          # invers softplus
        def w(name, v):
            return self.add_weight(name=name, shape=(), initializer=tf.constant_initializer(inv_sp(v)))
        self.raw_period = w("raw_period", period_init)          # p
        self.raw_lp     = w("raw_lp", lp_init)                  # l_p
        self.raw_ls     = w("raw_ls", ls_init)                  # l_s
        self.raw_ap     = w("raw_ap", 0.8)                      # a_p
        self.raw_as     = w("raw_as", 0.5)                      # a_s
        if self.two_periods:                                    # [BARU] periodik ke-2 (K1, 23,93 jam)
            self.raw_period2 = w("raw_period2", period2_init)
            self.raw_lp2     = w("raw_lp2", lp_init)
            self.raw_ap2     = w("raw_ap2", 0.8)
        self.mu_layer   = tf.keras.layers.Dense(d_z)            # mu(H)
        self.logs_layer = tf.keras.layers.Dense(d_z)            # log s(H)
        self.proj       = tf.keras.layers.Dense(d_model)        # W_z

    def kernel_params(self):
        sp = tf.nn.softplus
        return dict(period=sp(self.raw_period), l_per=sp(self.raw_lp), l_se=sp(self.raw_ls),
                    amp_per=sp(self.raw_ap), amp_se=sp(self.raw_as),
                    **(dict(period2=sp(self.raw_period2), l_per2=sp(self.raw_lp2), amp_per2=sp(self.raw_ap2))
                       if self.two_periods else {}))

    def kernel_matrix(self):
        p = self.kernel_params()
        t = tf.range(self.seq_len, dtype=tf.float32)
        tau = tf.abs(t[:, None] - t[None, :])
        k_per = p["amp_per"]**2 * tf.exp(-2.0 * tf.sin(np.pi * tau / p["period"])**2 / p["l_per"]**2)
        if self.two_periods:
            k_per = k_per + p["amp_per2"]**2 * tf.exp(-2.0 * tf.sin(np.pi * tau / p["period2"])**2 / p["l_per2"]**2)
        k_se  = p["amp_se"]**2 * tf.exp(-tau**2 / (2.0 * p["l_se"]**2))
        return k_per + k_se + self.jitter * tf.eye(self.seq_len)

    def call(self, H, sample=False):
        K  = self.kernel_matrix()
        Lc = tf.linalg.cholesky(K)
        mu = self.mu_layer(H)                                    # (B, L, d_z)
        log_s = tf.clip_by_value(self.logs_layer(H), -5.0, 2.0)
        s = tf.exp(log_s)
        if sample:
            eps = tf.random.normal(tf.shape(mu))
            z = mu + s * tf.einsum("ij,bjk->bik", Lc, eps)       # reparameterization via Cholesky
        else:
            z = mu
        # KL[N(mu, DKD) || N(0,K)] = 1/2 [tr(K^-1 DKD) + mu^T K^-1 mu - L - 2 sum log s]
        L = self.seq_len
        Kinv = tf.linalg.cholesky_solve(Lc, tf.eye(L))
        mu_flat = tf.reshape(tf.transpose(mu, [1, 0, 2]), (L, -1))          # (L, B*d_z)
        maha = tf.reduce_sum(mu_flat * tf.linalg.cholesky_solve(Lc, mu_flat), 0)
        s_t = tf.transpose(s, [0, 2, 1])                                    # (B, d_z, L)
        trace = tf.einsum("bci,ij,bcj->bc", s_t, Kinv * tf.transpose(K), s_t)
        kl = 0.5 * (trace + tf.reshape(maha, tf.shape(trace)) - float(L)
                    - 2.0 * tf.reduce_sum(log_s, axis=1))
        kl = tf.reduce_mean(tf.reduce_sum(kl, -1)) / float(L * self.d_z)
        return H + self.proj(z), kl, mu, log_s


class InformerGP(tf.keras.Model):
    def __init__(self, c_in, c_out, seq_len, pred_len, d_model=64, n_heads=4,
                 e_layers=2, d_layers=1, kl_weight=1e-3, d_z=16, period_init=12.42,
                 period2_init=None, use_gp=True, head="gauss", beta=0.0, loss_mode="nll",
                 ar_highway=False):
        super().__init__()
        # ar_highway=True: a linear autoregressive path (LSTNet-style, Lai et al., 2018) maps the
        # encoder's value channel (seq_len past values) to the pred_len outputs and is added to the
        # predictive mean. The linear path carries the harmonic tide; the Informer models the rest.
        self.ar_highway = ar_highway
        if ar_highway:
            self.ar = tf.keras.layers.Dense(pred_len)
            # ReZero-style gate (Bachlechner et al., 2021): the Informer branch starts at zero weight,
            # so training starts from the linear AR model and adds the branch only where it helps.
            self.branch_gate = self.add_weight(name="branch_gate", shape=(),
                                               initializer="zeros") if ar_highway == "gated" else None
        # loss_mode="nll": Gaussian NLL for mean and variance together (iterations 1-2).
        # loss_mode="decoupled": the mean is fitted with MSE; the variance head is fitted with the NLL
        # of stop_gradient(mean), so a large predicted variance cannot hide errors of the mean
        # (cf. Skafte et al., 2019; Seitzer et al., 2022). The GP KL term is unchanged.
        self.loss_mode = loss_mode
        self.pred_len, self.kl_weight = pred_len, kl_weight
        # beta-NLL (Seitzer et al., 2022): each point's NLL is weighted by stop_gradient(var**beta).
        # beta = 0 gives the ordinary Gaussian NLL (iteration 1); beta = 0.5 is used in iteration 2.
        self.beta = float(beta)
        self.use_gp, self.head = use_gp, head          # [BARU] untuk ablasi
        self.enc_emb = DataEmbedding(c_in, d_model)
        self.dec_emb = DataEmbedding(c_in, d_model)
        self.encoder = Encoder([
            EncoderLayer(AttentionLayer(ProbAttention(), d_model, n_heads), d_model)
            for _ in range(e_layers)])
        if use_gp:
            self.gp_prior = GPPriorLayer(seq_len, d_model, d_z, period_init=period_init,
                                         period2_init=period2_init)
        self.decoder = Decoder([
            DecoderLayer(AttentionLayer(FullAttention(True), d_model, n_heads),
                         AttentionLayer(FullAttention(False), d_model, n_heads), d_model)
            for _ in range(d_layers)])
        self.out_proj    = tf.keras.layers.Dense(c_out)     # mean
        self.logvar_proj = tf.keras.layers.Dense(c_out)     # log-varians

    def forward(self, inputs, training=False, sample=False):
        x_enc, x_dec = inputs
        enc_out = self.encoder(self.enc_emb(x_enc, training=training), training=training)
        if self.use_gp:
            enc_out, kl, mu_z, log_s = self.gp_prior(enc_out, sample=sample)  # H_enc ⊕ z
        else:
            kl, mu_z, log_s = tf.constant(0.0), tf.zeros((1,)), tf.zeros((1,))
        L_dec = tf.shape(x_dec)[1]
        causal = 1.0 - tf.linalg.band_part(tf.ones(tf.stack([L_dec, L_dec])), -1, 0)  # causal mask
        dec_out = self.decoder(self.dec_emb(x_dec, training=training), enc_out,
                               self_mask=causal, training=training)
        dec_pred = dec_out[:, -self.pred_len:]
        mean = self.out_proj(dec_pred)
        if self.ar_highway:
            if self.branch_gate is not None:
                mean = self.branch_gate * mean
            mean = mean + self.ar(x_enc[..., 0])[..., None]
        logvar = tf.clip_by_value(self.logvar_proj(dec_pred), -7.0, 5.0)
        return mean, logvar, kl, mu_z, log_s

    def call(self, inputs, training=False):
        # z = mu saat predict biasa (deterministik). Untuk interval pakai predict_mc().
        mean, logvar, _, mu_z, log_s = self.forward(inputs, training=training, sample=training)
        return mean, logvar, mu_z, log_s          # 4 keluaran, sama seperti versi lama

    def _loss(self, y, mean, logvar, kl):
        if self.head == "mse":                          # Informer deterministik (baseline)
            mse = tf.reduce_mean(tf.square(y - mean))
            return mse, mse
        nll_pt = 0.5 * (tf.math.log(2.0 * np.pi) + logvar
                        + tf.square(y - mean) / (tf.exp(logvar) + 1e-6))
        nll = tf.reduce_mean(nll_pt)
        if self.loss_mode == "decoupled":
            m_sg = tf.stop_gradient(mean)
            nll_var = tf.reduce_mean(0.5 * (tf.math.log(2.0 * np.pi) + logvar
                                            + tf.square(y - m_sg) / (tf.exp(logvar) + 1e-6)))
            return tf.reduce_mean(tf.square(y - mean)) + nll_var + self.kl_weight * kl, nll
        if self.beta > 0:
            w = tf.stop_gradient(tf.exp(self.beta * logvar))
            return tf.reduce_mean(w * nll_pt) + self.kl_weight * kl, nll
        return nll + self.kl_weight * kl, nll

    def train_step(self, data):
        (x_enc, x_dec), y_true = data
        with tf.GradientTape() as tape:
            mean, logvar, kl, _, _ = self.forward([x_enc, x_dec], training=True, sample=True)
            loss, nll = self._loss(y_true, mean, logvar, kl)
        grads = tape.gradient(loss, self.trainable_variables)
        self.optimizer.apply_gradients(zip(grads, self.trainable_variables))
        return {"loss": loss, "nll": nll, "kl": kl}

    def test_step(self, data):
        (x_enc, x_dec), y_true = data
        mean, logvar, kl, _, _ = self.forward([x_enc, x_dec], training=False, sample=False)
        loss, nll = self._loss(y_true, mean, logvar, kl)
        return {"loss": loss, "nll": nll, "kl": kl, "mse": tf.reduce_mean(tf.square(y_true - mean))}


def predict_mc(model, x_enc, x_dec, n_samples=30, batch_size=64):
    """Prediksi probabilistik: sampling z dari posterior GP sebanyak n_samples.
    Varians total = rata-rata varians aleatorik + varians antar-sampel mean."""
    ms, vs = [], []
    for _ in range(n_samples):
        m_b, v_b = [], []
        for i in range(0, len(x_enc), batch_size):
            m, lv, _, _, _ = model.forward([x_enc[i:i+batch_size], x_dec[i:i+batch_size]],
                                           training=False, sample=True)
            m_b.append(m.numpy()); v_b.append(np.exp(lv.numpy()))
        ms.append(np.concatenate(m_b)); vs.append(np.concatenate(v_b))
    ms, vs = np.stack(ms), np.stack(vs)
    return ms.mean(0), vs.mean(0) + ms.var(0)
