import os, json, random
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow.keras import Model
from tensorflow.keras.layers import Input, Dense, Dropout, TimeDistributed, LayerNormalization, Concatenate, RepeatVector, Multiply, Add, Lambda, Reshape
from tensorflow.keras.callbacks import ReduceLROnPlateau, EarlyStopping
from tensorflow.keras.optimizers import Adam

from utilities_unsteady import sym_log, tcn_block, PullOffTimeMAEMultiInput

import matplotlib.pyplot as plt
import joblib

# ------------------- determinism + quick GPU setup -------------------
SEED = 1337
random.seed(SEED); np.random.seed(SEED); tf.random.set_seed(SEED)
os.environ["PYTHONHASHSEED"] = str(SEED)
os.environ["TF_FORCE_GPU_ALLOW_GROWTH"] = "true"
try: tf.config.experimental.enable_op_determinism()
except: pass

# ------------------- config -------------------
use_tabor_conditioning = True
fusion_mode_default = "concat"         # "concat" | "film" | "gated"
EPOCHS = 2000                            # smoke test
BATCH_SIZE = 8
LR = 0.0001
MIN_LR = LR * 0.001 # this ensures min LR is never below initial LR
RUN_CONFIGS = ["A","B","C","D"]       # A: [t,δ], B:+v, C:+v+a, D:+v+edge
RUN_CONFIGS = ["A"]       # A: [t,δ], B:+v, C:+v+a, D:+v+edge
stop_patience = 30
LR_patience = 20
SAVE_ARTIFACTS = True
RUN_TAG = ""

os.makedirs("Figures", exist_ok=True)
os.makedirs("SavedModels", exist_ok=True)

# ------------------- fusion utils (same as your old file, with Reshape) -------------------
def fusion_concat(seq, tabor, timesteps):
    t = RepeatVector(timesteps)(tabor)
    return Concatenate(axis=-1)([seq, t])

def fusion_film(seq_h, tabor, hidden_dim):
    cond  = Dense(64, activation='relu')(tabor)
    scale = Dense(hidden_dim, bias_initializer='ones')(cond)
    shift = Dense(hidden_dim, bias_initializer='zeros')(cond)
    scale = Reshape((1, hidden_dim))(scale)
    shift = Reshape((1, hidden_dim))(shift)
    mod   = Multiply()([seq_h, scale])
    return Add()([mod, shift])

def fusion_gated(e1, e2, tabor):
    g  = Dense(32, activation='relu')(tabor)
    w  = Dense(2, activation='softmax')(g)
    w1 = Reshape((1,1))(Lambda(lambda x: x[:, :1])(w))
    w2 = Reshape((1,1))(Lambda(lambda x: x[:, 1:])(w))
    return Add()([Multiply()([e1, w1]), Multiply()([e2, w2])])

# ------------------- load data (same as your old file) -------------------
file_paths = [
    'data/processed/seq2seq/slice_1.csv',
    'data/processed/seq2seq/slice_2.csv',
    'data/processed/seq2seq/slice_3.csv',
    'data/processed/seq2seq/slice_4.csv'
]
time_raw = np.loadtxt(file_paths[0], delimiter=',', skiprows=1)
disp_raw = np.loadtxt(file_paths[1], delimiter=',', skiprows=1)
force_raw= np.loadtxt(file_paths[2], delimiter=',', skiprows=1)
tabor_raw= np.loadtxt(file_paths[3], delimiter=',', skiprows=1)

# outlier removal like before
idx=[]
idx += list(np.where((time_raw>300).any(axis=1))[0])
idx += list(np.where((disp_raw>200).any(axis=1))[0])
idx = sorted(set(idx))
if idx:
    time_raw  = np.delete(time_raw,  idx, axis=0)
    disp_raw  = np.delete(disp_raw,  idx, axis=0)
    force_raw = np.delete(force_raw, idx, axis=0)
    tabor_raw = np.delete(tabor_raw, idx, axis=0)
print(f"Removed {len(idx)} outlier sample(s).")

# ------------------- transforms (match main exactly) -------------------
time_scl  = sym_log(sym_log(time_raw))
disp_scl  = sym_log(disp_raw)
force_scl = sym_log(force_raw)
tabor_scl = sym_log(tabor_raw)

# causal v/a + edge (simple, fast)
def causal_va(time_lin, x_lin, alpha=0.3):
    N,T = x_lin.shape
    v   = np.zeros_like(x_lin, dtype=np.float32)
    vema= np.zeros_like(x_lin, dtype=np.float32)
    a   = np.zeros_like(x_lin, dtype=np.float32)
    for i in range(N):
        dt = np.diff(time_lin[i]); dt = np.where(dt==0, 1e-9, dt)
        dx = np.diff(x_lin[i])
        vi = np.zeros(T, np.float32); vi[1:] = dx/dt; vi[0] = vi[1] if T>1 else 0
        v[i]=vi
        vi_e = np.zeros(T, np.float32); vi_e[0]=vi[0]
        for t in range(1,T): vi_e[t] = alpha*vi[t] + (1-alpha)*vi_e[t-1]
        vema[i]=vi_e
        dv = np.diff(vi_e); ai = np.zeros(T, np.float32); ai[1:]=dv/dt; ai[0]=ai[1] if T>1 else 0
        a[i]=ai
    return v.astype(np.float32), vema.astype(np.float32), a.astype(np.float32)

def edge_from_v(v, k=1.0):
    N,T=v.shape; e=np.zeros_like(v, dtype=np.float32)
    for i in range(N):
        dv = np.diff(v[i]); s = np.std(dv) if dv.size else 0.0
        if s==0: continue
        m = (np.abs(dv) > k*s).astype(np.float32)
        e[i,1:] = m; e[i,0] = e[i,1] if T>1 else 0
    return e

v_raw, v_ema, a_smooth = causal_va(time_raw, disp_raw, alpha=0.3)
edge_feature = edge_from_v(v_raw, k=1.0)

# ------------------- build per-config features -------------------
def build_X_seq(cfg):
    if cfg=="A":  return np.stack([time_scl, disp_scl], axis=-1).astype(np.float32)
    if cfg=="B":  return np.stack([time_scl, disp_scl, v_raw], axis=-1).astype(np.float32)
    if cfg=="C":  return np.stack([time_scl, disp_scl, v_raw, a_smooth], axis=-1).astype(np.float32)
    if cfg=="D":  return np.stack([time_scl, disp_scl, v_raw, edge_feature], axis=-1).astype(np.float32)
    raise ValueError(cfg)

X_tabor = tabor_scl.mean(axis=1, keepdims=True).astype(np.float32)
Y       = force_scl[..., None].astype(np.float32)

# ------------------- split once, reuse -------------------
idx_all = np.arange(time_raw.shape[0])
tr, te = train_test_split(idx_all, test_size=0.2, random_state=42)
te, va = train_test_split(te, test_size=0.5, random_state=42)

def split(arr):
    return arr[tr], arr[va], arr[te]

# ------------------- Model-3 builder -------------------
def build_model3(num_timesteps, num_features, fusion=fusion_mode_default):
    seq_in   = Input(shape=(num_timesteps, num_features), name="seq_in")
    tabor_in = Input(shape=(1,), name="tabor_in")
    x = tcn_block(seq_in, 64, dilation=1)
    x = tcn_block(x,    64, dilation=2)
    x = tcn_block(x,   128, dilation=4)
    x = tcn_block(x,   128, dilation=8)
    if use_tabor_conditioning and fusion=="concat":
        x = fusion_concat(x, tabor_in, num_timesteps)
    elif use_tabor_conditioning and fusion=="film":
        x = fusion_film(x, tabor_in, hidden_dim=128)
    elif use_tabor_conditioning and fusion=="gated":
        e2 = LayerNormalization()(x)
        x  = fusion_gated(x, e2, tabor_in)
    x = TimeDistributed(Dense(64, activation='relu'))(x)
    x = Dropout(0.05)(x)
    y = TimeDistributed(Dense(1))(x)
    return Model([seq_in, tabor_in], y)

# ------------------- loop A–D (smoke test) -------------------
summary = []
for cfg in RUN_CONFIGS:
    print(f"\n=== Config {cfg} (epochs={EPOCHS}) ===")
    tf.keras.backend.clear_session()             # important for quick rebuilds

    X_seq = build_X_seq(cfg)
    Xtr, Xva, Xte = split(X_seq)
    T = X_seq.shape[1]; F = X_seq.shape[2]

    Xtab_tr, Xtab_va, Xtab_te = split(X_tabor)
    Ytr, Yva, Yte = split(Y)

    # scalers per config, fit on train only
    s_seq = StandardScaler().fit(Xtr.reshape(-1, F))
    s_tab = StandardScaler().fit(Xtab_tr)
    s_y   = StandardScaler().fit(Ytr.reshape(-1, 1))

    Xtr_s = s_seq.transform(Xtr.reshape(-1, F)).reshape(Xtr.shape)
    Xva_s = s_seq.transform(Xva.reshape(-1, F)).reshape(Xva.shape)
    Xte_s = s_seq.transform(Xte.reshape(-1, F)).reshape(Xte.shape)

    Xtab_tr_s = s_tab.transform(Xtab_tr).astype(np.float32)
    Xtab_va_s = s_tab.transform(Xtab_va).astype(np.float32)
    Xtab_te_s = s_tab.transform(Xtab_te).astype(np.float32)

    Ytr_s = s_y.transform(Ytr.reshape(-1,1)).reshape(Ytr.shape)
    Yva_s = s_y.transform(Yva.reshape(-1,1)).reshape(Yva.shape)
    Yte_s = s_y.transform(Yte.reshape(-1,1)).reshape(Yte.shape)

    model = build_model3(T, F, fusion=fusion_mode_default)
    model.compile(optimizer=Adam(LR), loss=tf.keras.losses.MeanSquaredError())

    reduce_lr = ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,               # reduce LR by half
        patience=LR_patience,              # wait 10 epochs without improvement
        min_lr=MIN_LR,              # don’t go lower than this
        verbose=1
    )
    early_stop = EarlyStopping(
        monitor="val_loss",
        patience=stop_patience,              # stop if no improvement for 20 epochs
        restore_best_weights=True,
        verbose=1
    )

    history = model.fit([Xtr_s, Xtab_tr_s], Ytr_s,
                        validation_data=([Xva_s, Xtab_va_s], Yva_s),
                        epochs=EPOCHS, batch_size=BATCH_SIZE,
                        callbacks=[reduce_lr, early_stop], verbose=1)

    if SAVE_ARTIFACTS:
        base = f"model3_{cfg}_{fusion_mode_default}{RUN_TAG}"
        # (1) model
        model.save(f"results/models/{base}.h5")
        # (2) scalers
        joblib.dump(s_seq, f"results/models/{base}_scaler_seq.pkl")
        joblib.dump(s_tab, f"results/models/{base}_scaler_tab.pkl")
        joblib.dump(s_y,   f"results/models/{base}_scaler_y.pkl")
        # (3) learning-curve png
        plt.figure(figsize=(6,4))
        plt.plot(history.history["loss"], label="train")
        plt.plot(history.history["val_loss"], label="val")
        plt.xlabel("epoch"); plt.ylabel("loss"); plt.legend(); plt.tight_layout()
        plt.savefig(f"figures/generated/{base}_learning.png", dpi=150)
        plt.close()
        # (4) json metadata (also store the history so we can re-plot later)
        meta = {
            "config": cfg,
            "fusion": fusion_mode_default,
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "lr": LR,
            "val_loss": float(history.history["val_loss"][-1]),
            "train_loss": float(history.history["loss"][-1]),
            "num_timesteps": int(T),
            "num_features": int(F),
            "history": {
                "loss": [float(x) for x in history.history.get("loss", [])],
                "val_loss": [float(x) for x in history.history.get("val_loss", [])],
            },
        }
        with open(f"results/training/{base}.json", "w") as f:
            json.dump(meta, f, indent=2)

    val_loss = float(model.evaluate([Xva_s, Xtab_va_s], Yva_s, verbose=0))
    print(f"[{cfg}] val_loss={val_loss:.6f}")

    summary.append({"config": cfg, "val_loss": val_loss})

# print quick table
print("\nSummary (epochs=1):")
for row in summary:
    print(f"  {row['config']}  val_loss={row['val_loss']:.6f}")

# === Re-plot later (example) ===
# import json, matplotlib.pyplot as plt
# with open("results/training/model3_B_gated.json") as f:
#     meta = json.load(f)
# plt.figure()
# plt.plot(meta["history"]["loss"], label="train")
# plt.plot(meta["history"]["val_loss"], label="val")
# plt.legend(); plt.xlabel("epoch"); plt.ylabel("loss"); plt.tight_layout(); plt.show()
