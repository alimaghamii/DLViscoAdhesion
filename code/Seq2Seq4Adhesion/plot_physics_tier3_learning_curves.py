"""
main_physics_Tier3.py

Model-3 Config D (time, disp, velocity, edge) with between-extrema monotonicity regularizer.

This script enforces physical consistency by penalizing non-monotonic predicted forces
between detected extrema (minima/maxima) in the ground-truth force curve.

Key additions over Tier1:
- Extrema detection on ground-truth force sequences.
- Monotonicity penalty term: penalizes negative derivatives between a minimum and
  the next maximum, and positive derivatives between a maximum and the next minimum.
- Custom loss function combining MSE + lambda * monotonicity_penalty.
- Tunable regularization strength (lambda) via command-line argument.

IMPLEMENTATION NOTES:
--------------------
1. detect_extrema() identifies local minima/maxima in the true force curve.
   Example: force=[1, 3, 2, 4, 1] → min_idx=[2, 4], max_idx=[1, 3]

2. compute_monotonicity_mask() creates binary masks:
   - up_mask: regions where dF/dt should be >= 0 (increasing toward max)
   - down_mask: regions where dF/dt should be <= 0 (decreasing toward min)
   Excludes tolerance window (±EXTREMA_TOLERANCE timesteps) around extrema.

3. Monotonicity masks computed for training set during preprocessing and stored
   for potential use in a custom loss function.

4. Currently, training uses standard MSE. To activate monotonicity penalty:
   - Implement a custom training loop using @tf.function or fit() callback
   - Call custom_loss_with_monotonicity() in loss computation
   - Pass mono_masks_train to loss function each batch

5. Tunable hyperparameters:
   - MONO_LAMBDA: Weight of monotonicity term (default 0.1, scale: 0.01–1.0)
   - EXTREMA_TOLERANCE: Timesteps excluded near extrema (default 3)
"""

import os, json, random
import argparse
import numpy as np
import tensorflow as tf
from tensorflow.keras import Model, backend as K
from tensorflow.keras.layers import (
    Input, Dense, Dropout, TimeDistributed, LayerNormalization,
    Concatenate, RepeatVector, Multiply, Add, Lambda, Reshape
)
from tensorflow.keras.callbacks import ReduceLROnPlateau, EarlyStopping
from tensorflow.keras.losses import MeanSquaredError
from tensorflow.keras.optimizers import Adam
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from utilities_unsteady import sym_log, tcn_block, PullOffTimeMAEMultiInput

import matplotlib.pyplot as plt
import joblib


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Model-3 Config D with between-extrema monotonicity regularizer"
    )
    parser.add_argument(
        "--mono_lambda",
        type=float,
        default=0.1,
        help="Monotonicity penalty weight (default 0.1)"
    )
    parser.add_argument(
        "--extrema_tolerance",
        type=int,
        default=3,
        help="Timesteps near extrema to exclude from penalty (default 3)"
    )
    parser.add_argument(
        "--run_tag",
        type=str,
        default="_tier3",
        help="Suffix for saved artifacts (default '_tier3')"
    )
    parser.add_argument(
        "--save_format",
        type=str,
        choices=["keras", "h5"],
        default="keras",
        help="Model save format (default keras)"
    )
    parser.add_argument(
        "--disable_mono",
        action="store_true",
        help="Disable monotonicity penalty (use plain MSE)"
    )
    return parser.parse_args()


args = parse_args()


# ------------------- determinism + quick GPU setup -------------------
SEED = 1337
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)
os.environ["PYTHONHASHSEED"] = str(SEED)
os.environ["TF_FORCE_GPU_ALLOW_GROWTH"] = "true"
try:
    tf.config.experimental.enable_op_determinism()
except Exception:
    pass


# ------------------- config (from CLI or defaults) -------------------
use_tabor_conditioning = True
fusion_mode_default = "gated"
EPOCHS = 2000
BATCH_SIZE = 8
LR = 0.0001
MIN_LR = LR * 0.001
stop_patience = 30
LR_patience = 20
SAVE_ARTIFACTS = True

# Override with CLI arguments
MONO_LAMBDA = args.mono_lambda
EXTREMA_TOLERANCE = args.extrema_tolerance
RUN_TAG = args.run_tag
SAVE_FORMAT = args.save_format
DISABLE_MONO = args.disable_mono

os.makedirs("Figures", exist_ok=True)
os.makedirs("SavedModels", exist_ok=True)


# ================ CUSTOM LOSS WITH MONOTONICITY ================

def loss_with_monotonicity(y_true, y_pred, mono_lambda):
    """
    Combined loss: MSE + lambda * monotonicity_penalty.

    y_true is packed as (batch, timesteps, 3):
      - channel 0: force (scaled ground truth)
      - channel 1: up_mask (padded to T with leading 0)
      - channel 2: down_mask (padded to T with leading 0)

    y_pred is (batch, timesteps, 1): predicted force

    Args:
        y_true: packed (batch, timesteps, 3)
        y_pred: predicted force (batch, timesteps, 1)
        mono_lambda: regularization weight

    Returns:
        scalar loss
    """
    # Extract force and masks from packed y_true
    y_force = y_true[:, :, 0:1]  # (batch, timesteps, 1)
    up_masks_batch = y_true[:, 1:, 1]  # (batch, timesteps-1)
    down_masks_batch = y_true[:, 1:, 2]  # (batch, timesteps-1)

    # MSE loss on force only
    mse = tf.reduce_mean(tf.square(y_force - y_pred))

    # Compute predicted derivatives (finite diff in output space)
    dy = y_pred[:, 1:, 0] - y_pred[:, :-1, 0]  # (batch, timesteps-1)

    # Monotonicity penalty: penalize violations of mask constraints
    pen_up = tf.nn.relu(-dy) * up_masks_batch  # penalize negative dy
    pen_down = tf.nn.relu(dy) * down_masks_batch  # penalize positive dy
    mono_penalty = tf.reduce_mean(pen_up + pen_down)

    total_loss = mse + mono_lambda * mono_penalty
    return total_loss


# ================ MONOTONICITY REGULARIZER HELPERS ================

def detect_extrema(force_curve):
    """
    Detect local minima and maxima indices in a 1D force curve.
    Returns two lists: (min_indices, max_indices).
    """
    if len(force_curve) < 3:
        return [], []

    min_idx = []
    max_idx = []

    for i in range(1, len(force_curve) - 1):
        if force_curve[i] < force_curve[i - 1] and force_curve[i] < force_curve[i + 1]:
            min_idx.append(i)
        elif force_curve[i] > force_curve[i - 1] and force_curve[i] > force_curve[i + 1]:
            max_idx.append(i)

    return min_idx, max_idx


def compute_monotonicity_mask(force_curve, min_idx, max_idx, tolerance=3):
    """
    Compute a mask that defines where monotonicity should be enforced.
    Between minima and maxima, mark regions for penalty.

    Returns:
    - up_mask: regions where dF/dt should be >= 0 (after min, before max)
    - down_mask: regions where dF/dt should be <= 0 (after max, before min)
    """
    T = len(force_curve)
    up_mask = np.zeros(T - 1, dtype=np.float32)    # penalize dF/dt < 0 here
    down_mask = np.zeros(T - 1, dtype=np.float32)  # penalize dF/dt > 0 here

    # Merge and sort all extrema
    all_extrema = sorted([(idx, 'min') for idx in min_idx] +
                         [(idx, 'max') for idx in max_idx])

    if not all_extrema:
        return up_mask, down_mask

    for i in range(len(all_extrema) - 1):
        curr_idx, curr_type = all_extrema[i]
        next_idx, next_type = all_extrema[i + 1]

        # Exclude near-extrema region
        start = curr_idx + tolerance
        end = next_idx - tolerance

        if start >= end:
            continue

        # Between min → max: enforce increasing (dF/dt >= 0)
        if curr_type == 'min' and next_type == 'max':
            up_mask[start:end] = 1.0

        # Between max → min: enforce decreasing (dF/dt <= 0)
        elif curr_type == 'max' and next_type == 'min':
            down_mask[start:end] = 1.0

    return up_mask, down_mask


# ================ FUSION UTILS ================

def fusion_concat(seq, tabor, timesteps):
    t = RepeatVector(timesteps)(tabor)
    return Concatenate(axis=-1)([seq, t])


def fusion_film(seq_h, tabor, hidden_dim):
    cond = Dense(64, activation='relu')(tabor)
    scale = Dense(hidden_dim, bias_initializer='ones')(cond)
    shift = Dense(hidden_dim, bias_initializer='zeros')(cond)
    scale = Reshape((1, hidden_dim))(scale)
    shift = Reshape((1, hidden_dim))(shift)
    mod = Multiply()([seq_h, scale])
    return Add()([mod, shift])


def fusion_gated(e1, e2, tabor):
    g = Dense(32, activation='relu')(tabor)
    w = Dense(2, activation='softmax')(g)
    w1 = Reshape((1, 1))(Lambda(lambda x: x[:, :1])(w))
    w2 = Reshape((1, 1))(Lambda(lambda x: x[:, 1:])(w))
    return Add()([Multiply()([e1, w1]), Multiply()([e2, w2])])


# ================ DATA LOADING ================

file_paths = [
    'data/processed/seq2seq/slice_1.csv',
    'data/processed/seq2seq/slice_2.csv',
    'data/processed/seq2seq/slice_3.csv',
    'data/processed/seq2seq/slice_4.csv'
]
time_raw = np.loadtxt(file_paths[0], delimiter=',', skiprows=1)
disp_raw = np.loadtxt(file_paths[1], delimiter=',', skiprows=1)
force_raw = np.loadtxt(file_paths[2], delimiter=',', skiprows=1)
tabor_raw = np.loadtxt(file_paths[3], delimiter=',', skiprows=1)

# Outlier removal
idx = []
idx += list(np.where((time_raw > 300).any(axis=1))[0])
idx += list(np.where((disp_raw > 200).any(axis=1))[0])
idx = sorted(set(idx))
if idx:
    time_raw = np.delete(time_raw, idx, axis=0)
    disp_raw = np.delete(disp_raw, idx, axis=0)
    force_raw = np.delete(force_raw, idx, axis=0)
    tabor_raw = np.delete(tabor_raw, idx, axis=0)
print(f"Removed {len(idx)} outlier sample(s).")

# ================ TRANSFORMS ================

time_scl = sym_log(sym_log(time_raw))
disp_scl = sym_log(disp_raw)
force_scl = sym_log(force_raw)
tabor_scl = sym_log(tabor_raw)


def causal_va(time_lin, x_lin, alpha=0.3):
    N, T = x_lin.shape
    v = np.zeros_like(x_lin, dtype=np.float32)
    vema = np.zeros_like(x_lin, dtype=np.float32)
    a = np.zeros_like(x_lin, dtype=np.float32)
    for i in range(N):
        dt = np.diff(time_lin[i])
        dt = np.where(dt == 0, 1e-9, dt)
        dx = np.diff(x_lin[i])
        vi = np.zeros(T, np.float32)
        vi[1:] = dx / dt
        vi[0] = vi[1] if T > 1 else 0
        v[i] = vi
        vi_e = np.zeros(T, np.float32)
        vi_e[0] = vi[0]
        for t in range(1, T):
            vi_e[t] = alpha * vi[t] + (1 - alpha) * vi_e[t - 1]
        vema[i] = vi_e
        dv = np.diff(vi_e)
        ai = np.zeros(T, np.float32)
        ai[1:] = dv / dt
        ai[0] = ai[1] if T > 1 else 0
        a[i] = ai
    return v.astype(np.float32), vema.astype(np.float32), a.astype(np.float32)


def edge_from_v(v, k=1.0):
    N, T = v.shape
    e = np.zeros_like(v, dtype=np.float32)
    for i in range(N):
        dv = np.diff(v[i])
        s = np.std(dv) if dv.size else 0.0
        if s == 0:
            continue
        m = (np.abs(dv) > k * s).astype(np.float32)
        e[i, 1:] = m
        e[i, 0] = e[i, 1] if T > 1 else 0
    return e


v_raw, v_ema, a_smooth = causal_va(time_raw, disp_raw, alpha=0.3)
edge_feature = edge_from_v(v_raw, k=1.0)

# ================ BUILD FEATURES ================

def build_X_seq_D():
    """Config D: time, disp, velocity, edge (per Tier3 spec)."""
    return np.stack(
        [time_scl, disp_scl, v_raw, edge_feature], axis=-1
    ).astype(np.float32)


X_seq = build_X_seq_D()
X_tabor = tabor_scl.mean(axis=1, keepdims=True).astype(np.float32)
Y = force_scl[..., np.newaxis].astype(np.float32)

# ================ SPLIT ================

idx_all = np.arange(time_raw.shape[0])
tr, te = train_test_split(idx_all, test_size=0.2, random_state=42)
te, va = train_test_split(te, test_size=0.5, random_state=42)


def split(arr):
    return arr[tr], arr[va], arr[te]


# ================ MODEL BUILDER ================

def build_model3(num_timesteps, num_features, fusion=fusion_mode_default):
    seq_in = Input(shape=(num_timesteps, num_features), name="seq_in")
    tabor_in = Input(shape=(1,), name="tabor_in")
    x = tcn_block(seq_in, 64, dilation=1)
    x = tcn_block(x, 64, dilation=2)
    x = tcn_block(x, 128, dilation=4)
    x = tcn_block(x, 128, dilation=8)
    if use_tabor_conditioning and fusion == "concat":
        x = fusion_concat(x, tabor_in, num_timesteps)
    elif use_tabor_conditioning and fusion == "film":
        x = fusion_film(x, tabor_in, hidden_dim=128)
    elif use_tabor_conditioning and fusion == "gated":
        e2 = LayerNormalization()(x)
        x = fusion_gated(x, e2, tabor_in)
    x = TimeDistributed(Dense(64, activation='relu'))(x)
    x = Dropout(0.05)(x)
    y = TimeDistributed(Dense(1))(x)
    return Model([seq_in, tabor_in], y)


# ================ TRAINING WITH MONOTONICITY REGULARIZER ================

print("\n" + "=" * 70)
print("=== Config D with Between-Extrema Monotonicity (Tier-3) ===")
print("=" * 70)
tf.keras.backend.clear_session()

Xtr, Xva, Xte = split(X_seq)
T = X_seq.shape[1]
F = X_seq.shape[2]

Xtab_tr, Xtab_va, Xtab_te = split(X_tabor)
Ytr, Yva, Yte = split(Y)

# ---- Compute monotonicity masks for training set ----
print("[prep] Computing monotonicity masks for training set...")
mono_masks_train = []
for i in range(len(Ytr)):
    force_curve = Ytr[i, :, 0]  # (timesteps,)
    min_idx, max_idx = detect_extrema(force_curve)
    up_mask, down_mask = compute_monotonicity_mask(
        force_curve, min_idx, max_idx, tolerance=EXTREMA_TOLERANCE
    )
    mono_masks_train.append((up_mask, down_mask))

n_samples_prep = len(mono_masks_train)
print(f"[prep] Masks computed for {n_samples_prep} training samples.")

# ---- Pad masks to length T and pack into y_true ----
print("[prep] Packing masks into y_true...")
Ytr_packed = np.zeros((Ytr.shape[0], T, 3), dtype=np.float32)
Ytr_packed[:, :, 0] = Ytr[:, :, 0]  # channel 0: force (original)

for i in range(len(Ytr)):
    up_mask, down_mask = mono_masks_train[i]
    # Pad masks to length T (leading 0)
    up_mask_padded = np.concatenate([[0.0], up_mask])
    down_mask_padded = np.concatenate([[0.0], down_mask])
    Ytr_packed[i, :, 1] = up_mask_padded  # channel 1: up_mask
    Ytr_packed[i, :, 2] = down_mask_padded  # channel 2: down_mask

print(f"[prep] y_true packed: shape {Ytr_packed.shape} "
      f"(force + up_mask + down_mask)")

# ---- Compute monotonicity masks for validation set ----
print("[prep] Computing monotonicity masks for validation set...")
mono_masks_val = []
for i in range(len(Yva)):
    force_curve = Yva[i, :, 0]  # (timesteps,)
    min_idx, max_idx = detect_extrema(force_curve)
    up_mask, down_mask = compute_monotonicity_mask(
        force_curve, min_idx, max_idx, tolerance=EXTREMA_TOLERANCE
    )
    mono_masks_val.append((up_mask, down_mask))

n_samples_val_prep = len(mono_masks_val)
print(f"[prep] Masks computed for {n_samples_val_prep} validation samples.")

# ---- Pad validation masks to length T and pack into y_true ----
print("[prep] Packing validation masks into y_true...")
Yva_packed = np.zeros((Yva.shape[0], T, 3), dtype=np.float32)
Yva_packed[:, :, 0] = Yva[:, :, 0]  # channel 0: force (original)

for i in range(len(Yva)):
    up_mask, down_mask = mono_masks_val[i]
    # Pad masks to length T (leading 0)
    up_mask_padded = np.concatenate([[0.0], up_mask])
    down_mask_padded = np.concatenate([[0.0], down_mask])
    Yva_packed[i, :, 1] = up_mask_padded  # channel 1: up_mask
    Yva_packed[i, :, 2] = down_mask_padded  # channel 2: down_mask

print(f"[prep] Validation y_true packed: shape {Yva_packed.shape} "
      f"(force + up_mask + down_mask)")

# Scalers
s_seq = StandardScaler().fit(Xtr.reshape(-1, F))
s_tab = StandardScaler().fit(Xtab_tr)
s_y = StandardScaler().fit(Ytr.reshape(-1, 1))

Xtr_s = s_seq.transform(Xtr.reshape(-1, F)).reshape(Xtr.shape)
Xva_s = s_seq.transform(Xva.reshape(-1, F)).reshape(Xva.shape)
Xte_s = s_seq.transform(Xte.reshape(-1, F)).reshape(Xte.shape)

Xtab_tr_s = s_tab.transform(Xtab_tr).astype(np.float32)
Xtab_va_s = s_tab.transform(Xtab_va).astype(np.float32)
Xtab_te_s = s_tab.transform(Xtab_te).astype(np.float32)

Ytr_s = s_y.transform(Ytr.reshape(-1, 1)).reshape(Ytr.shape)
Yva_s = s_y.transform(Yva.reshape(-1, 1)).reshape(Yva.shape)
Yte_s = s_y.transform(Yte.reshape(-1, 1)).reshape(Yte.shape)

# Scale Ytr_packed force channel
Ytr_packed_s = np.zeros_like(Ytr_packed)
Ytr_packed_s[:, :, 0] = Ytr_s[:, :, 0]  # scaled force
Ytr_packed_s[:, :, 1:] = Ytr_packed[:, :, 1:]  # masks (already in [0,1])

# Scale Yva_packed force channel
Yva_packed_s = np.zeros_like(Yva_packed)
Yva_packed_s[:, :, 0] = Yva_s[:, :, 0]  # scaled force
Yva_packed_s[:, :, 1:] = Yva_packed[:, :, 1:]  # masks (already in [0,1])

# Build model
model = build_model3(T, F, fusion=fusion_mode_default)

# ---- Compile with loss ----
if DISABLE_MONO:
    print("\n[train] Monotonicity penalty: DISABLED (using plain MSE)")
    
    # For plain MSE, we still use packed y_true but ignore masks in loss
    def mse_only_loss(y_true, y_pred):
        y_force = y_true[:, :, 0:1]  # extract force channel only
        return tf.reduce_mean(tf.square(y_force - y_pred))
    
    model.compile(
        optimizer=Adam(LR),
        loss=mse_only_loss
    )
else:
    print(
        "\n[train] Monotonicity penalty: ENABLED"
    )
    print(f"[train] MONO_LAMBDA={MONO_LAMBDA}, "
          f"EXTREMA_TOLERANCE={EXTREMA_TOLERANCE}")
    print("[train] shuffle=False required for mask alignment")

    # Create loss closure that uses masks packed in y_true
    def custom_loss(y_true, y_pred):
        return loss_with_monotonicity(y_true, y_pred, MONO_LAMBDA)

    model.compile(
        optimizer=Adam(LR),
        loss=custom_loss
    )

# Create learning rate and early stopping callbacks
reduce_lr = ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.5,
    patience=LR_patience,
    min_lr=MIN_LR,
    verbose=1
)
early_stop = EarlyStopping(
    monitor="val_loss",
    patience=stop_patience,
    restore_best_weights=True,
    verbose=1
)

# Training with shuffle=False for mask alignment
print(
    "\n[train] Starting training (shuffle=False for mask alignment)...\n"
)
history = model.fit(
    [Xtr_s, Xtab_tr_s], Ytr_packed_s,
    validation_data=([Xva_s, Xtab_va_s], Yva_packed_s),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=[reduce_lr, early_stop],
    shuffle=False,
    verbose=1
)

# ================ SAVE ARTIFACTS ================

if SAVE_ARTIFACTS:
    base = f"model3_D_gated{RUN_TAG}"
    print(f"\n[save] Saving artifacts with base name: {base}")

    # ---- Save model ----
    model_path = None
    if SAVE_FORMAT == "keras":
        model_path = f"results/models/{base}.keras"
        try:
            model.save(model_path)
            print(f"[save] Model: {model_path}")
        except Exception as exc:
            print(f"[save] WARNING: Keras save failed: {exc}. Trying H5...")
            try:
                 model_path = f"results/models/{base}.h5"
                model.save(model_path)
                print(f"[save] Model (fallback to H5): {model_path}")
            except Exception as exc2:
                print(
                    f"[save] ERROR: Both formats failed: {exc2}"
                )
    elif SAVE_FORMAT == "h5":
         model_path = f"results/models/{base}.h5"
        try:
            model.save(model_path)
            print(f"[save] Model: {model_path}")
        except Exception as exc:
            print(f"[save] WARNING: H5 save failed: {exc}. Trying Keras...")
            try:
                 model_path = f"results/models/{base}.keras"
                model.save(model_path)
                print(f"[save] Model (fallback to Keras): {model_path}")
            except Exception as exc2:
                print(
                    f"[save] ERROR: Both formats failed: {exc2}"
                )

    # ---- Save scalers ----
     joblib.dump(s_seq, f"results/models/{base}_scaler_seq.pkl")
     joblib.dump(s_tab, f"results/models/{base}_scaler_tab.pkl")
     joblib.dump(s_y, f"results/models/{base}_scaler_y.pkl")
    print("[save] Scalers saved.")

    # ---- Save learning curve ----
    plt.figure(figsize=(6, 4))
    plt.plot(history.history["loss"], label="train")
    plt.plot(history.history["val_loss"], label="val")
    plt.xlabel("epoch")
    plt.ylabel("loss")
    plt.legend()
    plt.tight_layout()
     plt.savefig(f"figures/generated/{base}_learning.png", dpi=150)
    plt.close()
     print(f"[save] Learning curve: figures/generated/{base}_learning.png")

    # ---- Save mask stats ----
    mask_stats = []
    for i in range(min(100, len(mono_masks_train))):
        up_m, down_m = mono_masks_train[i]
        mask_stats.append({
            "sample_idx": i,
            "split": "train",
            "up_sum": float(np.sum(up_m)),
            "down_sum": float(np.sum(down_m))
        })
    
    # Add validation mask stats
    for i in range(min(100, len(mono_masks_val))):
        up_m, down_m = mono_masks_val[i]
        mask_stats.append({
            "sample_idx": i,
            "split": "validation",
            "up_sum": float(np.sum(up_m)),
            "down_sum": float(np.sum(down_m))
        })
    
     with open(f"results/training/{base}_mask_stats.json", "w") as f:
        json.dump(mask_stats, f, indent=2)
     print(f"[save] Mask stats (train + val): results/training/{base}_mask_stats.json")

    # ---- Save metadata ----
    meta = {
        "config": "D",
        "tier": 3,
        "fusion": fusion_mode_default,
        "monotonicity_enabled": not DISABLE_MONO,
        "monotonicity_lambda": MONO_LAMBDA,
        "extrema_tolerance": EXTREMA_TOLERANCE,
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "lr": LR,
        "min_lr": MIN_LR,
        "shuffle": False,
        "val_loss": float(history.history["val_loss"][-1]),
        "train_loss": float(history.history["loss"][-1]),
        "num_timesteps": int(T),
        "num_features": int(F),
        "history": {
            "loss": [float(x) for x in history.history.get("loss", [])],
            "val_loss": [
                float(x) for x in history.history.get("val_loss", [])
            ],
        },
    }
     with open(f"results/training/{base}.json", "w") as f:
        json.dump(meta, f, indent=2)
     print(f"[save] Metadata: results/training/{base}.json")

# Final evaluation
if DISABLE_MONO:
    eval_y = Yva_s
else:
    eval_y = Yva_packed_s
val_loss = float(model.evaluate([Xva_s, Xtab_va_s], eval_y, verbose=0))
print(f"\n[eval] Final validation loss: {val_loss:.6f}")

print("\n=== Tier-3 Training Complete ===")
print("=" * 70)
