"""
main_comparison_Tier1_D.py

Tier-1 baseline comparison of all 6 architectures using Config D features.

Config D includes: time, displacement, velocity, and edge detection
This script compares:
  - M0: LSTM base
  - M1: LSTM + LayerNormalization
  - M2: Conv1D + LSTM
  - M3: Temporal Convolutional Network (TCN)
  - M4: Transformer encoder
  - M5: Residual LSTM

All use gated fusion with the Tabor parameter and standard MSE loss.
"""

import os
import json
import random
import numpy as np
import tensorflow as tf
import joblib
import matplotlib.pyplot as plt
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
from tensorflow.keras import Model
from tensorflow.keras.layers import (
    Input, Dense, Dropout, TimeDistributed, LayerNormalization,
    Concatenate, RepeatVector, Multiply, Add, Lambda, Reshape, LSTM, Conv1D, SpatialDropout1D
)
from tensorflow.keras.callbacks import ReduceLROnPlateau, EarlyStopping
from tensorflow.keras.optimizers import Adam

from utilities_unsteady import sym_log, tcn_block, encoder_block, PullOffTimeMAEMultiInput
from model_artifacts import (
    REFERENCE_SCALER_SEQ,
    REFERENCE_SCALER_TAB,
    REFERENCE_SCALER_Y,
    tier1d_model_path,
)

# ------------------- Determinism Setup -------------------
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
print(f"[SEED] Using seed {SEED}")

# ------------------- Config -------------------
use_tabor_conditioning = True
fusion_modes = ["concat", "film", "gated"]  # All fusion modes to train
# fusion_modes = ["gated"]  # gated fusion mode only

EPOCHS = 2000
BATCH_SIZE = 8
LEARNING_RATE = 0.0001
MIN_LEARNING_RATE = LEARNING_RATE * 0.001
stop_patience = 30
LR_patience = 20

train = True  # Set True to train; False to load and evaluate

os.makedirs("Figures", exist_ok=True)
os.makedirs("SavedModels", exist_ok=True)

# ------------------- Fusion Utilities -------------------
def fusion_concat(seq, tabor, timesteps):
    """Tile tabor across time and concat as extra channels."""
    t = RepeatVector(timesteps)(tabor)
    return Concatenate(axis=-1)([seq, t])


def fusion_film(seq_h, tabor, hidden_dim):
    """FiLM modulation of temporal hidden states using static tabor."""
    cond = Dense(64, activation='relu')(tabor)
    scale = Dense(hidden_dim, bias_initializer='ones')(cond)
    shift = Dense(hidden_dim, bias_initializer='zeros')(cond)
    scale = Reshape((1, hidden_dim))(scale)
    shift = Reshape((1, hidden_dim))(shift)
    modulated = Multiply()([seq_h, scale])
    return Add()([modulated, shift])


def fusion_gated(expert1, expert2, tabor):
    """Two-expert MoE-style gating based on tabor."""
    g = Dense(32, activation='relu')(tabor)
    w = Dense(2, activation='softmax')(g)
    w1 = Lambda(lambda x: x[:, :1], output_shape=(1,))(w)
    w2 = Lambda(lambda x: x[:, 1:], output_shape=(1,))(w)
    w1 = Reshape((1, 1))(w1)
    w2 = Reshape((1, 1))(w2)
    left = Multiply()([expert1, w1])
    right = Multiply()([expert2, w2])
    return Add()([left, right])


# ------------------- Feature Engineering -------------------
def causal_va(time_lin, x_lin, alpha=0.3):
    """Compute causal velocity and acceleration from displacement."""
    N, T = x_lin.shape
    v = np.zeros_like(x_lin, dtype=np.float32)
    vema = np.zeros_like(x_lin, dtype=np.float32)
    a = np.zeros_like(x_lin, dtype=np.float32)
    
    for i in range(N):
        dt = np.diff(time_lin[i])
        dt = np.where(dt == 0, 1e-9, dt)
        dx = np.diff(x_lin[i])
        
        # Velocity
        vi = np.zeros(T, np.float32)
        if T > 1:
            vi[1:] = dx / dt
            vi[0] = vi[1]
        v[i] = vi
        
        # EMA-smoothed velocity
        vi_e = np.zeros(T, np.float32)
        vi_e[0] = vi[0]
        for t in range(1, T):
            vi_e[t] = alpha * vi[t] + (1 - alpha) * vi_e[t - 1]
        vema[i] = vi_e
        
        # Acceleration from smoothed velocity
        dv = np.diff(vi_e)
        ai = np.zeros(T, np.float32)
        if T > 1:
            ai[1:] = dv / dt
            ai[0] = ai[1]
        a[i] = ai
    
    return v.astype(np.float32), vema.astype(np.float32), a.astype(np.float32)


def edge_from_v(v, k=1.0):
    """Detect velocity edges (rapid changes) using statistical thresholding."""
    N, T = v.shape
    e = np.zeros_like(v, dtype=np.float32)
    
    for i in range(N):
        dv = np.diff(v[i])
        s = np.std(dv) if dv.size else 0.0
        if s == 0:
            continue
        mask = (np.abs(dv) > k * s).astype(np.float32)
        e[i, 1:] = mask
        if T > 1:
            e[i, 0] = e[i, 1]
    
    return e


def convert_to_serializable(obj):
    """Recursively convert numpy types to native Python types for JSON serialization."""
    if isinstance(obj, dict):
        return {k: convert_to_serializable(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [convert_to_serializable(item) for item in obj]
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, (np.float32, np.float64)):
        return float(obj)
    elif isinstance(obj, (np.int32, np.int64)):
        return int(obj)
    else:
        return obj


# ------------------- Data Loading -------------------
print("Loading data...")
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

# Transforms
print("Applying sym_log transforms...")
time_scl = sym_log(sym_log(time_raw))
disp_scl = sym_log(disp_raw)
force_scl = sym_log(force_raw)
tabor_scl = sym_log(tabor_raw)

# Feature engineering for Config D
print("Computing velocity and edge features...")
v_raw, v_ema, a_smooth = causal_va(time_raw, disp_raw, alpha=0.3)
edge_feature = edge_from_v(v_raw, k=1.0)

# Build Config D: [time, disp, velocity, edge]
X_seq = np.stack([time_scl, disp_scl, v_raw, edge_feature], axis=-1).astype(np.float32)
X_tabor = tabor_scl.mean(axis=1, keepdims=True).astype(np.float32)
Y = force_scl[..., np.newaxis].astype(np.float32)

N, T, F = X_seq.shape
print(f"Feature arrays: X_seq={X_seq.shape}, X_tabor={X_tabor.shape}, Y={Y.shape}")

# Split data
print("Splitting data (train/val/test: 80%/10%/10%)...")
idx_all = np.arange(N)
tr, te = train_test_split(idx_all, test_size=0.2, random_state=42)
te, va = train_test_split(te, test_size=0.5, random_state=42)

def split(arr):
    return arr[tr], arr[va], arr[te]

Xtr, Xva, Xte = split(X_seq)
Xtab_tr, Xtab_va, Xtab_te = split(X_tabor)
Ytr, Yva, Yte = split(Y)

print(f"Split sizes: train={len(tr)}, val={len(va)}, test={len(te)}")

# ------------------- Model Definitions -------------------
def build_model_0(num_timesteps, num_features, fusion_mode="gated"):
    """M0: LSTM base + Tabor: {fusion_mode}"""
    print(f"[INFO] Building model 0 (LSTM base + Tabor: {fusion_mode})")
    seq_in = Input(shape=(num_timesteps, num_features), name="seq_in")
    tabor_in = Input(shape=(1,), name="tabor_in")
    
    x = seq_in
    if use_tabor_conditioning and fusion_mode == "concat":
        x = fusion_concat(seq_in, tabor_in, num_timesteps)
        x = LSTM(256, return_sequences=True, activation='tanh')(x)
        x = Dropout(0.05)(x)
        x = LSTM(128, return_sequences=True, activation='tanh')(x)
        x = Dropout(0.05)(x)
    elif use_tabor_conditioning and fusion_mode == "film":
        x = LSTM(256, return_sequences=True, activation='tanh')(x)
        x = Dropout(0.05)(x)
        x = LSTM(128, return_sequences=True, activation='tanh')(x)
        x = Dropout(0.05)(x)
        x = fusion_film(x, tabor_in, hidden_dim=128)
    elif use_tabor_conditioning and fusion_mode == "gated":
        e1 = LSTM(128, return_sequences=True, activation='tanh')(x)
        e1 = Dropout(0.05)(e1)
        e2 = LSTM(128, return_sequences=True, activation='tanh', dropout=0.1, recurrent_dropout=0.0)(x)
        e2 = Dropout(0.05)(e2)
        x = fusion_gated(e1, e2, tabor_in)
        x = LayerNormalization()(x)
    else:
        x = LSTM(256, return_sequences=True, activation='tanh')(x)
        x = Dropout(0.05)(x)
        x = LSTM(128, return_sequences=True, activation='tanh')(x)
        x = Dropout(0.05)(x)
    
    x = TimeDistributed(Dense(64, activation='relu'))(x)
    x = Dropout(0.05)(x)
    y = TimeDistributed(Dense(1, activation='linear'))(x)
    return Model(inputs=[seq_in, tabor_in], outputs=y)


def build_model_1(num_timesteps, num_features, fusion_mode="gated"):
    """M1: LSTM + LayerNormalization + Tabor: {fusion_mode}"""
    print(f"[INFO] Building model 1 (LSTM+LN + Tabor: {fusion_mode})")
    seq_in = Input(shape=(num_timesteps, num_features), name="seq_in")
    tabor_in = Input(shape=(1,), name="tabor_in")
    
    x = seq_in
    if use_tabor_conditioning and fusion_mode == "concat":
        x = fusion_concat(seq_in, tabor_in, num_timesteps)
        x = LSTM(256, return_sequences=True, activation='tanh', dropout=0.1, recurrent_dropout=0.1)(x)
        x = LayerNormalization()(x)
        x = LSTM(128, return_sequences=True, activation='tanh', dropout=0.1, recurrent_dropout=0.1)(x)
        x = LayerNormalization()(x)
    elif use_tabor_conditioning and fusion_mode == "film":
        x = LSTM(256, return_sequences=True, activation='tanh', dropout=0.1, recurrent_dropout=0.1)(x)
        x = LayerNormalization()(x)
        x = LSTM(128, return_sequences=True, activation='tanh', dropout=0.1, recurrent_dropout=0.1)(x)
        x = LayerNormalization()(x)
        x = fusion_film(x, tabor_in, hidden_dim=128)
    elif use_tabor_conditioning and fusion_mode == "gated":
        e1 = LSTM(128, return_sequences=True, activation='tanh', dropout=0.1, recurrent_dropout=0.1)(x)
        e2 = LSTM(128, return_sequences=True, activation='tanh', dropout=0.1, recurrent_dropout=0.0)(x)
        x = fusion_gated(e1, e2, tabor_in)
        x = LayerNormalization()(x)
    else:
        x = LSTM(256, return_sequences=True, activation='tanh', dropout=0.1, recurrent_dropout=0.1)(x)
        x = LayerNormalization()(x)
        x = LSTM(128, return_sequences=True, activation='tanh', dropout=0.1, recurrent_dropout=0.1)(x)
        x = LayerNormalization()(x)
    
    x = TimeDistributed(Dense(64, activation='relu', kernel_regularizer=tf.keras.regularizers.l2(1e-5)))(x)
    x = Dropout(0.1)(x)
    y = TimeDistributed(Dense(1))(x)
    return Model(inputs=[seq_in, tabor_in], outputs=y)


def build_model_2(num_timesteps, num_features, fusion_mode="gated"):
    """M2: Conv1D + LSTM + Tabor: {fusion_mode}"""
    print(f"[INFO] Building model 2 (Conv+LSTM + Tabor: {fusion_mode})")
    seq_in = Input(shape=(num_timesteps, num_features), name="seq_in")
    tabor_in = Input(shape=(1,), name="tabor_in")
    
    x = Conv1D(64, 5, padding='same', activation='relu')(seq_in)
    x = Conv1D(64, 5, padding='same', activation='relu')(x)
    x = SpatialDropout1D(0.1)(x)
    
    if use_tabor_conditioning and fusion_mode == "concat":
        x = fusion_concat(x, tabor_in, num_timesteps)
        x = LSTM(128, return_sequences=True, dropout=0.1, recurrent_dropout=0.1)(x)
    elif use_tabor_conditioning and fusion_mode == "film":
        x = LSTM(128, return_sequences=True, dropout=0.1, recurrent_dropout=0.1)(x)
        x = LayerNormalization()(x)
        x = fusion_film(x, tabor_in, hidden_dim=128)
    elif use_tabor_conditioning and fusion_mode == "gated":
        e1 = LSTM(128, return_sequences=True, dropout=0.1, recurrent_dropout=0.1)(x)
        e2 = LSTM(128, return_sequences=True, dropout=0.1, recurrent_dropout=0.0)(x)
        x = fusion_gated(e1, e2, tabor_in)
        x = LayerNormalization()(x)
    else:
        x = LSTM(128, return_sequences=True, dropout=0.1, recurrent_dropout=0.1)(x)
        x = LayerNormalization()(x)
    
    x = TimeDistributed(Dense(64, activation='relu'))(x)
    x = Dropout(0.05)(x)
    y = TimeDistributed(Dense(1))(x)
    return Model(inputs=[seq_in, tabor_in], outputs=y)


def build_model_3(num_timesteps, num_features, fusion_mode="gated"):
    """M3: Temporal Convolutional Network (TCN) + Tabor: {fusion_mode}"""
    print(f"[INFO] Building model 3 (TCN + Tabor: {fusion_mode})")
    seq_in = Input(shape=(num_timesteps, num_features), name="seq_in")
    tabor_in = Input(shape=(1,), name="tabor_in")
    
    x = tcn_block(seq_in, 64, dilation=1)
    x = tcn_block(x, 64, dilation=2)
    x = tcn_block(x, 128, dilation=4)
    x = tcn_block(x, 128, dilation=8)
    
    if use_tabor_conditioning and fusion_mode == "concat":
        x = fusion_concat(x, tabor_in, num_timesteps)
    elif use_tabor_conditioning and fusion_mode == "film":
        x = fusion_film(x, tabor_in, hidden_dim=128)
    elif use_tabor_conditioning and fusion_mode == "gated":
        e1 = x
        e2 = LayerNormalization()(x)
        x = fusion_gated(e1, e2, tabor_in)
    
    x = TimeDistributed(Dense(64, activation='relu'))(x)
    x = Dropout(0.05)(x)
    y = TimeDistributed(Dense(1))(x)
    return Model(inputs=[seq_in, tabor_in], outputs=y)


def build_model_4(num_timesteps, num_features, fusion_mode="gated"):
    """M4: Transformer encoder + Tabor: {fusion_mode}"""
    print(f"[INFO] Building model 4 (Transformer encoder + Tabor: {fusion_mode})")
    seq_in = Input(shape=(num_timesteps, num_features), name="seq_in")
    tabor_in = Input(shape=(1,), name="tabor_in")
    
    x = Dense(128)(seq_in)
    x = Dropout(0.05)(x)
    x = encoder_block(x, heads=4, dim=64, dropout=0.1, causal=False)
    x = encoder_block(x, heads=4, dim=64, dropout=0.1, causal=False)
    
    if use_tabor_conditioning and fusion_mode == "concat":
        x = fusion_concat(x, tabor_in, num_timesteps)
    elif use_tabor_conditioning and fusion_mode == "film":
        x = fusion_film(x, tabor_in, hidden_dim=x.shape[-1])
    elif use_tabor_conditioning and fusion_mode == "gated":
        e1 = x
        e2 = LayerNormalization()(x)
        x = fusion_gated(e1, e2, tabor_in)
    
    x = TimeDistributed(Dense(64, activation='relu'))(x)
    x = Dropout(0.05)(x)
    y = TimeDistributed(Dense(1))(x)
    return Model(inputs=[seq_in, tabor_in], outputs=y)


def build_model_5(num_timesteps, num_features, fusion_mode="gated"):
    """M5: Residual LSTM + Tabor: {fusion_mode}"""
    print(f"[INFO] Building model 5 (Residual LSTM + Tabor: {fusion_mode})")
    seq_in = Input(shape=(num_timesteps, num_features), name="seq_in")
    tabor_in = Input(shape=(1,), name="tabor_in")
    
    x = LSTM(128, return_sequences=True, dropout=0.1, recurrent_dropout=0.1)(seq_in)
    res = x
    
    if use_tabor_conditioning and fusion_mode == "concat":
        x = fusion_concat(x, tabor_in, num_timesteps)
        x = LSTM(128, return_sequences=True, dropout=0.1, recurrent_dropout=0.1)(x)
    elif use_tabor_conditioning and fusion_mode == "film":
        x = LSTM(128, return_sequences=True, dropout=0.1, recurrent_dropout=0.1)(x)
        x = fusion_film(x, tabor_in, hidden_dim=128)
    elif use_tabor_conditioning and fusion_mode == "gated":
        e2 = LSTM(128, return_sequences=True, dropout=0.1, recurrent_dropout=0.0)(x)
        x = fusion_gated(x, e2, tabor_in)
    else:
        x = LSTM(128, return_sequences=True, dropout=0.1, recurrent_dropout=0.1)(x)
    
    x = Add()([x, res])
    x = LayerNormalization()(x)
    x = LSTM(64, return_sequences=True, dropout=0.1, recurrent_dropout=0.1)(x)
    x = TimeDistributed(Dense(64, activation='relu'))(x)
    x = Dropout(0.05)(x)
    y = TimeDistributed(Dense(1))(x)
    return Model(inputs=[seq_in, tabor_in], outputs=y)


# ------------------- Training Loop -------------------
models_to_run = [0, 1, 2, 3, 4, 5]
# models_to_run = [0]

model_names_dict = {
    0: "M0_LSTM_base",
    1: "M1_LSTM_LN",
    2: "M2_Conv_LSTM",
    3: "M3_TCN",
    4: "M4_Transformer",
    5: "M5_Residual_LSTM"
}

results_summary = []

for fusion_mode in fusion_modes:
    for model_number in models_to_run:
        print(f"\n{'='*70}")
        print(f"RUNNING MODEL {model_number}: {model_names_dict[model_number]} (fusion={fusion_mode})")
        print(f"{'='*70}")
        
        legacy_model_name = f"results/models/LSTM_unsteady_model{model_number}_tabor_{fusion_mode}.h5"
        model_name = legacy_model_name if train else tier1d_model_path(model_number, fusion_mode)
    
        if train:
            print(f"[INFO] Training enabled for model {model_number} with {fusion_mode} fusion")
            
            # Fit scalers
            s_seq = StandardScaler().fit(Xtr.reshape(-1, F))
            s_tab = StandardScaler().fit(Xtab_tr)
            s_y = StandardScaler().fit(Ytr.reshape(-1, 1))
            
            # Transform
            Xtr_s = s_seq.transform(Xtr.reshape(-1, F)).reshape(Xtr.shape).astype(np.float32)
            Xva_s = s_seq.transform(Xva.reshape(-1, F)).reshape(Xva.shape).astype(np.float32)
            Xte_s = s_seq.transform(Xte.reshape(-1, F)).reshape(Xte.shape).astype(np.float32)
            
            Xtab_tr_s = s_tab.transform(Xtab_tr).astype(np.float32)
            Xtab_va_s = s_tab.transform(Xtab_va).astype(np.float32)
            Xtab_te_s = s_tab.transform(Xtab_te).astype(np.float32)
            
            Ytr_s = s_y.transform(Ytr.reshape(-1, 1)).reshape(Ytr.shape).astype(np.float32)
            Yva_s = s_y.transform(Yva.reshape(-1, 1)).reshape(Yva.shape).astype(np.float32)
            Yte_s = s_y.transform(Yte.reshape(-1, 1)).reshape(Yte.shape).astype(np.float32)
            
            # Save scalers (same for all fusion modes, only on first iteration)
            if fusion_mode == fusion_modes[0]:
                joblib.dump(s_seq, "results/models/scaler_Xseq.pkl")
                joblib.dump(s_tab, "results/models/scaler_Xtab.pkl")
                joblib.dump(s_y, "results/models/scaler_y.pkl")
        
            # Build model
            tf.keras.backend.clear_session()
            if model_number == 0:
                model = build_model_0(T, F, fusion_mode)
            elif model_number == 1:
                model = build_model_1(T, F, fusion_mode)
            elif model_number == 2:
                model = build_model_2(T, F, fusion_mode)
            elif model_number == 3:
                model = build_model_3(T, F, fusion_mode)
            elif model_number == 4:
                model = build_model_4(T, F, fusion_mode)
            elif model_number == 5:
                model = build_model_5(T, F, fusion_mode)
            else:
                model = build_model_0(T, F, fusion_mode)
        
            # Compile
            model.compile(optimizer=Adam(learning_rate=LEARNING_RATE), 
                         loss=tf.keras.losses.MeanSquaredError(), 
                         metrics=['mae'])
            model.summary()
            
            # Callbacks
            reduce_lr = ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=LR_patience,
                min_lr=MIN_LEARNING_RATE,
                verbose=1
            )
            early_stopping = EarlyStopping(
                monitor='val_loss',
                patience=stop_patience,
                restore_best_weights=True
            )
            pull_off_callback = PullOffTimeMAEMultiInput(
                train_inputs=[Xtr_s, Xtab_tr_s],
                y_train=Ytr_s,
                val_inputs=[Xva_s, Xtab_va_s],
                y_val=Yva_s,
                time_index=0,
            )
            
            # Train
            print(f"[INFO] Fitting model {model_number} with {fusion_mode} fusion...")
            history = model.fit(
                [Xtr_s, Xtab_tr_s], Ytr_s,
                validation_data=([Xva_s, Xtab_va_s], Yva_s),
                epochs=EPOCHS,
                batch_size=BATCH_SIZE,
                callbacks=[reduce_lr, early_stopping, pull_off_callback],
                verbose=1
            )
        
            # Save model
            model.save(model_name)
            print(f"Model saved as '{model_name}'")
            
            # Learning curves
            plt.figure(figsize=(12, 8))
            plt.subplot(2, 2, 1)
            plt.plot(history.history['loss'], label='Training Loss')
            plt.plot(history.history['val_loss'], label='Validation Loss')
            plt.xlabel('Epochs')
            plt.ylabel('Loss (MSE)')
            plt.title(f'Loss Curve - {model_names_dict[model_number]} ({fusion_mode})')
            plt.legend()
            
            plt.subplot(2, 2, 2)
            plt.plot(pull_off_callback.train_mae, label='Pull-off Time MAE (Train)')
            plt.plot(pull_off_callback.val_mae, label='Pull-off Time MAE (Val)')
            plt.xlabel('Epochs')
            plt.ylabel(r'$\widehat{t}_{po}$ (MAE)')
            plt.title('Pull-off Time MAE')
            plt.legend()
            
            plt.subplot(2, 2, 3)
            plt.plot(pull_off_callback.train_force_mae, label='Pull-off Force MAE (Train)')
            plt.plot(pull_off_callback.val_force_mae, label='Pull-off Force MAE (Val)')
            plt.xlabel('Epochs')
            plt.ylabel(r'$\widehat{P}_{po}$ (MAE)')
            plt.title('Pull-off Force MAE')
            plt.legend()
            
            plt.subplot(2, 2, 4)
            plt.plot(pull_off_callback.train_work_mae, label='Pull-off Work MAE (Train)')
            plt.plot(pull_off_callback.val_work_mae, label='Pull-off Work MAE (Val)')
            plt.xlabel('Epochs')
            plt.ylabel('Work (MAE)')
            plt.title('Pull-off Work MAE')
            plt.legend()
            
            plt.tight_layout()
            plt.savefig(f"figures/generated/learning_curves_model{model_number}_{fusion_mode}.png", dpi=300, bbox_inches='tight')
            plt.close()
            
            # Save history JSON (for pareto.py compatibility)
            training_history = {
                "loss": history.history['loss'],
                "val_loss": history.history['val_loss'],
                "pull_off_time_mae_train": pull_off_callback.train_mae,
                "pull_off_time_mae_val": pull_off_callback.val_mae,
                "pull_off_force_mae_train": pull_off_callback.train_force_mae,
                "pull_off_force_mae_val": pull_off_callback.val_force_mae,
                "pull_off_work_mae_train": pull_off_callback.train_work_mae,
                "pull_off_work_mae_val": pull_off_callback.val_work_mae,
            }
            history_filename = f"results/training/training_history_model{model_number}_{fusion_mode}.json"
            with open(history_filename, "w") as f:
                json.dump(convert_to_serializable(training_history), f)
            print(f"[INFO] Saved training history to {history_filename}")
            
            val_loss = float(history.history['val_loss'][-1])
            test_loss = float(model.evaluate([Xte_s, Xtab_te_s], Yte_s, verbose=0)[0])
        
        else:
            # Load and evaluate
            print(f"[INFO] Training disabled. Loading model {model_number} ({fusion_mode}) from '{model_name}'")
            if not os.path.exists(model_name):
                print(f"Model file '{model_name}' not found.")
                print("Train first or check filename.")
                continue
            
            try:
                model = tf.keras.models.load_model(model_name)
            except Exception as e:
                print(f"Failed to load model {model_number} ({fusion_mode}): {e}")
                continue
            
            s_seq = joblib.load(REFERENCE_SCALER_SEQ)
            s_tab = joblib.load(REFERENCE_SCALER_TAB)
            s_y = joblib.load(REFERENCE_SCALER_Y)
            
            # Scale
            Xte_s = s_seq.transform(Xte.reshape(-1, F)).reshape(Xte.shape).astype(np.float32)
            Xtab_te_s = s_tab.transform(Xtab_te).astype(np.float32)
            Yte_s = s_y.transform(Yte.reshape(-1, 1)).reshape(Yte.shape).astype(np.float32)
            
            val_loss = float(model.evaluate([Xte.reshape(-1, F).reshape(Xte.shape), Xtab_te_s], Yte_s, verbose=0))
            test_loss = val_loss
            
            print(f"Model loaded from '{model_name}'")
        
        print(f"[{model_names_dict[model_number]} - {fusion_mode}] val_loss={val_loss:.6f}, test_loss={test_loss:.6f}")
        results_summary.append({
            "model_number": model_number,
            "model_name": model_names_dict[model_number],
            "fusion_mode": fusion_mode,
            "val_loss": val_loss,
            "test_loss": test_loss
        })
        
        print(f"{'='*70}\n")

# ------------------- Summary -------------------
print("\n" + "="*70)
print("SUMMARY - Config D (Tier-1 Baseline) Architecture Comparison")
print("="*70)
df_results = pd.DataFrame(results_summary)
print(df_results.to_string(index=False))

# Save summary
df_results.to_csv("results/metrics/model_comparison_Tier1_D_results.csv", index=False)
print("\nResults saved to results/metrics/model_comparison_Tier1_D_results.csv")

print("\nAll models completed!")
