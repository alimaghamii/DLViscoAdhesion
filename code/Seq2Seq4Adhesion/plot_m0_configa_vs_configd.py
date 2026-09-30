"""
main_M0_ConfigA_vs_ConfigD.py

Ablation study: M0 (LSTM base) with CONCAT fusion on Config A vs Config D.

Config A: minimal, data-driven features (time + indentation only)
Config D: physics-guided features (time, indentation, velocity, edge detection)

This script isolates the effect of feature engineering by keeping the model
(M0 + concat) and hyperparameters identical, varying only the input channels.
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
    Input, Dense, Dropout, TimeDistributed, 
    Concatenate, RepeatVector, LSTM
)
from tensorflow.keras.callbacks import ReduceLROnPlateau, EarlyStopping
from tensorflow.keras.optimizers import Adam

from utilities_unsteady import sym_log, PullOffTimeMAEMultiInput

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
CONFIG_MODE = 'a'  # 'a', 'd', or 'both'
FUSION_MODE = 'concat'

EPOCHS = 2000
BATCH_SIZE = 8
LEARNING_RATE = 0.0001
MIN_LEARNING_RATE = LEARNING_RATE * 0.001
stop_patience = 30
LR_patience = 20

train = True  # Set True to train; False to load and evaluate

os.makedirs("Figures", exist_ok=True)
os.makedirs("SavedModels", exist_ok=True)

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

# Feature engineering for velocity and edge (for Config D)
print("Computing velocity and edge features...")
v_raw, v_ema, a_smooth = causal_va(time_raw, disp_raw, alpha=0.3)
edge_feature = edge_from_v(v_raw, k=1.0)

# Force (same for both configs)
Y = force_scl[..., np.newaxis].astype(np.float32)

# Split data (same for both configs)
print("Splitting data (train/val/test: 80%/10%/10%)...")
idx_all = np.arange(time_raw.shape[0])
tr, te = train_test_split(idx_all, test_size=0.2, random_state=42)
te, va = train_test_split(te, test_size=0.5, random_state=42)

def split(arr):
    return arr[tr], arr[va], arr[te]

Ytr, Yva, Yte = split(Y)

# Split Tabor (same for both)
Xtab_tr, Xtab_va, Xtab_te = split(tabor_scl.mean(axis=1, keepdims=True).astype(np.float32))

print(f"Split sizes: train={len(tr)}, val={len(va)}, test={len(te)}")

# ------------------- Config A: Minimal Features (time + disp only) -------------------
print("\n[CONFIG A] Building minimal feature set (time + indentation)...")
X_seq_A = np.stack([time_scl, disp_scl], axis=-1).astype(np.float32)
Xtr_A, Xva_A, Xte_A = split(X_seq_A)
N_A, T_A, F_A = Xtr_A.shape
print(f"Config A shape: X_seq={X_seq_A.shape} → train={Xtr_A.shape}, val={Xva_A.shape}, test={Xte_A.shape}")

# ------------------- Config D: Physics-Guided Features -------------------
print("\n[CONFIG D] Building physics-guided feature set (time, indentation, velocity, edge)...")
X_seq_D = np.stack([time_scl, disp_scl, v_raw, edge_feature], axis=-1).astype(np.float32)
Xtr_D, Xva_D, Xte_D = split(X_seq_D)
N_D, T_D, F_D = Xtr_D.shape
print(f"Config D shape: X_seq={X_seq_D.shape} → train={Xtr_D.shape}, val={Xva_D.shape}, test={Xte_D.shape}")

# ------------------- Model Definition: M0 LSTM Base + Concat -------------------
def build_model_m0_concat(num_timesteps, num_features):
    """M0: LSTM base + concat Tabor conditioning."""
    print(f"[INFO] Building M0 (LSTM base + concat, timesteps={num_timesteps}, features={num_features})")
    seq_in = Input(shape=(num_timesteps, num_features), name="seq_in")
    tabor_in = Input(shape=(1,), name="tabor_in")
    
    # Concat Tabor across time
    tabor_tiled = RepeatVector(num_timesteps)(tabor_in)
    x = Concatenate(axis=-1)([seq_in, tabor_tiled])
    
    # Two LSTM layers
    x = LSTM(256, return_sequences=True, activation='tanh')(x)
    x = Dropout(0.05)(x)
    x = LSTM(128, return_sequences=True, activation='tanh')(x)
    x = Dropout(0.05)(x)
    
    # Output layers
    x = TimeDistributed(Dense(64, activation='relu'))(x)
    x = Dropout(0.05)(x)
    y = TimeDistributed(Dense(1, activation='linear'))(x)
    
    return Model(inputs=[seq_in, tabor_in], outputs=y)


# ------------------- Training Function -------------------
def train_and_evaluate(config_name, Xtr, Xva, Xte, Xtab_tr, Xtab_va, Xtab_te, Ytr, Yva, Yte):
    """Train M0 concat on given config and return results."""
    
    print(f"\n{'='*70}")
    print(f"TRAINING M0 + CONCAT on {config_name}")
    print(f"{'='*70}")
    
    N, T, F = Xtr.shape
    model_name = f"results/models/model_M0_concat_{config_name}.h5"
    scaler_seq_name = f"results/models/scaler_seq_M0_{config_name}.pkl"
    scaler_tab_name = f"results/models/scaler_tab_M0_{config_name}.pkl"
    scaler_y_name = f"results/models/scaler_y_M0_{config_name}.pkl"
    history_name = f"results/training/training_history_M0_concat_{config_name}.json"
    
    if train:
        print(f"[INFO] Training enabled for {config_name}")
        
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
        
        # Save scalers
        joblib.dump(s_seq, scaler_seq_name)
        joblib.dump(s_tab, scaler_tab_name)
        joblib.dump(s_y, scaler_y_name)
        
        # Build and compile model
        tf.keras.backend.clear_session()
        model = build_model_m0_concat(T, F)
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
        print(f"[INFO] Fitting M0 + concat on {config_name}...")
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
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        
        axes[0, 0].plot(history.history['loss'], label='Training Loss')
        axes[0, 0].plot(history.history['val_loss'], label='Validation Loss')
        axes[0, 0].set_xlabel('Epochs')
        axes[0, 0].set_ylabel('Loss (MSE)')
        axes[0, 0].set_title(f'Loss Curve - M0 Concat ({config_name})')
        axes[0, 0].legend()
        
        axes[0, 1].plot(pull_off_callback.train_mae, label='Pull-off Time MAE (Train)')
        axes[0, 1].plot(pull_off_callback.val_mae, label='Pull-off Time MAE (Val)')
        axes[0, 1].set_xlabel('Epochs')
        axes[0, 1].set_ylabel(r'$\widehat{t}_{po}$ (MAE)')
        axes[0, 1].set_title('Pull-off Time MAE')
        axes[0, 1].legend()
        
        axes[1, 0].plot(pull_off_callback.train_force_mae, label='Pull-off Force MAE (Train)')
        axes[1, 0].plot(pull_off_callback.val_force_mae, label='Pull-off Force MAE (Val)')
        axes[1, 0].set_xlabel('Epochs')
        axes[1, 0].set_ylabel(r'$\widehat{P}_{po}$ (MAE)')
        axes[1, 0].set_title('Pull-off Force MAE')
        axes[1, 0].legend()
        
        axes[1, 1].plot(pull_off_callback.train_work_mae, label='Pull-off Work MAE (Train)')
        axes[1, 1].plot(pull_off_callback.val_work_mae, label='Pull-off Work MAE (Val)')
        axes[1, 1].set_xlabel('Epochs')
        axes[1, 1].set_ylabel('Work (MAE)')
        axes[1, 1].set_title('Pull-off Work MAE')
        axes[1, 1].legend()
        
        plt.tight_layout()
        plt.savefig(f"figures/generated/learning_curves_M0_concat_{config_name}.png", dpi=300, bbox_inches='tight')
        plt.close()
        
        # Save history JSON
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
        with open(history_name, "w") as f:
            json.dump(convert_to_serializable(training_history), f)
        print(f"[INFO] Saved training history to {history_name}")
        
        val_loss = float(history.history['val_loss'][-1])
        test_loss = float(model.evaluate([Xte_s, Xtab_te_s], Yte_s, verbose=0)[0])
        
    else:
        print(f"[INFO] Training disabled. Loading model from '{model_name}'")
        if not os.path.exists(model_name):
            print(f"Model file '{model_name}' not found.")
            return None
        
        try:
            model = tf.keras.models.load_model(model_name)
            s_seq = joblib.load(scaler_seq_name)
            s_tab = joblib.load(scaler_tab_name)
            s_y = joblib.load(scaler_y_name)
            
            Xte_s = s_seq.transform(Xte.reshape(-1, F)).reshape(Xte.shape).astype(np.float32)
            Xtab_te_s = s_tab.transform(Xtab_te).astype(np.float32)
            Yte_s = s_y.transform(Yte.reshape(-1, 1)).reshape(Yte.shape).astype(np.float32)
            
            val_loss = float(model.evaluate([Xte_s, Xtab_te_s], Yte_s, verbose=0)[0])
            test_loss = val_loss
            
            print(f"Model loaded from '{model_name}'")
        except Exception as e:
            print(f"Failed to load model: {e}")
            return None
    
    print(f"[M0 Concat - {config_name}] val_loss={val_loss:.6f}, test_loss={test_loss:.6f}")
    
    return {
        "config": config_name,
        "val_loss": val_loss,
        "test_loss": test_loss,
        "model_path": model_name,
        "history_path": history_name
    }


# ================ MAIN EXECUTION ================

results = []

if CONFIG_MODE in ['a', 'both']:
    result_a = train_and_evaluate('config_a', Xtr_A, Xva_A, Xte_A, 
                                   Xtab_tr, Xtab_va, Xtab_te, 
                                   Ytr, Yva, Yte)
    if result_a:
        results.append(result_a)

if CONFIG_MODE in ['d', 'both']:
    result_d = train_and_evaluate('config_d', Xtr_D, Xva_D, Xte_D, 
                                   Xtab_tr, Xtab_va, Xtab_te, 
                                   Ytr, Yva, Yte)
    if result_d:
        results.append(result_d)

# ================ SUMMARY ================
print("\n" + "="*70)
print("SUMMARY - M0 Concat: Config A vs Config D Ablation")
print("="*70)
if results:
    df_results = pd.DataFrame(results)
    print(df_results.to_string(index=False))
    df_results.to_csv("results/metrics/ablation_M0_ConfigA_vs_ConfigD_results.csv", index=False)
    print("\nResults saved to results/metrics/ablation_M0_ConfigA_vs_ConfigD_results.csv")

print("\nAblation study completed!")
