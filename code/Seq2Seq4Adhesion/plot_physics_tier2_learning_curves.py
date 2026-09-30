"""
main_physics_Tier2.py

Training script for Model-3 Config D (time, disp, velocity, edge) with gated fusion
and extrema-weighted loss for event-aware learning.
"""

import os
import json
import random
import argparse
import numpy as np
import tensorflow as tf
import joblib
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow.keras import Model
from tensorflow.keras.layers import (
    Input, Dense, Dropout, TimeDistributed, LayerNormalization,
    Concatenate, RepeatVector, Multiply, Add, Lambda, Reshape
)
from tensorflow.keras.callbacks import ReduceLROnPlateau, EarlyStopping
from tensorflow.keras.optimizers import Adam

from utilities_unsteady import sym_log, tcn_block


# ------------------- GPU / Runtime Setup -------------------
def configure_tensorflow_runtime(require_gpu: bool = False, gpu_index: int = 0, log_devices: bool = False):
    """Configure TensorFlow runtime and optionally require a GPU.

    Notes:
      - This MUST run before creating tensors/models for device settings to take effect.
      - On Windows, TensorFlow GPU support is typically via WSL2 for NVIDIA GPUs.
    """
    if log_devices:
        tf.debugging.set_log_device_placement(True)

    gpus = tf.config.list_physical_devices('GPU')
    if not gpus:
        msg = (
            "No GPU detected by TensorFlow (tf.config.list_physical_devices('GPU') is empty).\n"
            "If you expected a GPU: verify CUDA/driver install and that you are using a GPU-enabled TF build."
        )
        if require_gpu:
            raise RuntimeError(msg)
        print("[TF] " + msg)
        return

    # Optionally select a single GPU.
    if gpu_index < 0 or gpu_index >= len(gpus):
        raise ValueError(f"--gpu_index must be in [0, {len(gpus) - 1}], got {gpu_index}")

    try:
        tf.config.set_visible_devices(gpus[gpu_index], 'GPU')
        gpus = tf.config.list_physical_devices('GPU')
    except Exception:
        # Visible device selection can fail if TF has already initialized devices.
        pass

    # Enable dynamic memory growth to avoid grabbing all VRAM at startup.
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
    except Exception:
        pass

    logical_gpus = tf.config.list_logical_devices('GPU')
    print(f"[TF] Physical GPUs: {len(tf.config.list_physical_devices('GPU'))}, Logical GPUs: {len(logical_gpus)}")
    if logical_gpus:
        print(f"[TF] Using GPU device: {logical_gpus[0].name}")


# ------------------- Determinism Setup -------------------
def set_seed(seed):
    """Set all random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ["TF_FORCE_GPU_ALLOW_GROWTH"] = "true"
    try:
        tf.config.experimental.enable_op_determinism()
    except Exception:
        pass


# ------------------- Feature Engineering -------------------
def causal_va(time_lin, x_lin, alpha=0.3):
    """
    Compute causal velocity and acceleration from displacement time series.
    
    Args:
        time_lin: [N, T] time array
        x_lin: [N, T] displacement array
        alpha: EMA smoothing factor for velocity
        
    Returns:
        v_raw: [N, T] instantaneous velocity
        v_ema: [N, T] exponentially smoothed velocity
        a_smooth: [N, T] acceleration from smoothed velocity
    """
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
    """
    Detect velocity edges (rapid changes) using statistical thresholding.
    
    Args:
        v: [N, T] velocity array
        k: threshold multiplier (num standard deviations)
        
    Returns:
        e: [N, T] binary edge feature (1 = edge detected, 0 = smooth)
    """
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


# ------------------- Model Architecture -------------------
def fusion_gated(e1, e2, tabor):
    """
    Gated fusion: learn to weight two encoder representations based on Tabor parameter.
    
    The network learns a 2-way softmax gate from the Tabor conditioning vector,
    then blends e1 and e2 accordingly. This allows the model to dynamically
    adjust the representation based on material properties.
    
    Args:
        e1: first encoder representation [B, T, C]
        e2: second encoder representation [B, T, C]
        tabor: conditioning vector [B, 1]
        
    Returns:
        fused representation [B, T, C]
    """
    g = Dense(32, activation='relu')(tabor)
    w = Dense(2, activation='softmax')(g)  # [B, 2] weights sum to 1
    
    # Extract and reshape individual weights
    w1 = Reshape((1, 1))(Lambda(lambda x: x[:, :1])(w))  # [B, 1, 1]
    w2 = Reshape((1, 1))(Lambda(lambda x: x[:, 1:])(w))  # [B, 1, 1]
    
    # Weighted combination
    return Add()([Multiply()([e1, w1]), Multiply()([e2, w2])])


def build_model3(num_timesteps, num_features):
    """
    Build Model-3 with TCN encoder and gated Tabor fusion.
    
    Architecture:
        - 4 TCN blocks with increasing dilation (1, 2, 4, 8)
        - Gated fusion with Tabor parameter
        - Time-distributed dense layer + dropout
        - Time-distributed output (1 force value per timestep)
    
    Args:
        num_timesteps: sequence length T
        num_features: number of input features F
        
    Returns:
        Keras Model with inputs [seq, tabor] and output [force_sequence]
    """
    seq_in = Input(shape=(num_timesteps, num_features), name="seq_in")
    tabor_in = Input(shape=(1,), name="tabor_in")
    
    # TCN encoder with progressive dilation
    x = tcn_block(seq_in, 64, dilation=1)
    x = tcn_block(x, 64, dilation=2)
    x = tcn_block(x, 128, dilation=4)
    x = tcn_block(x, 128, dilation=8)
    
    # Gated fusion with normalized variant
    e2 = LayerNormalization()(x)
    x = fusion_gated(x, e2, tabor_in)
    
    # Dense layers
    x = TimeDistributed(Dense(64, activation='relu'))(x)
    x = Dropout(0.05)(x)
    
    # Output layer
    y = TimeDistributed(Dense(1))(x)
    
    return Model([seq_in, tabor_in], y)


# ------------------- Custom Loss Functions -------------------
def extrema_weighted_mse(alpha=3.0, sigma=2.0, turn_alpha=0.0, turn_sigma=1.0):
    """
    Extrema-weighted MSE loss that emphasizes regions near min/max force values.
    
    This loss function identifies the timesteps of minimum and maximum force in each
    sequence, then applies Gaussian weights centered at those locations. This helps
    the model focus on critical adhesion events (pull-off force and maximum compression).
    
    Optionally, can also weight velocity sign-change regions (turning points) when
    turn_alpha > 0, which emphasizes loading/unloading transitions.
    
    Args:
        alpha: weight amplification factor for extrema (higher = more emphasis)
        sigma: Gaussian width for extrema weighting (smaller = more localized)
        turn_alpha: weight amplification for turning points (0 = disabled)
        turn_sigma: Gaussian width for turning point weighting
        
    Returns:
        Loss function compatible with Keras compilation
    """
    # Cast to TF constants for safety
    sigma = tf.cast(sigma, tf.float32)
    turn_sigma = tf.cast(turn_sigma, tf.float32)
    
    def loss_fn(y_true, y_pred):
        # y_true, y_pred: [B, T, 1] -> squeeze to [B, T]
        y_true_sq = tf.squeeze(y_true, axis=-1)
        y_pred_sq = tf.squeeze(y_pred, axis=-1)
        
        B = tf.shape(y_true_sq)[0]
        T = tf.shape(y_true_sq)[1]
        
        # Time index vector [1, T]
        t = tf.range(T, dtype=tf.float32)[tf.newaxis, :]
        
        # Find extrema indices for each sample [B, 1]
        t_min = tf.cast(tf.argmin(y_true_sq, axis=1), tf.float32)[:, tf.newaxis]
        t_max = tf.cast(tf.argmax(y_true_sq, axis=1), tf.float32)[:, tf.newaxis]
        
        # Compute Gaussian weights around min and max [B, T]
        w_min = tf.exp(-0.5 * tf.square((t - t_min) / tf.maximum(sigma, 1e-6)))
        w_max = tf.exp(-0.5 * tf.square((t - t_max) / tf.maximum(sigma, 1e-6)))
        
        # Combined extrema weight: baseline + amplified extrema
        w = 1.0 + alpha * (w_min + w_max)  # [B, T]
        
        # Optional turning-point weights (velocity sign changes from y_true)
        if turn_alpha > 0.0:
            dy = y_true_sq[:, 1:] - y_true_sq[:, :-1]  # [B, T-1]
            sgn = tf.sign(dy)
            sc = tf.cast(tf.abs(sgn[:, 1:] - sgn[:, :-1]) > 1.5, tf.float32)  # [B, T-2]
            turn = tf.pad(sc, [[0, 0], [1, 1]])  # [B, T]
            
            # Spread with a Gaussian around turning points (convolution-free approximation)
            # Use the first turning point as center (or could sum over all)
            turn_centers = tf.cast(tf.argmax(turn, axis=1), tf.float32)[:, tf.newaxis]  # [B, 1]
            w_turn = 1.0 + turn_alpha * tf.exp(-0.5 * tf.square((t - turn_centers) / tf.maximum(turn_sigma, 1e-6)))
            w *= w_turn
        
        # Normalize weights per sample (keeps loss scale consistent)
        w = w / tf.reduce_mean(w, axis=1, keepdims=True)
        
        # Weighted MSE
        mse = tf.square(y_true_sq - y_pred_sq)  # [B, T]
        weighted_mse = w * mse  # [B, T]
        
        # Mean over time, then over batch
        loss = tf.reduce_mean(tf.reduce_mean(weighted_mse, axis=1))
        
        return loss
    
    return loss_fn


# ------------------- Optional Alternative Loss (commented) -------------------
"""
def turning_point_weighted_mse(alpha_extrema=3.0, sigma_extrema=2.0, 
                                alpha_turn=1.5, sigma_turn=1.0):
    '''
    Alternative loss that also emphasizes turning points (velocity sign changes).
    
    In addition to extrema weighting, this loss identifies where the force derivative
    changes sign (loading→unloading transitions, etc.) and adds Gaussian weights
    around those timesteps.
    
    Args:
        alpha_extrema, sigma_extrema: extrema weighting params
        alpha_turn, sigma_turn: turning point weighting params
        
    Returns:
        Loss function compatible with Keras
    '''
    def loss_fn(y_true, y_pred):
        B = tf.shape(y_true)[0]
        T = tf.shape(y_true)[1]
        
        y_true_sq = tf.squeeze(y_true, axis=-1)
        y_pred_sq = tf.squeeze(y_pred, axis=-1)
        
        # Extrema weights (same as before)
        t_min = tf.argmin(y_true_sq, axis=1, output_type=tf.int32)
        t_max = tf.argmax(y_true_sq, axis=1, output_type=tf.int32)
        t_indices = tf.range(T, dtype=tf.float32)[tf.newaxis, :]
        t_min_f = tf.cast(t_min, tf.float32)[:, tf.newaxis]
        t_max_f = tf.cast(t_max, tf.float32)[:, tf.newaxis]
        
        w_min = tf.exp(-0.5 * tf.square((t_indices - t_min_f) / sigma_extrema))
        w_max = tf.exp(-0.5 * tf.square((t_indices - t_max_f) / sigma_extrema))
        w_extrema = 1.0 + alpha_extrema * (w_min + w_max)
        
        # Turning point detection: first differences and sign changes
        dy = y_true_sq[:, 1:] - y_true_sq[:, :-1]  # [B, T-1]
        sign_dy = tf.sign(dy)
        sign_change = tf.abs(sign_dy[:, 1:] - sign_dy[:, :-1]) > 1.5  # [B, T-2]
        
        # Pad to [B, T]
        turn_mask = tf.pad(tf.cast(sign_change, tf.float32), 
                          [[0, 0], [1, 1]], constant_values=0.0)
        
        # Convolve with Gaussian to spread emphasis around turning points
        # (simplified: just use mask as-is, or implement Gaussian blur)
        w_turn = 1.0 + alpha_turn * turn_mask
        
        # Combine weights
        w = w_extrema * w_turn
        w = w / tf.reduce_mean(w, axis=1, keepdims=True)
        
        # Weighted MSE
        mse = tf.square(y_true_sq - y_pred_sq)
        weighted_mse = w * mse
        loss = tf.reduce_mean(tf.reduce_mean(weighted_mse, axis=1))
        
        return loss
    
    return loss_fn
"""


# ------------------- Main Training Script -------------------
def main(args):
    """Main training workflow."""
    
    # Configure runtime / GPU BEFORE building any models.
    configure_tensorflow_runtime(
        require_gpu=args.require_gpu,
        gpu_index=args.gpu_index,
        log_devices=args.log_device_placement,
    )

    # Set seed for reproducibility
    set_seed(args.seed)
    
    # Safety validation
    if args.sigma <= 0:
        raise ValueError("--sigma must be > 0")
    
    print(f"\n{'='*70}")
    print(f"Training Model-3 Config D with Gated Fusion and Extrema-Weighted Loss")
    print(f"{'='*70}")
    print(f"Hyperparameters:")
    print(f"  Epochs: {args.epochs}, Batch size: {args.batch_size}")
    print(f"  LR: {args.lr}, Min LR: {args.lr * args.min_lr_factor}")
    print(f"  Loss: alpha={args.alpha}, sigma={args.sigma}")
    print(f"  Turning points: {'enabled' if args.use_turning_points else 'disabled'}")
    print(f"  Edge detector: k={args.k_edge}")
    print(f"  Seed: {args.seed}")
    print(f"{'='*70}\n")
    
    # Create output directories
    os.makedirs("Figures", exist_ok=True)
    os.makedirs("SavedModels", exist_ok=True)
    
    # ------------------- Load Data -------------------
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
    
    print(f"Raw data shapes: time={time_raw.shape}, disp={disp_raw.shape}, "
          f"force={force_raw.shape}, tabor={tabor_raw.shape}")
    
    # ------------------- Outlier Removal -------------------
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
    print(f"Final data shape: {time_raw.shape}")
    
    # ------------------- Transforms -------------------
    print("Applying sym_log transforms...")
    time_scl = sym_log(sym_log(time_raw))
    disp_scl = sym_log(disp_raw)
    force_scl = sym_log(force_raw)
    tabor_scl = sym_log(tabor_raw)
    
    # ------------------- Feature Engineering -------------------
    print("Computing velocity and edge features...")
    v_raw, v_ema, a_smooth = causal_va(time_raw, disp_raw, alpha=0.3)
    edge_feature = edge_from_v(v_raw, k=args.k_edge)
    
    # Build Config D: [time, disp, velocity, edge]
    X_seq = np.stack([time_scl, disp_scl, v_raw, edge_feature], axis=-1).astype(np.float32)
    X_tabor = tabor_scl.mean(axis=1, keepdims=True).astype(np.float32)
    Y = force_scl[..., None].astype(np.float32)  # [N, T, 1]
    
    N, T, F = X_seq.shape
    print(f"Feature arrays: X_seq={X_seq.shape}, X_tabor={X_tabor.shape}, Y={Y.shape}")
    
    # Validate shapes
    assert X_seq.ndim == 3, f"X_seq should be 3D, got {X_seq.shape}"
    assert Y.ndim == 3, f"Y should be 3D, got {Y.shape}"
    assert X_tabor.ndim == 2, f"X_tabor should be 2D, got {X_tabor.shape}"
    
    # ------------------- Split Data -------------------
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
    
    # ------------------- Fit Scalers -------------------
    print("Fitting scalers on training data...")
    s_seq = StandardScaler().fit(Xtr.reshape(-1, F))
    s_tab = StandardScaler().fit(Xtab_tr)
    s_y = StandardScaler().fit(Ytr.reshape(-1, 1))
    
    # Transform all sets
    Xtr_s = s_seq.transform(Xtr.reshape(-1, F)).reshape(Xtr.shape).astype(np.float32)
    Xva_s = s_seq.transform(Xva.reshape(-1, F)).reshape(Xva.shape).astype(np.float32)
    Xte_s = s_seq.transform(Xte.reshape(-1, F)).reshape(Xte.shape).astype(np.float32)
    
    Xtab_tr_s = s_tab.transform(Xtab_tr).astype(np.float32)
    Xtab_va_s = s_tab.transform(Xtab_va).astype(np.float32)
    Xtab_te_s = s_tab.transform(Xtab_te).astype(np.float32)
    
    Ytr_s = s_y.transform(Ytr.reshape(-1, 1)).reshape(Ytr.shape).astype(np.float32)
    Yva_s = s_y.transform(Yva.reshape(-1, 1)).reshape(Yva.shape).astype(np.float32)
    Yte_s = s_y.transform(Yte.reshape(-1, 1)).reshape(Yte.shape).astype(np.float32)
    
    # ------------------- Build Model -------------------
    print(f"\nBuilding Model-3 (T={T}, F={F})...")
    tf.keras.backend.clear_session()
    model = build_model3(T, F)
    model.summary()
    
    # ------------------- Compile with Custom Loss -------------------
    print(f"\nCompiling with extrema_weighted_mse (alpha={args.alpha}, sigma={args.sigma})...")
    loss_fn = extrema_weighted_mse(
        alpha=args.alpha,
        sigma=args.sigma,
        turn_alpha=(1.5 if args.use_turning_points else 0.0),
        turn_sigma=1.0
    )
    model.compile(
        optimizer=Adam(learning_rate=args.lr),
        loss=loss_fn
    )
    
    # ------------------- Callbacks -------------------
    reduce_lr = ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=args.lr_patience,
        min_lr=args.lr * args.min_lr_factor,
        verbose=1
    )
    
    early_stop = EarlyStopping(
        monitor="val_loss",
        patience=args.stop_patience,
        restore_best_weights=True,
        verbose=1
    )
    
    # ------------------- Train -------------------
    print(f"\nTraining for up to {args.epochs} epochs...")
    history = model.fit(
        [Xtr_s, Xtab_tr_s], Ytr_s,
        validation_data=([Xva_s, Xtab_va_s], Yva_s),
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=[reduce_lr, early_stop],
        verbose=1
    )
    
    # ------------------- Evaluate -------------------
    val_loss = float(model.evaluate([Xva_s, Xtab_va_s], Yva_s, verbose=0))
    test_loss = float(model.evaluate([Xte_s, Xtab_te_s], Yte_s, verbose=0))
    train_loss = float(history.history["loss"][-1])
    
    print(f"\n{'='*70}")
    print(f"Training Complete!")
    print(f"  Final train loss: {train_loss:.6f}")
    print(f"  Final val loss: {val_loss:.6f}")
    print(f"  Final test loss: {test_loss:.6f}")
    print(f"{'='*70}\n")
    
    # ------------------- Save Artifacts -------------------
    if args.save_artifacts:
        base = f"model3_D_gated_extrema_a{args.alpha}_s{args.sigma}{args.run_tag}"
        print(f"Saving artifacts with base name: {base}")
        
        # (1) Save model
         model_path = f"results/models/{base}.h5"
        model.save(model_path)
        print(f"  ✓ Model saved: {model_path}")
        
        # (2) Save scalers
         joblib.dump(s_seq, f"results/models/{base}_scaler_seq.pkl")
         joblib.dump(s_tab, f"results/models/{base}_scaler_tab.pkl")
         joblib.dump(s_y, f"results/models/{base}_scaler_y.pkl")
        print(f"  ✓ Scalers saved")
        
        # (3) Save learning curve plot
        plt.figure(figsize=(8, 5))
        plt.plot(history.history["loss"], label="train", linewidth=2)
        plt.plot(history.history["val_loss"], label="val", linewidth=2)
        plt.xlabel("Epoch", fontsize=12)
        plt.ylabel("Loss", fontsize=12)
        plt.title(f"Learning Curve: {base}", fontsize=14)
        plt.legend(fontsize=10)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
         learning_plot = f"figures/generated/{base}_learning.png"
        plt.savefig(learning_plot, dpi=150)
        plt.close()
        print(f"  ✓ Learning curve: {learning_plot}")
        
        # (4) Save metadata JSON
        meta = {
            "config": "D",
            "fusion": "gated",
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": float(args.lr),
            "alpha": float(args.alpha),
            "sigma": float(args.sigma),
            "k_edge": float(args.k_edge),
            "use_turning_points": args.use_turning_points,
            "val_loss": float(val_loss),
            "test_loss": float(test_loss),
            "train_loss": float(train_loss),
            "num_timesteps": int(T),
            "num_features": int(F),
            "seed": args.seed,
            "history": {
                "loss": [float(x) for x in history.history.get("loss", [])],
                "val_loss": [float(x) for x in history.history.get("val_loss", [])]
            }
        }
        
         meta_path = f"results/training/{base}.json"
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2)
        print(f"  ✓ Metadata: {meta_path}")
        
        print(f"\nAll artifacts saved successfully!")
    
    print(f"\n[Config D] val_loss={val_loss:.6f}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train Model-3 Config D with extrema-weighted loss"
    )

    # Runtime / device selection
    parser.add_argument("--require_gpu", action="store_true", default=False,
                       help="Fail fast if TensorFlow cannot see a GPU")
    parser.add_argument("--gpu_index", type=int, default=0,
                       help="GPU index to use when multiple GPUs are present")
    parser.add_argument("--log_device_placement", action="store_true", default=False,
                       help="Log TensorFlow op device placement (very verbose)")
    
    # Training hyperparameters
    parser.add_argument("--epochs", type=int, default=2000,
                       help="Maximum number of training epochs")
    parser.add_argument("--batch_size", type=int, default=8,
                       help="Training batch size")
    parser.add_argument("--lr", type=float, default=1e-4,
                       help="Initial learning rate")
    parser.add_argument("--min_lr_factor", type=float, default=1e-3,
                       help="Minimum LR factor (min_lr = lr * factor)")
    
    # Callback parameters
    parser.add_argument("--stop_patience", type=int, default=30,
                       help="Early stopping patience (epochs)")
    parser.add_argument("--lr_patience", type=int, default=20,
                       help="LR reduction patience (epochs)")
    
    # Loss function parameters
    parser.add_argument("--alpha", type=float, default=3.0,
                       help="Extrema weight amplification factor")
    parser.add_argument("--sigma", type=float, default=2.0,
                       help="Gaussian width for extrema weighting")
    parser.add_argument("--use_turning_points", action="store_true", default=False,
                       help="Also weight velocity sign-change regions")
    
    # Feature engineering parameters
    parser.add_argument("--k_edge", type=float, default=1.0,
                       help="Edge detector threshold (std multiplier)")
    
    # Experiment management
    parser.add_argument("--run_tag", type=str, default="",
                       help="Optional tag to append to saved filenames")
    parser.add_argument("--save_artifacts", action="store_true", default=True,
                       help="Save model, scalers, plots, and metadata")
    parser.add_argument("--seed", type=int, default=1337,
                       help="Random seed for reproducibility")
    
    args = parser.parse_args()
    main(args)
