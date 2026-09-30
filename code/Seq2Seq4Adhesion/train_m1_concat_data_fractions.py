"""
train_m1_concat_data_fractions.py

Data-efficiency experiment for the M1-concat reference surrogate (Figure 5d).

Trains the manuscript M1 architecture (called ``model 0`` in the legacy
training code): LSTM 256 -> Dropout -> LSTM 128 -> Dropout, with concatenated
Tabor conditioning and Config D features, on nested training subsamples:

    75%, 50%, 25%, 12.5%, 6.25%, 3.125%, 1.55125%

The validation and test sets are held fixed across all runs (identical split
to the canonical Tier-1D comparison in plot_tier1d_learning_and_pareto.py).
Five independently shuffled folds are trained for every fraction. Validation
and test indices stay fixed, and the training subsets remain nested within
each fold. Each run fits its own scalers, while cross-fraction test metrics
are computed after inverse scaling on the common sym-log force scale.

Outputs:
    results/fractions/m1_concat/fold_{1..5}/fraction_{pct}/
    results/metrics/m1_concat_data_fraction_test_error.json
"""

import argparse
import hashlib
import os
import json
import random
import traceback
from pathlib import Path

import joblib
import numpy as np
import tensorflow as tf

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from tensorflow.keras import Model
from tensorflow.keras.layers import (
    Input, Dense, Dropout, TimeDistributed,
    Concatenate, RepeatVector, LSTM,
)
from tensorflow.keras.callbacks import Callback, ReduceLROnPlateau, EarlyStopping
from tensorflow.keras.optimizers import Adam

from utilities_unsteady import sym_log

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
EPOCHS = 2000
BATCH_SIZE = 8
LEARNING_RATE = 0.0001
MIN_LEARNING_RATE = LEARNING_RATE * 0.001
stop_patience = 30
LR_patience = 20

FRACTIONS_TO_TRAIN = [0.75, 0.5, 0.25, 0.125, 0.0625, 0.03125, 0.0155125]
FOLD_SEEDS = [1337, 1338, 1339, 1340, 1341]
ARCHITECTURE_ID = "manuscript_m1_legacy_model0_concat_v1"
PAPER_M1_CONCAT_TEST_MSE_SYMLOG = 0.0005009624584699
REPO_ROOT = Path(__file__).resolve().parents[2]
ARTIFACT_ROOT = REPO_ROOT / "results" / "fractions" / "m1_concat"
METRICS_PATH = REPO_ROOT / "results" / "metrics" / "m1_concat_data_fraction_test_error.json"
FOLD_METRICS_PATH = REPO_ROOT / "results" / "metrics" / "m1_concat_data_fraction_fold_runs.json"
SPLIT_PATH = ARTIFACT_ROOT / "split_indices.npz"
FAILURES_PATH = ARTIFACT_ROOT / "run_failures.json"


class LearningRateHistory(Callback):
    """Record the optimizer learning rate after every epoch."""

    def __init__(self):
        super().__init__()
        self.values = []

    def on_epoch_end(self, epoch, logs=None):
        self.values.append(float(tf.keras.backend.get_value(self.model.optimizer.learning_rate)))


def index_hash(indices):
    """Stable hash used to prove that every run used the same split."""
    values = np.asarray(indices, dtype=np.int64)
    return hashlib.sha256(values.tobytes()).hexdigest()


def fraction_slug(fraction):
    return f"fraction_{fraction * 100:g}".replace(".", "p")


def json_dump(data, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, allow_nan=False)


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

        vi = np.zeros(T, np.float32)
        if T > 1:
            vi[1:] = dx / dt
            vi[0] = vi[1]
        v[i] = vi

        vi_e = np.zeros(T, np.float32)
        vi_e[0] = vi[0]
        for t in range(1, T):
            vi_e[t] = alpha * vi[t] + (1 - alpha) * vi_e[t - 1]
        vema[i] = vi_e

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


def fusion_concat(seq, tabor, timesteps):
    """Tile tabor across time and concat as extra channels."""
    t = RepeatVector(timesteps)(tabor)
    return Concatenate(axis=-1)([seq, t])


def build_manuscript_m1_concat(num_timesteps, num_features):
    """Manuscript M1 (legacy code model 0) with concat conditioning."""
    seq_in = Input(shape=(num_timesteps, num_features), name="seq_in")
    tabor_in = Input(shape=(1,), name="tabor_in")

    x = fusion_concat(seq_in, tabor_in, num_timesteps)
    x = LSTM(256, return_sequences=True, activation="tanh")(x)
    x = Dropout(0.05)(x)
    x = LSTM(128, return_sequences=True, activation="tanh")(x)
    x = Dropout(0.05)(x)
    x = TimeDistributed(Dense(64, activation="relu"))(x)
    x = Dropout(0.05)(x)
    y = TimeDistributed(Dense(1, activation="linear"))(x)
    return Model(inputs=[seq_in, tabor_in], outputs=y)


# ------------------- Data Loading (identical to plot_tier1d_learning_and_pareto.py) -------------------
print("Loading data...")
file_paths = [
    'data/processed/seq2seq/slice_1.csv',
    'data/processed/seq2seq/slice_2.csv',
    'data/processed/seq2seq/slice_3.csv',
    'data/processed/seq2seq/slice_4.csv',
]

time_raw = np.loadtxt(file_paths[0], delimiter=',', skiprows=1)
disp_raw = np.loadtxt(file_paths[1], delimiter=',', skiprows=1)
force_raw = np.loadtxt(file_paths[2], delimiter=',', skiprows=1)
tabor_raw = np.loadtxt(file_paths[3], delimiter=',', skiprows=1)

# Outlier removal (same thresholds as the canonical script)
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
time_scl = sym_log(sym_log(time_raw))
disp_scl = sym_log(disp_raw)
force_scl = sym_log(force_raw)
tabor_scl = sym_log(tabor_raw)

# Config D features: [time, disp, velocity, edge]
v_raw, v_ema, a_smooth = causal_va(time_raw, disp_raw, alpha=0.3)
edge_feature = edge_from_v(v_raw, k=1.0)

X_seq = np.stack([time_scl, disp_scl, v_raw, edge_feature], axis=-1).astype(np.float32)
X_tabor = tabor_scl.mean(axis=1, keepdims=True).astype(np.float32)
Y = force_scl[..., np.newaxis].astype(np.float32)

N, T, F = X_seq.shape
print(f"Feature arrays: X_seq={X_seq.shape}, X_tabor={X_tabor.shape}, Y={Y.shape}")

# Fixed 80/10/10 split - val/test indices are identical to the canonical run
# and stay fixed across every fraction trained below.
print("Splitting data (train/val/test: 80%/10%/10%)...")
idx_all = np.arange(N)
tr, te = train_test_split(idx_all, test_size=0.2, random_state=42)
te, va = train_test_split(te, test_size=0.5, random_state=42)


def split(arr):
    return arr[tr], arr[va], arr[te]


Xva, Xte = split(X_seq)[1:]
Xtab_va, Xtab_te = split(X_tabor)[1:]
Yva, Yte = split(Y)[1:]

print(f"Split sizes: train(full)={len(tr)}, val={len(va)}, test={len(te)}")


def prepare_splits(fold_seeds):
    """Persist the canonical split and construct nested subsets for each fold."""
    ARTIFACT_ROOT.mkdir(parents=True, exist_ok=True)
    expected = {"train": tr, "validation": va, "test": te}
    if SPLIT_PATH.exists():
        with np.load(SPLIT_PATH) as saved:
            for name, values in expected.items():
                if not np.array_equal(saved[name], values):
                    raise AssertionError(f"Saved {name} indices differ from the canonical 100% pipeline")
    else:
        np.savez_compressed(SPLIT_PATH, **expected)
    json_dump(
        {
            "split_seed": 42,
            "n_total": int(N),
            "train_indices_sha256": index_hash(tr),
            "validation_indices_sha256": index_hash(va),
            "test_indices_sha256": index_hash(te),
            "n_train": int(len(tr)),
            "n_validation": int(len(va)),
            "n_test": int(len(te)),
        },
        ARTIFACT_ROOT / "split_manifest.json",
    )

    folds = {}
    for fold_id, fold_seed in enumerate(fold_seeds, start=1):
        rng = np.random.RandomState(fold_seed)
        shuffled = tr.copy()
        rng.shuffle(shuffled)
        subsets = {}
        previous = None
        for fraction in FRACTIONS_TO_TRAIN:
            count = max(1, int(round(fraction * len(shuffled))))
            subset = shuffled[:count].copy()
            subsets[fraction] = subset
            if previous is not None and not set(subset).issubset(set(previous)):
                raise AssertionError(f"Training fractions are not nested in fold {fold_id}")
            previous = subset
        folds[fold_id] = {"seed": fold_seed, "subsets": subsets}
    return folds


def scaled_arrays(train_indices, s_seq, s_tab, s_y):
    x_train = X_seq[train_indices]
    tab_train = X_tabor[train_indices]
    y_train = Y[train_indices]
    return (
        s_seq.transform(x_train.reshape(-1, F)).reshape(x_train.shape).astype(np.float32),
        s_tab.transform(tab_train).astype(np.float32),
        s_y.transform(y_train.reshape(-1, 1)).reshape(y_train.shape).astype(np.float32),
        s_seq.transform(Xva.reshape(-1, F)).reshape(Xva.shape).astype(np.float32),
        s_tab.transform(Xtab_va).astype(np.float32),
        s_y.transform(Yva.reshape(-1, 1)).reshape(Yva.shape).astype(np.float32),
        s_seq.transform(Xte.reshape(-1, F)).reshape(Xte.shape).astype(np.float32),
        s_tab.transform(Xtab_te).astype(np.float32),
        s_y.transform(Yte.reshape(-1, 1)).reshape(Yte.shape).astype(np.float32),
    )


def evaluate_test_metrics(model, x_test, tab_test, y_test_standardized, y_scaler):
    pred_standardized = model.predict([x_test, tab_test], verbose=0)
    pred_symlog = y_scaler.inverse_transform(pred_standardized.reshape(-1, 1)).reshape(Yte.shape)
    return {
        "test_mse_standardized": float(np.mean(np.square(pred_standardized - y_test_standardized))),
        "test_mae_standardized": float(np.mean(np.abs(pred_standardized - y_test_standardized))),
        "test_mse_symlog": float(np.mean(np.square(pred_symlog - Yte))),
        "test_mae_symlog": float(np.mean(np.abs(pred_symlog - Yte))),
    }


def verify_saved_run(run_dir, metadata):
    """Reload an artifact bundle and reproduce both stored test metrics."""
    # Keras 3 cannot always deserialize the legacy HDF5 shorthand loss
    # configuration ("mse"). Verification only needs inference, so avoid
    # restoring the compile/optimizer state.
    model = tf.keras.models.load_model(run_dir / "model.h5", compile=False)
    s_seq = joblib.load(run_dir / "scaler_sequence.pkl")
    s_tab = joblib.load(run_dir / "scaler_tabor.pkl")
    s_y = joblib.load(run_dir / "scaler_target.pkl")
    train_indices = np.load(run_dir / "train_indices.npy")
    expected_hashes = {
        "train_indices_sha256": index_hash(train_indices),
        "validation_indices_sha256": index_hash(va),
        "test_indices_sha256": index_hash(te),
    }
    for key, value in expected_hashes.items():
        if metadata.get(key) != value:
            raise AssertionError(f"Split hash verification failed for {run_dir.name}: {key}")
    arrays = scaled_arrays(train_indices, s_seq, s_tab, s_y)
    xte_s, tabte_s, yte_s = arrays[6:]
    checks = evaluate_test_metrics(model, xte_s, tabte_s, yte_s, s_y)
    for key, value in checks.items():
        if not np.isclose(value, metadata[key], rtol=1e-5, atol=1e-7):
            raise AssertionError(f"Reload verification failed for {run_dir.name}: {key}")


def train_fraction(fraction, train_indices, run_dir, fold_id, fold_seed):
    pct = float(fraction * 100.0)
    run_dir.mkdir(parents=True, exist_ok=True)
    np.save(run_dir / "train_indices.npy", train_indices)

    x_train, tab_train, y_train = X_seq[train_indices], X_tabor[train_indices], Y[train_indices]
    s_seq = StandardScaler().fit(x_train.reshape(-1, F))
    s_tab = StandardScaler().fit(tab_train)
    s_y = StandardScaler().fit(y_train.reshape(-1, 1))
    joblib.dump(s_seq, run_dir / "scaler_sequence.pkl")
    joblib.dump(s_tab, run_dir / "scaler_tabor.pkl")
    joblib.dump(s_y, run_dir / "scaler_target.pkl")
    xtr_s, tabtr_s, ytr_s, xva_s, tabva_s, yva_s, xte_s, tabte_s, yte_s = scaled_arrays(
        train_indices, s_seq, s_tab, s_y
    )

    tf.keras.backend.clear_session()
    random.seed(fold_seed)
    np.random.seed(fold_seed)
    tf.keras.utils.set_random_seed(fold_seed)
    model = build_manuscript_m1_concat(T, F)
    model.compile(Adam(learning_rate=LEARNING_RATE), loss="mse", metrics=["mae"])
    lr_history = LearningRateHistory()
    callbacks = [
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=LR_patience,
                          min_lr=MIN_LEARNING_RATE, verbose=1),
        EarlyStopping(monitor="val_loss", patience=stop_patience, restore_best_weights=True),
        lr_history,
    ]
    history = model.fit(
        [xtr_s, tabtr_s], ytr_s,
        validation_data=([xva_s, tabva_s], yva_s),
        epochs=EPOCHS, batch_size=BATCH_SIZE, callbacks=callbacks, verbose=1,
    )
    history_data = {key: [float(v) for v in values] for key, values in history.history.items()}
    history_data["learning_rate"] = lr_history.values
    required = ("loss", "val_loss", "mae", "val_mae", "learning_rate")
    lengths = {len(history_data[key]) for key in required}
    if len(lengths) != 1 or not all(np.isfinite(history_data[key]).all() for key in required):
        raise AssertionError(f"Invalid learning history for {pct:g}%")

    model.save(run_dir / "model.h5")
    json_dump(history_data, run_dir / "history.json")
    test_metrics = evaluate_test_metrics(model, xte_s, tabte_s, yte_s, s_y)
    best_epoch = int(np.argmin(history_data["val_loss"]) + 1)
    metadata = {
        "architecture_id": ARCHITECTURE_ID,
        "fold_id": int(fold_id),
        "fold_seed": int(fold_seed),
        "fraction_pct": pct,
        "n_train_samples": int(len(train_indices)),
        "n_validation_samples": int(len(va)),
        "n_test_samples": int(len(te)),
        "split_seed": 42,
        "training_seed": int(fold_seed),
        "train_indices_sha256": index_hash(train_indices),
        "validation_indices_sha256": index_hash(va),
        "test_indices_sha256": index_hash(te),
        "stopped_epoch": len(history_data["loss"]),
        "best_epoch": best_epoch,
        "best_validation_loss_standardized": float(history_data["val_loss"][best_epoch - 1]),
        **test_metrics,
    }
    json_dump(metadata, run_dir / "metadata.json")
    verify_saved_run(run_dir, metadata)
    return metadata


def aggregate_fold_results(results):
    """Create Figure-5d mean/std rows from verified per-fold metrics."""
    summary = [{
        "fraction_pct": 100.0,
        "source": "paper_m1_concat",
        "n_folds": 1,
        "test_mse_symlog_mean": PAPER_M1_CONCAT_TEST_MSE_SYMLOG,
        "test_mse_symlog_std": 0.0,
    }]
    metric_names = (
        "test_mse_standardized", "test_mae_standardized",
        "test_mse_symlog", "test_mae_symlog",
    )
    for fraction in FRACTIONS_TO_TRAIN:
        pct = float(fraction * 100.0)
        rows = [row for row in results if row["fraction_pct"] == pct]
        if len(rows) != len(FOLD_SEEDS):
            raise AssertionError(f"Expected five folds for {pct:g}%, found {len(rows)}")
        item = {
            "fraction_pct": pct,
            "n_train_samples": rows[0]["n_train_samples"],
            "n_folds": len(rows),
            "fold_ids": [row["fold_id"] for row in rows],
        }
        for metric in metric_names:
            values = np.asarray([row[metric] for row in rows], dtype=float)
            item[f"{metric}_mean"] = float(np.mean(values))
            item[f"{metric}_std"] = float(np.std(values, ddof=1))
        summary.append(item)
    return sorted(summary, key=lambda row: row["fraction_pct"], reverse=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fractions", nargs="*", type=float,
                        help="Percentages to train, e.g. --fractions 75 50 25")
    parser.add_argument("--folds", nargs="*", type=int,
                        help="Fold IDs to run (default: 1 2 3 4 5)")
    parser.add_argument("--verify-only", action="store_true",
                        help="Reload and verify already completed artifact bundles")
    parser.add_argument("--resume", action="store_true",
                        help="Verify and reuse completed fractions instead of retraining them")
    args = parser.parse_args()
    selected_fold_ids = list(range(1, len(FOLD_SEEDS) + 1)) if not args.folds else args.folds
    if any(fold_id < 1 or fold_id > len(FOLD_SEEDS) for fold_id in selected_fold_ids):
        parser.error("Fold IDs must be chosen from 1, 2, 3, 4, 5")
    folds = prepare_splits(FOLD_SEEDS)
    selected = FRACTIONS_TO_TRAIN if not args.fractions else [value / 100.0 for value in args.fractions]
    if any(value not in FRACTIONS_TO_TRAIN for value in selected):
        parser.error("Fractions must be chosen from 75, 50, 25, 12.5, 6.25, 3.125, 1.55125")

    results = []
    failures = []
    json_dump(failures, FAILURES_PATH)
    for fold_id in selected_fold_ids:
        fold_seed = folds[fold_id]["seed"]
        for fraction in selected:
            run_dir = ARTIFACT_ROOT / f"fold_{fold_id}" / fraction_slug(fraction)
            try:
                completed = (run_dir / "metadata.json").exists() and (run_dir / "model.h5").exists()
                if completed:
                    with (run_dir / "metadata.json").open(encoding="utf-8") as handle:
                        saved_metadata = json.load(handle)
                    completed = (
                        saved_metadata.get("architecture_id") == ARCHITECTURE_ID
                        and saved_metadata.get("fold_seed") == fold_seed
                    )
                if args.verify_only or (args.resume and completed):
                    with (run_dir / "metadata.json").open(encoding="utf-8") as handle:
                        metadata = json.load(handle)
                    if not completed:
                        raise ValueError(f"{run_dir} is missing or incompatible")
                    verify_saved_run(run_dir, metadata)
                else:
                    metadata = train_fraction(
                        fraction, folds[fold_id]["subsets"][fraction],
                        run_dir, fold_id, fold_seed,
                    )
                results.append(metadata)
                print(f"[INFO] Completed fold {fold_id}, {fraction * 100:g}%")
            except Exception as exc:
                failure = {
                    "fold_id": int(fold_id),
                    "fold_seed": int(fold_seed),
                    "fraction_pct": float(fraction * 100.0),
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "traceback": traceback.format_exc(),
                }
                failures.append(failure)
                json_dump(failures, FAILURES_PATH)
                print(f"[ERROR] Fold {fold_id}, fraction {fraction * 100:g}% failed: {exc}")
                print(f"[ERROR] Continuing; details saved to {FAILURES_PATH}")
                continue

    complete_matrix = (
        set(selected) == set(FRACTIONS_TO_TRAIN)
        and set(selected_fold_ids) == set(range(1, len(FOLD_SEEDS) + 1))
    )
    if not args.verify_only and complete_matrix and not failures:
        results.sort(key=lambda row: (row["fraction_pct"], -row["fold_id"]), reverse=True)
        json_dump(results, FOLD_METRICS_PATH)
        json_dump(aggregate_fold_results(results), METRICS_PATH)
        print(f"[INFO] Wrote {FOLD_METRICS_PATH}")
        print(f"[INFO] Wrote {METRICS_PATH}")
    elif failures:
        print(f"[WARNING] {len(failures)} fraction(s) failed; consolidated metrics were not overwritten")
    action = "verified" if args.verify_only else "processed"
    print(f"[INFO] Successfully {action} {len(results)} run(s); failures={len(failures)}")


if __name__ == "__main__":
    main()
