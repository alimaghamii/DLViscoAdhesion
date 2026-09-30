"""Plot M1-concat predictions for one BEM trajectory at several FMS lengths.

The saved M1-concat model was trained at N=120 and stores a fixed
RepeatVector(120) layer for Tabor concatenation. This script rebuilds the same
network with dynamic Tabor tiling, copies the trained weights, verifies exact
agreement at N=120, and evaluates the same sample at shorter and longer FMS
sequence lengths without retraining.
"""

import os
from pathlib import Path

import joblib
import numpy as np
from scipy.io import loadmat
from scipy.interpolate import interp1d

from paper_figure_style import STYLE, apply_paper_style, figure_size, save_panel, save_paper_figure
from model_artifacts import REFERENCE_MODEL_FILES


os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

SEED = 1337
np.random.seed(SEED)

FMS_SEGMENTS = {
    100: (42, 16, 42),
    120: (50, 20, 50),
    140: (58, 24, 58),
}

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]

SAMPLE_FILE = REPO_ROOT / "MATLAB" / "Final_samples" / "sample_08_int1_300_int2_50_int3_500.mat"
MODEL_FILES = REFERENCE_MODEL_FILES
OUTPUT_FILE = REPO_ROOT / "figures" / "generated" / "m1_concat_sequence_length_sample_08.png"


def sym_log(x, base=10.0):
    """Compute the symmetric logarithm used in the training pipeline."""
    return np.sign(x) * np.log1p(np.abs(x)) / np.log(base)


def inverse_sym_log(y, base=10.0):
    """Invert the symmetric logarithm used in the training pipeline."""
    return np.sign(y) * (np.power(base, np.abs(y)) - 1.0)


def require_files(files_by_name):
    """Raise a clear error if any required file is missing."""
    missing = [f"{name}: {path}" for name, path in files_by_name.items() if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing required file(s):\n  " + "\n  ".join(missing))


def load_sample():
    """Load the native BEM trajectory and metadata for sample (8)."""
    require_files({"sample": SAMPLE_FILE})
    data = loadmat(SAMPLE_FILE, struct_as_record=False, squeeze_me=True)

    inputs = data["inputs"]
    results = data["viscoresults"]

    time = np.asarray(inputs.param.time, dtype=float).ravel()
    disp = np.asarray(results.alphavect, dtype=float).ravel()
    force = np.asarray(results.Wvect, dtype=float).ravel()

    n_valid = min(time.size, disp.size, force.size)
    time = time[:n_valid]
    disp = disp[:n_valid]
    force = force[:n_valid]

    valid = ~(np.isnan(time) | np.isnan(disp) | np.isnan(force))
    if not np.all(valid):
        first_bad = int(np.where(~valid)[0][0])
        time = time[:first_bad]
        disp = disp[:first_bad]
        force = force[:first_bad]

    intervals = tuple(int(v) for v in (inputs.intervals1, inputs.intervals2, inputs.intervals3))
    expected_len = sum(intervals) - 2
    if time.size != expected_len:
        raise ValueError(
            f"{SAMPLE_FILE.name} has {time.size} valid points; expected {expected_len} "
            f"from intervals {intervals}."
        )

    return {
        "time": time,
        "disp": disp,
        "force": force,
        "mu": float(inputs.mu),
        "intervals": intervals,
    }


def spline_resample(x_source, y_source, x_target):
    """Spline-resample one segment, matching the MATLAB interp1 spline step."""
    kind = "cubic" if x_source.size >= 4 else "linear"
    interpolator = interp1d(
        x_source,
        y_source,
        kind=kind,
        bounds_error=False,
        fill_value="extrapolate",
        assume_sorted=True,
    )
    return np.asarray(interpolator(x_target), dtype=np.float32)


def resample_fms(sample, segments):
    """Apply the same three-phase FMS resampling logic used by MATLAB export."""
    n_load, n_dwell, n_unload = segments
    i_load, i_dwell, i_unload = sample["intervals"]
    n_source = sample["time"].size

    source_x = np.arange(1, n_source + 1, dtype=float)
    segment_specs = [
        (0, i_load, np.linspace(1, i_load, n_load)),
        (i_load, i_load + i_dwell - 1, np.linspace(i_load + 1, i_load + i_dwell - 1, n_dwell)),
        (
            i_load + i_dwell - 1,
            sum(sample["intervals"]) - 2,
            np.linspace(i_load + i_dwell, sum(sample["intervals"]) - 2, n_unload),
        ),
    ]

    resampled = {}
    for key in ("time", "disp", "force"):
        pieces = []
        values = sample[key]
        for start, stop, target in segment_specs:
            pieces.append(spline_resample(source_x[start:stop], values[start:stop], target))
        resampled[key] = np.concatenate(pieces).astype(np.float32)

    resampled["mu"] = sample["mu"]
    return resampled


def causal_velocity(time_lin, disp_lin):
    """Compute causal velocity using the same differencing convention as training."""
    n_samples, n_steps = disp_lin.shape
    velocity = np.zeros_like(disp_lin, dtype=np.float32)

    for i in range(n_samples):
        dt = np.diff(time_lin[i])
        dt = np.where(dt == 0, 1e-9, dt)
        dx = np.diff(disp_lin[i])

        vi = np.zeros(n_steps, dtype=np.float32)
        if n_steps > 1:
            vi[1:] = dx / dt
            vi[0] = vi[1]
        velocity[i] = vi

    return velocity


def edge_from_v(velocity, k=1.0):
    """Compute the velocity-change edge indicator used by Config D."""
    n_samples, n_steps = velocity.shape
    edge = np.zeros_like(velocity, dtype=np.float32)

    for i in range(n_samples):
        dv = np.diff(velocity[i])
        scale = np.std(dv) if dv.size else 0.0
        if scale == 0:
            continue
        edge[i, 1:] = (np.abs(dv) > k * scale).astype(np.float32)
        if n_steps > 1:
            edge[i, 0] = edge[i, 1]

    return edge


def prepare_features(resampled):
    """Prepare sequence and Tabor inputs for one resampled trajectory."""
    time_raw = resampled["time"][np.newaxis, :]
    disp_raw = resampled["disp"][np.newaxis, :]
    mu_raw = np.full_like(time_raw, resampled["mu"], dtype=np.float32)

    time_scl = sym_log(sym_log(time_raw))
    disp_scl = sym_log(disp_raw)
    tabor_scl = sym_log(mu_raw)

    velocity = causal_velocity(time_raw, disp_raw)
    edge = edge_from_v(velocity, k=1.0)

    x_seq = np.stack([time_scl, disp_scl, velocity, edge], axis=-1).astype(np.float32)
    x_tab = tabor_scl.mean(axis=1, keepdims=True).astype(np.float32)
    return x_seq, x_tab


def build_flexible_m1_concat(reference_model):
    """Rebuild M1-concat with dynamic sequence length and copy trained weights."""
    import tensorflow as tf
    from tensorflow.keras.layers import Concatenate, Dense, Dropout, Input, LSTM, Lambda, TimeDistributed
    from tensorflow.keras.models import Model

    seq_in = Input(shape=(None, 4), name="seq_in")
    tabor_in = Input(shape=(1,), name="tabor_in")

    tabor_seq = Lambda(
        lambda tensors: tf.tile(
            tf.expand_dims(tensors[0], axis=1),
            [1, tf.shape(tensors[1])[1], 1],
        ),
        name="repeat_like_sequence",
    )([tabor_in, seq_in])

    x = Concatenate(axis=-1, name="concatenate")([seq_in, tabor_seq])
    x = LSTM(256, return_sequences=True, activation="tanh", name="lstm")(x)
    x = Dropout(0.05, name="dropout")(x, training=False)
    x = LSTM(128, return_sequences=True, activation="tanh", name="lstm_1")(x)
    x = Dropout(0.05, name="dropout_1")(x, training=False)
    x = TimeDistributed(Dense(64, activation="relu"), name="time_distributed")(x)
    x = Dropout(0.05, name="dropout_2")(x, training=False)
    y = TimeDistributed(Dense(1, activation="linear"), name="time_distributed_1")(x)

    flexible_model = Model(inputs=[seq_in, tabor_in], outputs=y)
    for layer_name in ("lstm", "lstm_1", "time_distributed", "time_distributed_1"):
        flexible_model.get_layer(layer_name).set_weights(reference_model.get_layer(layer_name).get_weights())

    return flexible_model


def load_models_and_scalers():
    """Load the saved N=120 model, flexible clone, and preprocessing scalers."""
    require_files(MODEL_FILES)

    import tensorflow as tf
    from tensorflow.keras.models import load_model

    tf.random.set_seed(SEED)
    try:
        tf.config.experimental.enable_op_determinism()
    except Exception:
        pass

    reference_model = load_model(MODEL_FILES["model"], compile=False)
    flexible_model = build_flexible_m1_concat(reference_model)
    scalers = {
        "seq": joblib.load(MODEL_FILES["scaler_seq"]),
        "tab": joblib.load(MODEL_FILES["scaler_tab"]),
        "y": joblib.load(MODEL_FILES["scaler_y"]),
    }
    return reference_model, flexible_model, scalers


def scale_inputs(x_seq, x_tab, scalers):
    """Apply stored sklearn scalers to sequence and Tabor inputs."""
    _, n_steps, n_features = x_seq.shape
    x_seq_scaled = scalers["seq"].transform(x_seq.reshape(-1, n_features)).reshape(1, n_steps, n_features)
    x_tab_scaled = scalers["tab"].transform(x_tab)
    return x_seq_scaled.astype(np.float32), x_tab_scaled.astype(np.float32)


def predict_force(model, x_seq, x_tab, scalers):
    """Predict force in physical units from scaled model output."""
    x_seq_scaled, x_tab_scaled = scale_inputs(x_seq, x_tab, scalers)
    # ``predict`` caches a fixed input signature after the first call in
    # recent Keras versions, which collapses subsequent dynamic FMS lengths.
    # Direct inference preserves the requested sequence dimension.
    y_pred_scaled = model([x_seq_scaled, x_tab_scaled], training=False).numpy()
    y_pred_sym = scalers["y"].inverse_transform(y_pred_scaled.reshape(-1, 1)).reshape(1, -1)
    return inverse_sym_log(y_pred_sym)[0]


def verify_n120_equivalence(sample, reference_model, flexible_model, scalers):
    """Confirm the flexible clone reproduces the saved graph at N=120."""
    resampled = resample_fms(sample, FMS_SEGMENTS[120])
    x_seq, x_tab = prepare_features(resampled)
    x_seq_scaled, x_tab_scaled = scale_inputs(x_seq, x_tab, scalers)

    ref = reference_model.predict([x_seq_scaled, x_tab_scaled], verbose=0)
    flex = flexible_model.predict([x_seq_scaled, x_tab_scaled], verbose=0)
    return float(np.max(np.abs(ref - flex)))


def plot_results(sample, predictions):
    """Create the appendix figure."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    apply_paper_style(plt)

    colors = {
        100: "#FF7F0E",
        120: "#D62728",
        140: "#17BECF",
    }
    markers = {100: "v", 120: "o", 140: "P"}
    marker_sizes = {100: 3.8, 120: 3.5, 140: 3.2}

    fig, ax = plt.subplots(figsize=figure_size("0.5x0.5"))
    ax.plot(
        sample["disp"],
        sample["force"],
        color="black",
        lw=1.6,
        alpha=0.92,
        label="BEM",
        zorder=1,
    )

    for n_steps in sorted(predictions):
        pred = predictions[n_steps]
        ax.plot(
            pred["disp"],
            pred["force"],
            linestyle="none",
            marker=markers[n_steps],
            markersize=marker_sizes[n_steps],
            markeredgewidth=0.0,
            color=colors[n_steps],
            alpha=0.82,
            label=rf"M1-concat, $N={n_steps}$",
            zorder=2,
        )

    ax.set_xlabel(r"$\widehat{\delta}$", fontsize=STYLE["axis_label"])
    ax.set_ylabel(r"$\widehat{P}$", fontsize=STYLE["axis_label"])
    ax.set_xlim(-0.8, 10.7)
    ax.tick_params(axis="both", labelsize=STYLE["tick"])
    ax.legend(fontsize=STYLE["legend"], frameon=False, loc="lower left")
    fig.subplots_adjust(left=0.18, right=0.97, bottom=0.17, top=0.97)

    save_paper_figure(fig, OUTPUT_FILE, dpi=300)
    save_panel(fig, OUTPUT_FILE.with_name("figure_B8.png"), "figure_B8")
    plt.close(fig)
    return OUTPUT_FILE


def main():
    print("Loading sample (8) BEM trajectory...")
    sample = load_sample()
    print(
        f"Loaded {sample['time'].size} native BEM points, "
        f"intervals={sample['intervals']}, mu={sample['mu']}."
    )

    print("Loading trained M1-concat model and flexible clone...")
    reference_model, flexible_model, scalers = load_models_and_scalers()

    max_diff = verify_n120_equivalence(sample, reference_model, flexible_model, scalers)
    print(f"N=120 saved-model/flexible-model max absolute scaled-output difference: {max_diff:.3e}")
    if max_diff > 1e-6:
        raise RuntimeError("Flexible model does not reproduce the saved N=120 model closely enough.")

    predictions = {}
    for n_steps, segments in sorted(FMS_SEGMENTS.items()):
        print(f"Predicting sample (8) with N={n_steps}, segments={segments}...")
        resampled = resample_fms(sample, segments)
        x_seq, x_tab = prepare_features(resampled)
        force_pred = predict_force(flexible_model, x_seq, x_tab, scalers)
        predictions[n_steps] = {
            "disp": resampled["disp"],
            "force": force_pred,
        }

    output = plot_results(sample, predictions)
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
