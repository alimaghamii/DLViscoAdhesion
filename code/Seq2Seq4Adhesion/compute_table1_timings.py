"""
Compute Table 1 BEM and DL inference timings.

The script reads BEM simulation times from MATLAB/Final_samples/*.mat
(`viscoresults.simulationtime`) and measures DL force-trajectory inference for
the 12 Table 1 samples in MATLAB/Seq2Seq_Final_samples. DL timings are measured
after model/scaler loading and warm-up; each sample is predicted 10 times and
the mean time is reported.
"""

from __future__ import annotations

import csv
import time
from pathlib import Path

import joblib
import numpy as np
import scipy.io as sio
import tensorflow as tf
from tensorflow.keras.models import load_model

import plot_canonical_behaviors_v2 as canonical


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
FINAL_SAMPLES_DIR = REPO_ROOT / "MATLAB" / "Final_samples"
OUTPUT_PATH = REPO_ROOT / "results" / "metrics" / "table1_computational_timings.csv"
N_REPEATS = 10


def _mat_struct_fields(obj):
    return getattr(obj, "_fieldnames", []) or []


def _read_sample_id(mat_data):
    sample = mat_data["sample"]
    if "id" not in _mat_struct_fields(sample):
        raise ValueError("MAT file sample struct does not contain an id field.")
    return int(sample.id)


def load_bem_times():
    """Return one BEM timing per Table 1 sample.

    If duplicate MAT files exist for a sample ID, use the newest file. In the
    current dataset these are the refined/final runs for samples 3, 4, and 6.
    """
    if not FINAL_SAMPLES_DIR.is_dir():
        raise FileNotFoundError(f"Missing directory: {FINAL_SAMPLES_DIR}")

    selected = {}
    for path in sorted(FINAL_SAMPLES_DIR.glob("*.mat")):
        mat_data = sio.loadmat(path, squeeze_me=True, struct_as_record=False)
        sample_id = _read_sample_id(mat_data)
        simulation_time = float(mat_data["viscoresults"].simulationtime)
        previous = selected.get(sample_id)
        if previous is None or path.stat().st_mtime > previous["path"].stat().st_mtime:
            selected[sample_id] = {
                "path": path,
                "bem_time_s": simulation_time,
            }

    missing = [sample_id for sample_id in canonical.TABLE1 if sample_id not in selected]
    if missing:
        raise FileNotFoundError(f"Missing BEM MAT files for sample IDs: {missing}")

    return selected


def prepare_scaled_inputs():
    """Load Table 1 slices and prepare scaled model inputs."""
    time_raw, disp_raw, _, tabor_raw = canonical.load_data()
    x_seq, x_tab = canonical.prepare_features(time_raw, disp_raw, tabor_raw)

    scaler_seq = joblib.load(canonical.MODEL_FILES["scaler_seq"])
    scaler_tab = joblib.load(canonical.MODEL_FILES["scaler_tab"])

    n_samples, _, n_features = x_seq.shape
    x_seq_scaled = scaler_seq.transform(x_seq.reshape(-1, n_features)).reshape(x_seq.shape)
    x_tab_scaled = scaler_tab.transform(x_tab)

    return x_seq_scaled.astype(np.float32), x_tab_scaled.astype(np.float32)


def measure_dl_inference_times(x_seq_scaled, x_tab_scaled):
    """Measure mean per-sample model.predict inference time in milliseconds."""
    tf.random.set_seed(canonical.SEED)
    model = load_model(canonical.MODEL_FILES["model"], compile=False)

    # Warm up runtime paths before measuring.
    model.predict([x_seq_scaled, x_tab_scaled], verbose=0)
    for sample_idx in range(x_seq_scaled.shape[0]):
        model.predict(
            [x_seq_scaled[sample_idx:sample_idx + 1], x_tab_scaled[sample_idx:sample_idx + 1]],
            verbose=0,
        )

    timings_ms = []
    for sample_idx in range(x_seq_scaled.shape[0]):
        x_seq_one = x_seq_scaled[sample_idx:sample_idx + 1]
        x_tab_one = x_tab_scaled[sample_idx:sample_idx + 1]
        repeats = []
        for _ in range(N_REPEATS):
            start = time.perf_counter()
            model.predict([x_seq_one, x_tab_one], verbose=0)
            repeats.append((time.perf_counter() - start) * 1000.0)
        timings_ms.append(float(np.mean(repeats)))

    return timings_ms


def write_csv(bem_times, dl_times_ms):
    """Write the Table 1 timing file."""
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "sample",
            "vL",
            "tD",
            "vU",
            "mu",
            "deltaL",
            "bem_time_s",
            "dl_inference_mean_ms",
            "dl_repeats",
            "bem_mat_file",
        ])
        for sample_id in sorted(canonical.TABLE1):
            meta = canonical.TABLE1[sample_id]
            bem = bem_times[sample_id]
            writer.writerow([
                sample_id,
                meta["vL"],
                meta["tD"],
                meta["vU"],
                meta["mu"],
                meta["deltaL"],
                f"{bem['bem_time_s']:.6f}",
                f"{dl_times_ms[sample_id - 1]:.6f}",
                N_REPEATS,
                bem["path"].name,
            ])


def main():
    print("Loading BEM timings from MATLAB/Final_samples...")
    bem_times = load_bem_times()

    print("Preparing scaled Table 1 model inputs...")
    x_seq_scaled, x_tab_scaled = prepare_scaled_inputs()

    print(f"Measuring DL inference: {N_REPEATS} runs per sample...")
    dl_times_ms = measure_dl_inference_times(x_seq_scaled, x_tab_scaled)

    write_csv(bem_times, dl_times_ms)
    print(f"Saved: {OUTPUT_PATH}")

    print("sample,bem_time_s,dl_inference_mean_ms")
    for sample_id in sorted(canonical.TABLE1):
        print(
            f"{sample_id},"
            f"{bem_times[sample_id]['bem_time_s']:.3f},"
            f"{dl_times_ms[sample_id - 1]:.3f}"
        )


if __name__ == "__main__":
    main()
