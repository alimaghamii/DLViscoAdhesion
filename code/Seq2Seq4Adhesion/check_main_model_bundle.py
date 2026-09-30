"""Lightweight integrity check for the protected main model bundle.

This intentionally avoids TensorFlow/joblib imports so it can run in minimal
environments. A full numerical check still requires the ML runtime.
"""

from pathlib import Path


EXPECTED_FILES = {
    "LSTM_unsteady_model0_tabor_concat.h5": 1_000_000,
    "scaler_Xseq.pkl": 100,
    "scaler_Xtab.pkl": 100,
    "scaler_y.pkl": 100,
}

HDF5_MAGIC = b"\x89HDF\r\n\x1a\n"
MODEL_MARKERS = (b"model_config", b"LSTM", b"TimeDistributed", b"seq_in", b"tabor_in")


def main():
    repo_root = Path(__file__).resolve().parents[2]
    model_dir = repo_root / "results" / "models" / "main_model"

    missing = []
    too_small = []
    for name, min_size in EXPECTED_FILES.items():
        path = model_dir / name
        if not path.is_file():
            missing.append(name)
        elif path.stat().st_size < min_size:
            too_small.append(f"{name} ({path.stat().st_size} bytes)")

    if missing:
        raise SystemExit(f"Missing expected main model files: {', '.join(missing)}")
    if too_small:
        raise SystemExit(f"Unexpectedly small main model files: {', '.join(too_small)}")

    model_path = model_dir / "LSTM_unsteady_model0_tabor_concat.h5"
    data = model_path.read_bytes()
    if not data.startswith(HDF5_MAGIC):
        raise SystemExit(f"{model_path} is not an HDF5/Keras .h5 file")

    absent_markers = [marker.decode("ascii") for marker in MODEL_MARKERS if marker not in data]
    if absent_markers:
        raise SystemExit(f"Main model is missing expected Keras markers: {', '.join(absent_markers)}")

    print("Main model bundle check passed.")
    print(f"Bundle: {model_dir}")
    print(f"Model size: {model_path.stat().st_size} bytes")
    print("Found markers: " + ", ".join(marker.decode("ascii") for marker in MODEL_MARKERS))


if __name__ == "__main__":
    main()
