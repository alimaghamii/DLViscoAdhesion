"""Central paths for the protected manuscript reference model bundle."""

from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_MODELS_DIR = REPO_ROOT / "results" / "models"
MAIN_MODEL_DIR = RESULTS_MODELS_DIR / "main_model"

REFERENCE_MODEL_PATH = MAIN_MODEL_DIR / "LSTM_unsteady_model0_tabor_concat.h5"
REFERENCE_SCALER_SEQ = MAIN_MODEL_DIR / "scaler_Xseq.pkl"
REFERENCE_SCALER_TAB = MAIN_MODEL_DIR / "scaler_Xtab.pkl"
REFERENCE_SCALER_Y = MAIN_MODEL_DIR / "scaler_y.pkl"

REFERENCE_MODEL_FILES = {
    "model": REFERENCE_MODEL_PATH,
    "scaler_seq": REFERENCE_SCALER_SEQ,
    "scaler_tab": REFERENCE_SCALER_TAB,
    "scaler_y": REFERENCE_SCALER_Y,
}


def tier1d_model_path(model_number, fusion):
    """Return the saved model path, preserving legacy paths for non-reference models."""
    if int(model_number) == 0 and str(fusion) == "concat":
        return str(REFERENCE_MODEL_PATH)
    return str(RESULTS_MODELS_DIR / f"LSTM_unsteady_model{model_number}_tabor_{fusion}.h5")
