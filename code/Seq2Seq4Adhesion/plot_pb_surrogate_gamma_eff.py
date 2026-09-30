"""Compare M1-concat derived Gamma_eff with the archived JMPS SLS reference.

The comparison is restricted to relaxed, high-Tabor protocols where the
JMPS Persson-Brener/BEM comparison is meaningful.
The sequence surrogate predicts the full force history; its scalar comparison
quantity is therefore extracted from the unloading pull-off force as
Gamma_eff_DL = P_po_DL / 1.5.
"""

from __future__ import annotations

import csv
import math
import os
import random
from dataclasses import dataclass
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

try:
    import mpmath as mp
except ImportError:  # Exact SLS PB does not require the optional MPL dependency.
    mp = None

from model_artifacts import REFERENCE_MODEL_FILES


os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

SEED = 1337
random.seed(SEED)
np.random.seed(SEED)

NP_SEG1, NP_SEG2, NP_SEG3 = 50, 20, 50
N_STEPS = NP_SEG1 + NP_SEG2 + NP_SEG3
N_UNLOAD = NP_SEG3
N_EXPECTED_FAMILIES = 36
N_RU = 20

MUS = (3.0, 3.2)
DELTA_L_VALUES = (60.0, 80.0)
DWELL_VALUES = (1.0, 2.0, 3.0)
V_LOAD_VALUES = (0.1, 0.3728, 1.3895)
HIGH_V_LOAD_VALUES = (
    1.3895,
    2.5809,
    4.4367,
    7.6270,
    13.1113,
    22.5393,
    38.7468,
    66.6085,
    114.5048,
    196.8419,
)
RU_VALUES = np.logspace(-1.0, 3.0, N_RU)

PB_K = 0.10
PB_C1 = 2.887
# JMPS Fig. 7 uses r_hat_PB = r*tau_0/l_0.  For its numerical
# calibration l_0/h_0 is 4.2519112778143855, so the present SLS rate
# v_hat_U = v_U*tau_r/h_0 (tau_r=tau_0) maps as r_hat_PB=v_hat_U/(l_0/h_0).
PB_C2 = 4.2519112778143855
PULL_OFF_TO_GAMMA = 1.5

TRAINING_BOUNDS = {
    "mu": (0.2, 3.2),
    "delta_l": (2.0, 100.0),
    "dwell": (1.0e-3, 3.0),
    "v_load": (1.0e-1, 1.0e3),
    "v_unload": (1.0e-1, 1.0e3),
}

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
MODEL_FILES = REFERENCE_MODEL_FILES
JMPS_SLS_REFERENCE_PATH = (
    REPO_ROOT
    / "references"
    / "jmps_zenodo_13358696"
    / "jmps_fig6_fig7_sls.csv"
)
FIGURE_PATH = REPO_ROOT / "figures" / "generated" / "pb_surrogate_gamma_eff.png"
RANKING_PATH = REPO_ROOT / "results" / "metrics" / "pb_surrogate_gamma_eff_ranking.csv"
BALANCED_FIGURE_PATH = REPO_ROOT / "figures" / "generated" / "pb_surrogate_gamma_eff_balanced.png"
BALANCED_RANKING_PATH = REPO_ROOT / "results" / "metrics" / "pb_surrogate_gamma_eff_balanced_ranking.csv"
HIGH_VLOAD_FIGURE_PATH = REPO_ROOT / "figures" / "generated" / "pb_surrogate_gamma_eff_high_vload_top10.png"
HIGH_VLOAD_RANKING_PATH = REPO_ROOT / "results" / "metrics" / "pb_surrogate_gamma_eff_high_vload_ranking.csv"


@dataclass(frozen=True)
class ProtocolFamily:
    mu: float
    delta_l: float
    dwell: float
    v_load: float


def sym_log(x, base=10.0):
    return np.sign(x) * np.log1p(np.abs(x)) / np.log(base)


def inverse_sym_log(y, base=10.0):
    return np.sign(y) * (np.power(base, np.abs(y)) - 1.0)


def require_files(files_by_name):
    missing = [f"{name}: {path}" for name, path in files_by_name.items() if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing required file(s):\n  " + "\n  ".join(missing))


def _gamma_product(b_list):
    if mp is None:
        raise ImportError("mpmath is required only for the modified-power-law PB solver.")
    product = 1
    for b_value in b_list:
        product *= mp.gamma(b_value)
    return product


def hyper_reg(a_list, b_list, z):
    return mp.hyper(a_list, b_list, z) / _gamma_product(b_list)


def pb_integral_value(n, nu, gamma):
    pre = (2 ** (-3 - 2 * n)) * (math.pi ** (-1.5 - n)) / ((n - 1) * nu)
    z = -((gamma / (4 * math.pi * nu)) ** 2)

    hyper1 = mp.hyper([-0.5], [0.5 - n / 2, 1 - n / 2], z)
    term1 = -(4 ** (1 + n)) * (math.pi ** (0.5 + n)) * (
        gamma - 2 * (n - 1) * math.pi * nu * hyper1
    )

    hyper2 = hyper_reg([(n - 1) / 2], [0.5, (2 + n) / 2], z)
    hyper3 = hyper_reg([n / 2], [1.5, (3 + n) / 2], z)

    term2 = (
        2
        * math.pi
        * (gamma / nu) ** n
        * (
            4 * math.pi * nu * mp.gamma(1 - n / 2) * hyper2
            + gamma * mp.gamma(1.5 - n / 2) * hyper3
        )
    )

    return pre * (term1 + term2)


def gamma_eff_pb(n, k, nu, tol=1e-10, max_iter=200):
    """PB effective surface energy for the modified-power-law spectrum."""
    if mp is None:
        raise ImportError("mpmath is required for the modified-power-law PB solver.")
    gamma = 1.0
    for _ in range(max_iter):
        integral_value = pb_integral_value(n, nu, gamma)
        gamma_next = 1.0 / (1.0 - (1.0 - k) * integral_value)
        if abs(gamma_next - gamma) < tol:
            return float(gamma_next)
        gamma = gamma_next
    raise RuntimeError(f"PB fixed-point convergence failed at nu={nu:g}")


def gamma_eff_pb_sls(k, nu, tol=1e-10, max_iter=200):
    """PB effective surface energy for an exact Standard Linear Solid.

    The SLS creep compliance has one retardation time, so its normalized
    retardation spectrum is a Dirac peak.  The PB spectrum integral therefore
    reduces to

        I = sqrt(1 + x**2) - x,
        x = Gamma_eff / (2*pi*nu).

    The reciprocal form below avoids cancellation when ``x`` is large.
    ``nu`` is the PB crack speed v_c*tau_r/l0, with ``tau_r`` the SLS
    retardation time used in the creep compliance.
    """
    if not 0.0 < k <= 1.0:
        raise ValueError(f"Expected 0 < k <= 1, got {k!r}.")
    if nu < 0.0:
        raise ValueError(f"Expected nu >= 0, got {nu!r}.")
    if nu == 0.0 or k == 1.0:
        return 1.0

    gamma = 1.0
    for _ in range(max_iter):
        x = gamma / (2.0 * math.pi * nu)
        integral_value = 1.0 / (math.hypot(1.0, x) + x)
        gamma_next = 1.0 / (1.0 - (1.0 - k) * integral_value)
        if abs(gamma_next - gamma) < tol * max(1.0, gamma_next):
            return float(gamma_next)
        gamma = gamma_next
    raise RuntimeError(f"PB-SLS fixed-point convergence failed at nu={nu:g}")


def ru_to_pb_nu(r_u):
    """Convert Fig. 5 unloading rate to crack speed with JMPS Eq. (Vvsr)."""
    return PB_C1 * ((np.asarray(r_u, dtype=float) / PB_C2) ** 1.171)


def load_jmps_sls_reference(path=JMPS_SLS_REFERENCE_PATH):
    """Load the SLS points paired across archived JMPS Figs. 6 and 7."""
    if not path.is_file():
        raise FileNotFoundError(f"Missing extracted JMPS SLS data: {path}")
    data = np.genfromtxt(path, delimiter=",", names=True, dtype=float)
    required = {"fig6_gamma_eff", "figure5_unloading_rate"}
    missing = required.difference(data.dtype.names or ())
    if missing:
        raise ValueError(f"JMPS SLS CSV is missing columns: {sorted(missing)}")
    v_unload = np.atleast_1d(data["figure5_unloading_rate"]).astype(float)
    gamma_eff = np.atleast_1d(data["fig6_gamma_eff"]).astype(float)
    if v_unload.size != 19 or gamma_eff.size != 19:
        raise ValueError("Expected the 19 SLS points deposited for JMPS Figs. 6/7")
    if np.any(v_unload <= 0.0) or np.any(gamma_eff <= 0.0):
        raise ValueError("JMPS SLS rates and effective energies must be positive")
    if np.any(np.diff(v_unload) <= 0.0):
        raise ValueError("JMPS SLS unloading rates must be strictly increasing")
    return v_unload, gamma_eff


def load_jmps_sls_crack_speed_reference(path=JMPS_SLS_REFERENCE_PATH):
    """Load the archived JMPS Fig. 6 SLS points in crack-speed space."""
    if not path.is_file():
        raise FileNotFoundError(f"Missing extracted JMPS SLS data: {path}")
    data = np.genfromtxt(path, delimiter=",", names=True, dtype=float)
    required = {"fig6_crack_speed", "fig6_gamma_eff"}
    missing = required.difference(data.dtype.names or ())
    if missing:
        raise ValueError(f"JMPS SLS CSV is missing columns: {sorted(missing)}")
    crack_speed = np.atleast_1d(data["fig6_crack_speed"]).astype(float)
    gamma_eff = np.atleast_1d(data["fig6_gamma_eff"]).astype(float)
    if crack_speed.size != 19 or gamma_eff.size != 19:
        raise ValueError("Expected the 19 SLS points deposited for JMPS Fig. 6")
    if np.any(crack_speed <= 0.0) or np.any(gamma_eff <= 0.0):
        raise ValueError("JMPS SLS crack speeds and effective energies must be positive")
    if np.any(np.diff(crack_speed) <= 0.0):
        raise ValueError("JMPS SLS crack speeds must be strictly increasing")
    return crack_speed, gamma_eff


def load_jmps_sls_inset_pairs(path=JMPS_SLS_REFERENCE_PATH):
    """Load paired Fig. 5-convention rates and Fig. 7-inset crack speeds."""
    if not path.is_file():
        raise FileNotFoundError(f"Missing extracted JMPS SLS data: {path}")
    data = np.genfromtxt(path, delimiter=",", names=True, dtype=float)
    required = {
        "fig7_pb_unloading_rate",
        "fig7_crack_speed",
        "figure5_unloading_rate",
    }
    missing = required.difference(data.dtype.names or ())
    if missing:
        raise ValueError(f"JMPS SLS CSV is missing columns: {sorted(missing)}")
    pb_rate = np.atleast_1d(data["fig7_pb_unloading_rate"]).astype(float)
    v_unload = np.atleast_1d(data["figure5_unloading_rate"]).astype(float)
    crack_speed = np.atleast_1d(data["fig7_crack_speed"]).astype(float)
    if not (pb_rate.size == v_unload.size == crack_speed.size == 19):
        raise ValueError("Expected the 19 SLS pairs deposited for the JMPS Fig. 7 inset")
    if not np.allclose(v_unload, PB_C2 * pb_rate, rtol=2.0e-15, atol=0.0):
        raise ValueError("JMPS Fig. 7 to Fig. 5 unloading-rate conversion is inconsistent")
    if np.any(np.diff(v_unload) <= 0.0) or np.any(np.diff(crack_speed) <= 0.0):
        raise ValueError("JMPS inset unloading rates and crack speeds must be increasing")
    return v_unload, crack_speed


def gamma_eff_jmps_sls(v_unload):
    """Log-interpolate the archived JMPS SLS reference on the Fig. 5 axis."""
    requested = np.asarray(v_unload, dtype=float)
    reference_rate, reference_gamma = load_jmps_sls_reference()
    lower_limit = reference_rate[0] * (1.0 - 1.0e-12)
    upper_limit = reference_rate[-1] * (1.0 + 1.0e-12)
    if np.any(requested < lower_limit) or np.any(requested > upper_limit):
        raise ValueError(
            "Requested unloading rate lies outside the archived JMPS SLS range "
            f"[{reference_rate[0]:g}, {reference_rate[-1]:g}]"
        )
    requested = np.clip(requested, reference_rate[0], reference_rate[-1])
    interpolated = np.interp(
        np.log10(requested),
        np.log10(reference_rate),
        np.log10(reference_gamma),
    )
    return np.power(10.0, interpolated)


def candidate_families(v_load_values=V_LOAD_VALUES):
    return [
        ProtocolFamily(mu=mu, delta_l=delta_l, dwell=dwell, v_load=v_load)
        for mu in MUS
        for delta_l in DELTA_L_VALUES
        for dwell in DWELL_VALUES
        for v_load in v_load_values
    ]


def validate_family_bounds(family, r_u, allow_mu_extrapolation=False):
    checks = {
        "mu": family.mu,
        "delta_l": family.delta_l,
        "dwell": family.dwell,
        "v_load": family.v_load,
        "v_unload": r_u,
    }
    for name, value in checks.items():
        lo, hi = TRAINING_BOUNDS[name]
        values = np.asarray(value, dtype=float)
        if name == "mu" and allow_mu_extrapolation:
            continue
        if np.any(values < lo) or np.any(values > hi):
            raise ValueError(f"{name}={value} is outside trained range [{lo}, {hi}].")


def build_protocol_arrays(
    v_load_values=V_LOAD_VALUES,
    expected_families=N_EXPECTED_FAMILIES,
    r_u_values=None,
    families=None,
    allow_mu_extrapolation=False,
):
    if families is None:
        families = candidate_families(v_load_values)
    else:
        families = list(families)
    rates = RU_VALUES if r_u_values is None else np.asarray(r_u_values, dtype=float)
    if rates.ndim != 1 or rates.size == 0 or np.any(np.diff(rates) <= 0.0):
        raise ValueError("Unloading rates must be a nonempty, strictly increasing vector.")
    if expected_families is not None and len(families) != expected_families:
        raise AssertionError(f"Expected {expected_families} families, got {len(families)}.")

    time_rows = []
    disp_rows = []
    tabor_rows = []
    metadata = []

    for family_id, family in enumerate(families, start=1):
        validate_family_bounds(
            family,
            rates,
            allow_mu_extrapolation=allow_mu_extrapolation,
        )
        alpha_0 = -family.mu * math.pi ** (2.0 / 3.0)
        loading_time = (family.delta_l - alpha_0) / family.v_load

        for ru_index, r_u in enumerate(rates, start=1):
            unloading_time = (family.delta_l - alpha_0) / r_u
            t_load_end = loading_time
            t_dwell_end = t_load_end + family.dwell
            t_unload_end = t_dwell_end + unloading_time

            time_load = np.linspace(0.0, t_load_end, NP_SEG1)
            time_dwell = np.linspace(t_load_end, t_dwell_end, NP_SEG2 + 1)[1:]
            time_unload = np.linspace(t_dwell_end, t_unload_end, NP_SEG3 + 1)[1:]
            time_row = np.concatenate([time_load, time_dwell, time_unload])

            disp_load = np.linspace(alpha_0, family.delta_l, NP_SEG1)
            disp_dwell = np.full(NP_SEG2, family.delta_l)
            disp_unload = np.linspace(family.delta_l, alpha_0, NP_SEG3 + 1)[1:]
            disp_row = np.concatenate([disp_load, disp_dwell, disp_unload])

            if time_row.shape != (N_STEPS,) or disp_row.shape != (N_STEPS,):
                raise AssertionError("Generated protocol does not have 120 FMS points.")

            time_rows.append(time_row)
            disp_rows.append(disp_row)
            tabor_rows.append(np.full(N_STEPS, family.mu))
            metadata.append(
                {
                    "family_id": family_id,
                    "ru_index": ru_index,
                    "mu": family.mu,
                    "delta_l": family.delta_l,
                    "dwell": family.dwell,
                    "v_load": family.v_load,
                    "v_unload": float(r_u),
                }
            )

    return (
        np.asarray(time_rows, dtype=np.float32),
        np.asarray(disp_rows, dtype=np.float32),
        np.asarray(tabor_rows, dtype=np.float32),
        metadata,
        families,
    )


def causal_velocity(time_lin, disp_lin):
    n_samples, n_steps = disp_lin.shape
    velocity = np.zeros_like(disp_lin, dtype=np.float32)
    for i in range(n_samples):
        dt = np.diff(time_lin[i])
        dt = np.where(dt == 0.0, 1e-9, dt)
        dx = np.diff(disp_lin[i])
        vi = np.zeros(n_steps, dtype=np.float32)
        if n_steps > 1:
            vi[1:] = dx / dt
            vi[0] = vi[1]
        velocity[i] = vi
    return velocity


def edge_from_v(velocity, k=1.0):
    n_samples, n_steps = velocity.shape
    edge = np.zeros_like(velocity, dtype=np.float32)
    for i in range(n_samples):
        dv = np.diff(velocity[i])
        scale = np.std(dv) if dv.size else 0.0
        if scale == 0.0:
            continue
        edge[i, 1:] = (np.abs(dv) > k * scale).astype(np.float32)
        if n_steps > 1:
            edge[i, 0] = edge[i, 1]
    return edge


def prepare_features(time_raw, disp_raw, tabor_raw):
    time_scl = sym_log(sym_log(time_raw))
    disp_scl = sym_log(disp_raw)
    tabor_scl = sym_log(tabor_raw)

    velocity = causal_velocity(time_raw, disp_raw)
    edge = edge_from_v(velocity, k=1.0)

    x_seq = np.stack([time_scl, disp_scl, velocity, edge], axis=-1).astype(np.float32)
    x_tab = tabor_scl.mean(axis=1, keepdims=True).astype(np.float32)
    return x_seq, x_tab


def predict_force(x_seq, x_tab):
    require_files(MODEL_FILES)

    import tensorflow as tf
    from tensorflow.keras.models import load_model

    tf.random.set_seed(SEED)
    try:
        tf.config.experimental.enable_op_determinism()
    except Exception:
        pass

    model = load_model(MODEL_FILES["model"], compile=False)
    scaler_seq = joblib.load(MODEL_FILES["scaler_seq"])
    scaler_tab = joblib.load(MODEL_FILES["scaler_tab"])
    scaler_y = joblib.load(MODEL_FILES["scaler_y"])

    n_samples, n_steps, n_features = x_seq.shape
    x_seq_scaled = scaler_seq.transform(x_seq.reshape(-1, n_features)).reshape(x_seq.shape)
    x_tab_scaled = scaler_tab.transform(x_tab)

    y_pred_scaled = model.predict(
        [x_seq_scaled.astype(np.float32), x_tab_scaled.astype(np.float32)],
        verbose=0,
    )
    y_pred_sym = scaler_y.inverse_transform(y_pred_scaled.reshape(-1, 1)).reshape(n_samples, n_steps)
    return inverse_sym_log(y_pred_sym)


def compute_ranking(metadata, gamma_dl, gamma_pb):
    ranking = []
    for family_id in sorted({row["family_id"] for row in metadata}):
        family_rows = [i for i, row in enumerate(metadata) if row["family_id"] == family_id]
        gamma_family = gamma_dl[family_rows]
        valid = np.isfinite(gamma_family) & (gamma_family > 0.0)
        valid_count = int(np.count_nonzero(valid))

        family_meta = metadata[family_rows[0]]
        if valid_count == N_RU:
            rmse_log10 = float(
                np.sqrt(np.mean((np.log10(gamma_family) - np.log10(gamma_pb)) ** 2))
            )
        else:
            rmse_log10 = float("inf")

        ranking.append(
            {
                "family_id": family_id,
                "mu": family_meta["mu"],
                "delta_l": family_meta["delta_l"],
                "dwell": family_meta["dwell"],
                "v_load": family_meta["v_load"],
                "valid_count": valid_count,
                "rmse_log10": rmse_log10,
                "gamma_eff_dl_min": float(np.nanmin(gamma_family)) if gamma_family.size else float("nan"),
                "gamma_eff_dl_max": float(np.nanmax(gamma_family)) if gamma_family.size else float("nan"),
            }
        )

    ranking.sort(key=lambda row: row["rmse_log10"])
    valid_rank = 0
    for row in ranking:
        if np.isfinite(row["rmse_log10"]):
            valid_rank += 1
            row["rank"] = valid_rank
            row["selected_top10"] = valid_rank <= 10
        else:
            row["rank"] = ""
            row["selected_top10"] = False

    if valid_rank < 10:
        raise RuntimeError(f"Only {valid_rank} protocol families have 20 valid positive Gamma_eff values.")

    return ranking


def write_ranking_csv(ranking):
    RANKING_PATH.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "rank",
        "selected_top10",
        "family_id",
        "mu",
        "delta_l",
        "dwell",
        "v_load",
        "valid_count",
        "rmse_log10",
        "gamma_eff_dl_min",
        "gamma_eff_dl_max",
    ]
    with RANKING_PATH.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(ranking)


def band_slices():
    """Return low/mid/high contiguous bands with near-equal r_u counts."""
    split_indices = np.array_split(np.arange(N_RU), 3)
    return {
        "low": split_indices[0],
        "mid": split_indices[1],
        "high": split_indices[2],
    }


def compute_balanced_ranking(metadata, gamma_dl, gamma_pb):
    bands = band_slices()
    ranking = []
    for family_id in sorted({row["family_id"] for row in metadata}):
        family_rows = [i for i, row in enumerate(metadata) if row["family_id"] == family_id]
        gamma_family = gamma_dl[family_rows]
        valid = np.isfinite(gamma_family) & (gamma_family > 0.0)
        valid_count = int(np.count_nonzero(valid))
        family_meta = metadata[family_rows[0]]

        row = {
            "family_id": family_id,
            "mu": family_meta["mu"],
            "delta_l": family_meta["delta_l"],
            "dwell": family_meta["dwell"],
            "v_load": family_meta["v_load"],
            "valid_count": valid_count,
            "gamma_eff_dl_min": float(np.nanmin(gamma_family)) if gamma_family.size else float("nan"),
            "gamma_eff_dl_max": float(np.nanmax(gamma_family)) if gamma_family.size else float("nan"),
        }

        if valid_count == N_RU:
            log_error = np.log10(gamma_family) - np.log10(gamma_pb)
            row["rmse_log10"] = float(np.sqrt(np.mean(log_error**2)))
            for band_name, indices in bands.items():
                row[f"rmse_log10_{band_name}"] = float(np.sqrt(np.mean(log_error[indices] ** 2)))
            row["balanced_score"] = max(
                row["rmse_log10_low"],
                row["rmse_log10_mid"],
                row["rmse_log10_high"],
            )
        else:
            row["rmse_log10"] = float("inf")
            row["rmse_log10_low"] = float("inf")
            row["rmse_log10_mid"] = float("inf")
            row["rmse_log10_high"] = float("inf")
            row["balanced_score"] = float("inf")

        ranking.append(row)

    ranking.sort(key=lambda row: (row["balanced_score"], row["rmse_log10"]))
    valid_rank = 0
    for row in ranking:
        if np.isfinite(row["balanced_score"]):
            valid_rank += 1
            row["balanced_rank"] = valid_rank
            row["selected_balanced_top10"] = valid_rank <= 10
        else:
            row["balanced_rank"] = ""
            row["selected_balanced_top10"] = False

    if valid_rank < 10:
        raise RuntimeError(f"Only {valid_rank} protocol families have balanced valid Gamma_eff values.")

    return ranking


def write_balanced_ranking_csv(ranking, output_path=BALANCED_RANKING_PATH):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "balanced_rank",
        "selected_balanced_top10",
        "family_id",
        "mu",
        "delta_l",
        "dwell",
        "v_load",
        "valid_count",
        "balanced_score",
        "rmse_log10",
        "rmse_log10_low",
        "rmse_log10_mid",
        "rmse_log10_high",
        "gamma_eff_dl_min",
        "gamma_eff_dl_max",
    ]
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(ranking)


def plot_results(metadata, gamma_dl, gamma_pb, ranking):
    FIGURE_PATH.parent.mkdir(parents=True, exist_ok=True)

    selected = [row for row in ranking if row["selected_top10"]]
    colors = plt.get_cmap("viridis")(np.linspace(0.08, 0.92, len(selected)))

    plt.rcParams.update(
        {
            "font.family": "serif",
            "mathtext.fontset": "dejavuserif",
            "axes.labelsize": 15,
            "xtick.labelsize": 12,
            "ytick.labelsize": 12,
            "legend.fontsize": 7.5,
        }
    )

    fig, ax = plt.subplots(figsize=(7.2, 4.9))
    ax.loglog(
        RU_VALUES,
        gamma_pb,
        color="black",
        linewidth=2.5,
        label="JMPS SLS reference",
    )

    for color, row in zip(colors, selected):
        family_rows = [i for i, meta in enumerate(metadata) if meta["family_id"] == row["family_id"]]
        gamma_family = gamma_dl[family_rows]
        label = (
            rf"#{row['rank']}: $\mu={row['mu']:.1f}$, "
            rf"$\widehat{{\delta}}_l={row['delta_l']:.0f}$, "
            rf"$\widehat{{t}}_D={row['dwell']:.0f}$, "
            rf"$\widehat{{v}}_L={row['v_load']:.4g}$"
        )
        ax.loglog(
            RU_VALUES,
            gamma_family,
            marker="o",
            markersize=3.0,
            linewidth=1.2,
            color=color,
            alpha=0.86,
            label=label,
        )

    ax.set_xlabel(r"Unloading rate $r_u$")
    ax.set_ylabel(r"$\widehat{\Gamma}_{\mathrm{eff}}$")
    ax.grid(True, which="both", linestyle=":", linewidth=0.55, alpha=0.55)
    ax.set_xlim(float(RU_VALUES[0]), float(RU_VALUES[-1]))
    y_values = np.concatenate([gamma_pb, gamma_dl[np.isfinite(gamma_dl) & (gamma_dl > 0.0)]])
    ax.set_ylim(float(np.nanmin(y_values)) * 0.8, float(np.nanmax(y_values)) * 1.2)
    ax.legend(loc="best", frameon=False, ncol=1)
    fig.tight_layout()
    fig.savefig(FIGURE_PATH, dpi=300)
    plt.close(fig)


def plot_balanced_results(
    metadata,
    gamma_dl,
    gamma_pb,
    balanced_ranking,
    output_path=BALANCED_FIGURE_PATH,
    title_prefix="Balanced top-10",
):
    output_path.parent.mkdir(parents=True, exist_ok=True)

    selected = [row for row in balanced_ranking if row["selected_balanced_top10"]]
    colors = plt.get_cmap("plasma")(np.linspace(0.08, 0.92, len(selected)))

    plt.rcParams.update(
        {
            "font.family": "serif",
            "mathtext.fontset": "dejavuserif",
            "axes.labelsize": 13,
            "xtick.labelsize": 10.5,
            "ytick.labelsize": 10.5,
            "legend.fontsize": 7.0,
        }
    )

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.7))
    ax_gamma, ax_error = axes

    ax_gamma.loglog(
        RU_VALUES,
        gamma_pb,
        color="black",
        linewidth=2.5,
        label="JMPS SLS reference",
    )

    for color, row in zip(colors, selected):
        family_rows = [i for i, meta in enumerate(metadata) if meta["family_id"] == row["family_id"]]
        gamma_family = gamma_dl[family_rows]
        abs_log_error = np.abs(np.log10(gamma_family) - np.log10(gamma_pb))
        label = (
            rf"#{row['balanced_rank']}: $\mu={row['mu']:.1f}$, "
            rf"$\widehat{{\delta}}_l={row['delta_l']:.0f}$, "
            rf"$\widehat{{t}}_D={row['dwell']:.0f}$, "
            rf"$\widehat{{v}}_L={row['v_load']:.4g}$"
        )
        ax_gamma.loglog(
            RU_VALUES,
            gamma_family,
            marker="o",
            markersize=3.0,
            linewidth=1.1,
            color=color,
            alpha=0.86,
            label=label,
        )
        ax_error.semilogx(
            RU_VALUES,
            abs_log_error,
            marker="o",
            markersize=3.0,
            linewidth=1.1,
            color=color,
            alpha=0.86,
        )

    band_edges = [
        math.sqrt(RU_VALUES[6] * RU_VALUES[7]),
        math.sqrt(RU_VALUES[13] * RU_VALUES[14]),
    ]
    for axis in axes:
        for edge in band_edges:
            axis.axvline(edge, color="0.55", linestyle="--", linewidth=0.8, alpha=0.65)
        axis.grid(True, which="both", linestyle=":", linewidth=0.55, alpha=0.55)
        axis.set_xlim(float(RU_VALUES[0]), float(RU_VALUES[-1]))

    gamma_values = np.concatenate([gamma_pb, gamma_dl[np.isfinite(gamma_dl) & (gamma_dl > 0.0)]])
    ax_gamma.set_ylim(float(np.nanmin(gamma_values)) * 0.8, float(np.nanmax(gamma_values)) * 1.2)
    ax_gamma.set_xlabel(r"Unloading rate $r_u$")
    ax_gamma.set_ylabel(r"$\widehat{\Gamma}_{\mathrm{eff}}$")
    ax_gamma.set_title(rf"{title_prefix} $\widehat{{\Gamma}}_{{\mathrm{{eff}}}}$ curves")

    ax_error.set_xlabel(r"Unloading rate $r_u$")
    ax_error.set_ylabel(r"$|\log_{10}(\widehat{\Gamma}_{\mathrm{eff}}^{DL})-\log_{10}(\widehat{\Gamma}_{\mathrm{eff}}^{PB})|$")
    ax_error.set_title("Absolute log-error vs JMPS SLS reference")
    ax_error.set_ylim(bottom=0.0)

    ax_gamma.legend(loc="best", frameon=False, ncol=1)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def generate_prediction_set(v_load_values, expected_families=None):
    time_raw, disp_raw, tabor_raw, metadata, families = build_protocol_arrays(
        v_load_values=v_load_values,
        expected_families=expected_families,
    )
    x_seq, x_tab = prepare_features(time_raw, disp_raw, tabor_raw)
    expected_shape = (len(families) * N_RU, N_STEPS, 4)
    if x_seq.shape != expected_shape:
        raise AssertionError(f"Expected X_seq shape {expected_shape}, got {x_seq.shape}.")

    force_pred = predict_force(x_seq, x_tab)
    unload_start = N_STEPS - N_UNLOAD
    pull_off_force = np.max(force_pred[:, unload_start:], axis=1)
    gamma_dl = pull_off_force / PULL_OFF_TO_GAMMA
    if np.any(~np.isfinite(gamma_dl)):
        raise AssertionError("DL-derived Gamma_eff contains non-finite values.")

    return x_seq, metadata, families, gamma_dl


def main():
    gamma_pb = gamma_eff_jmps_sls(RU_VALUES)
    if not np.all(np.isfinite(gamma_pb)):
        raise AssertionError("JMPS SLS reference contains non-finite values.")
    if not np.all(np.diff(gamma_pb) >= -1e-10):
        raise AssertionError(
            "JMPS SLS reference is not monotonic non-decreasing on the chosen r_u grid."
        )

    x_seq, metadata, families, gamma_dl = generate_prediction_set(
        V_LOAD_VALUES,
        expected_families=N_EXPECTED_FAMILIES,
    )
    x_seq_high, metadata_high, families_high, gamma_dl_high = generate_prediction_set(
        HIGH_V_LOAD_VALUES,
        expected_families=len(MUS) * len(DELTA_L_VALUES) * len(DWELL_VALUES) * len(HIGH_V_LOAD_VALUES),
    )

    ranking = compute_ranking(metadata, gamma_dl, gamma_pb)
    balanced_ranking = compute_balanced_ranking(metadata, gamma_dl, gamma_pb)
    high_vload_ranking = compute_balanced_ranking(metadata_high, gamma_dl_high, gamma_pb)
    write_ranking_csv(ranking)
    write_balanced_ranking_csv(balanced_ranking)
    write_balanced_ranking_csv(high_vload_ranking, output_path=HIGH_VLOAD_RANKING_PATH)
    plot_results(metadata, gamma_dl, gamma_pb, ranking)
    plot_balanced_results(metadata, gamma_dl, gamma_pb, balanced_ranking)
    plot_balanced_results(
        metadata_high,
        gamma_dl_high,
        gamma_pb,
        high_vload_ranking,
        output_path=HIGH_VLOAD_FIGURE_PATH,
        title_prefix=r"High-$\widehat{v}_L$ balanced top-10",
    )

    selected = [row for row in ranking if row["selected_top10"]]
    balanced_selected = [row for row in balanced_ranking if row["selected_balanced_top10"]]
    high_vload_selected = [row for row in high_vload_ranking if row["selected_balanced_top10"]]
    print(f"Generated {len(families)} protocol families x {N_RU} unloading rates.")
    print(f"Verified surrogate feature shape: {x_seq.shape}.")
    print(f"Generated {len(families_high)} high-vL protocol families x {N_RU} unloading rates.")
    print(f"Verified high-vL surrogate feature shape: {x_seq_high.shape}.")
    print(
        "JMPS SLS reference finite and monotonic over "
        f"r_u=[{RU_VALUES[0]:g}, {RU_VALUES[-1]:g}]."
    )
    print(f"Top family: rank 1, family_id={selected[0]['family_id']}, RMSE_log10={selected[0]['rmse_log10']:.6g}.")
    print(
        "Top balanced family: balanced rank 1, "
        f"family_id={balanced_selected[0]['family_id']}, "
        f"balanced_score={balanced_selected[0]['balanced_score']:.6g}."
    )
    print(
        "Top high-vL balanced family: balanced rank 1, "
        f"family_id={high_vload_selected[0]['family_id']}, "
        f"v_load={high_vload_selected[0]['v_load']:.6g}, "
        f"balanced_score={high_vload_selected[0]['balanced_score']:.6g}."
    )
    print(f"Saved figure: {FIGURE_PATH}")
    print(f"Saved balanced figure: {BALANCED_FIGURE_PATH}")
    print(f"Saved high-vL figure: {HIGH_VLOAD_FIGURE_PATH}")
    print(f"Saved ranking: {RANKING_PATH}")
    print(f"Saved balanced ranking: {BALANCED_RANKING_PATH}")
    print(f"Saved high-vL ranking: {HIGH_VLOAD_RANKING_PATH}")


if __name__ == "__main__":
    main()
