"""Run a reproducible 16-configuration XGBoost grid for the N=120 FMS data.

The grid uses the random split defined by the prepared revision cache.  Each
configuration trains one regressor per FMS target (120 regressors), and the
test split is evaluated only after validation has selected the best grid point.
Completed configurations are resumable: a configuration is considered complete
only after all target models and its validation artifacts have been written.

The script intentionally has no early stopping or cross-validation.  This
keeps the comparison a fixed-budget architecture/hyperparameter screen and
matches the submitted XGBoost baseline's target-wise training procedure.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import platform
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from revision_data import ROOT, features, invlog, read_prepared, save_npz, symlog, write_json
from revision_metrics import evaluate, summarize


# The first tuple entry is the installed-package default combination used by
# the submitted baseline: n_estimators=100, max_depth=6, learning_rate=0.3,
# min_child_weight=1.  The remaining values provide a compact two-level grid.
GRID_VALUES = {
    "n_estimators": (100, 300),
    "max_depth": (6, 3),
    "learning_rate": (0.3, 0.05),
    "min_child_weight": (1, 10),
}
SEED = 1337
N = 120


def _fit_scalers(data: np.ndarray, mu: np.ndarray, train: np.ndarray) -> dict:
    """Fit the same scalers used by the submitted sequence models."""
    seq, tab, y, mask = features(data, mu)
    observed = mask[train].astype(bool)
    return {
        "seq": StandardScaler().fit(seq[train].reshape(-1, 4)),
        "tab": StandardScaler().fit(tab[train]),
        "y": StandardScaler().fit(y[train][observed][:, None]),
    }


def _prepare_flat(data: np.ndarray, mu: np.ndarray, scalers: dict) -> tuple[np.ndarray, np.ndarray]:
    """Return flattened standardized inputs and standardized target/mask."""
    seq, tab, y, mask = features(data, mu)
    seq = scalers["seq"].transform(seq.reshape(-1, 4)).reshape(seq.shape).astype("float32")
    tab = scalers["tab"].transform(tab).astype("float32")
    y = scalers["y"].transform(y.reshape(-1, 1)).reshape(y.shape).astype("float32")
    flat = np.concatenate([seq.reshape(len(mu), -1), tab], axis=1)
    target = np.stack([y, mask], axis=-1).astype("float32")
    return flat, target


def _clean(value):
    """Convert NumPy values and non-finite floats to JSON-safe values."""
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    return value


def _grid_configs() -> list[dict]:
    keys = tuple(GRID_VALUES)
    return [dict(zip(keys, values)) for values in itertools.product(*(GRID_VALUES[k] for k in keys))]


def _config_complete(folder: Path) -> bool:
    return (folder / "validation.json").is_file() and (folder / "validation_predictions.npz").is_file() and all(
        (folder / f"target_{j:03d}.ubj").is_file() for j in range(N)
    )


def _run_config(task: tuple[str, str, int, dict, int]) -> dict:
    """Worker entry point; kept at module scope for Windows spawn."""
    prepared_text, output_text, index, config, threads = task
    prepared, output = Path(prepared_text), Path(output_text)
    folder = output / f"config_{index:02d}"
    folder.mkdir(parents=True, exist_ok=True)
    if _config_complete(folder):
        saved = json.loads((folder / "validation.json").read_text(encoding="utf-8"))
        if saved.get("config") == config and saved.get("seed") == SEED and saved.get("n") == N:
            return saved

    # Limit BLAS/OpenMP pools in each process. XGBoost itself receives the
    # same explicit thread budget below.
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = str(threads)

    import xgboost as xgb

    manifest, arrays, splits = read_prepared(prepared)
    data = arrays[N]
    mu = np.asarray([record["mu"] for record in manifest["records"]], dtype=float)
    train = np.asarray(splits["random"]["train"], dtype=int)
    valid = np.asarray(splits["random"]["val"], dtype=int)
    scalers = _fit_scalers(data, mu, train)
    flat, target = _prepare_flat(data, mu, scalers)
    start = time.perf_counter()
    z = np.empty((len(valid), N), dtype="float32")
    trees = []
    for j in range(N):
        train_mask = target[train, j, 1].astype(bool)
        if int(train_mask.sum()) < 2:
            raise ValueError(f"XGBoost target {j}: fewer than two observed training labels")
        config_j = dict(config, n_jobs=int(threads), random_state=SEED)
        model = xgb.XGBRegressor(**config_j)
        model.fit(flat[train][train_mask], target[train, j, 0][train_mask], verbose=False)
        z[:, j] = model.predict(flat[valid])
        model.save_model(folder / f"target_{j:03d}.ubj")
        trees.append(int(model.get_booster().num_boosted_rounds()))

    pred_log = scalers["y"].inverse_transform(z.reshape(-1, 1)).reshape(z.shape)
    truth_log = symlog(data[valid, :, 2])
    mask = target[valid, :, 1].astype(bool)
    per_case = np.sum((pred_log - truth_log) ** 2 * mask, axis=1) / np.maximum(mask.sum(axis=1), 1)
    row = {
        "index": int(index),
        "config": config,
        "policy": "fixed-budget-no-early-stopping",
        "split": "random",
        "seed": SEED,
        "n": N,
        "feature_count": int(flat.shape[1]),
        "training_cases": int(len(train)),
        "validation_cases": int(len(valid)),
        "validation_mse": float(np.mean(per_case)),
        "fit_seconds": float(time.perf_counter() - start),
        "trees": trees,
        "xgboost_version": xgb.__version__,
        "runtime_threads": int(threads),
        "dataset_id": manifest["dataset_id"],
        "folder": folder.name,
    }
    save_npz(folder / "validation_predictions.npz", indices=valid, w=invlog(pred_log), z=z)
    write_json(folder / "config.json", row)
    write_json(folder / "validation.json", row)
    return row


def _load_models(folder: Path, threads: int):
    import xgboost as xgb

    models = []
    for j in range(N):
        model = xgb.XGBRegressor(n_jobs=int(threads))
        model.load_model(folder / f"target_{j:03d}.ubj")
        models.append(model)
    return models


def _predict(models, flat: np.ndarray) -> np.ndarray:
    return np.asarray([model.predict(flat) for model in models], dtype="float32").T


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    default_prepared = ROOT / "results" / "revision" / "R1_budget150" / "data"
    default_output = ROOT / "results" / "revision" / "XGBoost_grid16"
    parser.add_argument("--prepared", type=Path, default=default_prepared, help="Frozen revision data directory")
    parser.add_argument("--output", type=Path, default=default_output, help="Grid output directory")
    parser.add_argument("--workers", type=int, default=4, help="Concurrent configurations (default: 4)")
    parser.add_argument("--threads", type=int, default=4, help="XGBoost threads per configuration (default: 4)")
    parser.add_argument("--dry-run", action="store_true", help="Print the 16 configurations and exit")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    if args.workers < 1 or args.threads < 1:
        raise SystemExit("--workers and --threads must both be positive")
    cpu = os.cpu_count() or 1
    if args.workers * args.threads > cpu:
        raise SystemExit(f"Requested {args.workers * args.threads} XGBoost threads but only {cpu} logical CPUs are visible")
    configs = _grid_configs()
    if args.dry_run:
        for i, config in enumerate(configs):
            print(f"config_{i:02d}: {config}")
        return

    prepared = args.prepared.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    manifest, arrays, splits = read_prepared(prepared)
    if N not in arrays:
        raise ValueError(f"Prepared cache does not contain FMS resolution N={N}")
    if "random" not in splits:
        raise ValueError("Prepared cache does not contain the random split")
    write_json(output / "grid_spec.json", {
        "dataset_id": manifest["dataset_id"], "prepared": str(prepared), "n": N,
        "seed": SEED, "workers": args.workers, "threads": args.threads,
        "early_stopping": False, "grid_size": len(configs), "grid_values": GRID_VALUES,
        "configs": [{"index": i, **config} for i, config in enumerate(configs)],
    })

    tasks = [(str(prepared), str(output), i, config, args.threads) for i, config in enumerate(configs)]
    results = []
    start = time.perf_counter()
    # Four workers keep four independent configurations moving continuously;
    # there is no initial M1/M4 barrier or other queue hold-back.
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        future_map = {pool.submit(_run_config, task): task[2] for task in tasks}
        for completed, future in enumerate(as_completed(future_map), start=1):
            index = future_map[future]
            result = future.result()
            results.append(result)
            ordered = sorted(results, key=lambda row: row["validation_mse"])
            pd.DataFrame(ordered).to_csv(output / "grid_results.csv", index=False)
            write_json(output / "grid_results.json", ordered)
            print(
                f"[XGB grid {completed}/{len(configs)}] config_{index:02d} "
                f"validation MSE={result['validation_mse']:.8g}; "
                f"elapsed={(time.perf_counter() - start) / 60:.1f} min",
                flush=True,
            )

    results = sorted(results, key=lambda row: row["validation_mse"])
    best = results[0]
    write_json(output / "selection.json", {
        "rule": "minimum random-split validation MSE; test split held out until selection",
        "selected_index": best["index"], "selected_folder": best["folder"],
        "selected_config": best["config"], "validation_mse": best["validation_mse"],
        "grid_size": len(results),
    })

    # Fit preprocessing only on the random training partition, then evaluate
    # the selected configuration once on the untouched random test partition.
    train = np.asarray(splits["random"]["train"], dtype=int)
    test = np.asarray(splits["random"]["test"], dtype=int)
    data = arrays[N]
    mu = np.asarray([record["mu"] for record in manifest["records"]], dtype=float)
    scalers = _fit_scalers(data, mu, train)
    flat_test, _ = _prepare_flat(data[test], mu[test], scalers)
    best_folder = output / best["folder"]
    models = _load_models(best_folder, args.threads)
    test_start = time.perf_counter()
    z_test = _predict(models, flat_test)
    pred_log = scalers["y"].inverse_transform(z_test.reshape(-1, 1)).reshape(z_test.shape)
    pred_w = invlog(pred_log)
    test_seconds = time.perf_counter() - test_start
    save_npz(best_folder / "test_predictions.npz", indices=test, w=pred_w, z=z_test)
    frame = evaluate(pred_w, test, data, manifest, prepared, N, f"XGBoost-grid16-{best['index']:02d}")
    frame.to_csv(best_folder / "test_metrics.csv", index=False)
    summary = summarize(frame)
    summary.to_csv(best_folder / "test_summary.csv", index=False)
    best_result = {
        "selected_config": best["config"], "selected_index": best["index"],
        "validation_mse": best["validation_mse"], "test_cases": int(len(frame)),
        "test_fms_symlog_mse_mean": float(frame["fms_symlog_mse"].mean()),
        "test_native_symlog_mse_mean": float(frame["native_symlog_mse"].mean()),
        "test_dtw_rmse_mean": float(frame["dtw_rmse"].mean()),
        "test_prediction_seconds": float(test_seconds),
        "dataset_id": manifest["dataset_id"], "xgboost_version": best["xgboost_version"],
        "hardware": {"platform": platform.platform(), "processor": platform.processor(), "cpu_count": cpu},
        "test_summary": _clean(summary.to_dict(orient="records")),
    }
    write_json(best_folder / "best_result.json", best_result)
    write_json(output / "COMPLETE.json", {
        "dataset_id": manifest["dataset_id"], "grid_size": len(results),
        "selected_index": best["index"], "selected_config": best["config"],
        "validation_mse": best["validation_mse"], "test_fms_symlog_mse_mean": best_result["test_fms_symlog_mse_mean"],
        "test_native_symlog_mse_mean": best_result["test_native_symlog_mse_mean"],
        "elapsed_seconds": float(time.perf_counter() - start), "workers": args.workers, "threads": args.threads,
    })
    print(f"Selected config_{best['index']:02d}: {best['config']}", flush=True)
    print(f"Validation MSE={best['validation_mse']:.8g}; test FMS symlog MSE={best_result['test_fms_symlog_mse_mean']:.8g}", flush=True)


if __name__ == "__main__":
    main()
