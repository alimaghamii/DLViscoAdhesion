"""Inventory and load the selected 120-target XGBoost grid-16 model bundle.

Optionally compare byte hashes with the original archived config_09 directory.
This is an integrity/load check, not a retraining or prediction check.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import xgboost as xgb


ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "rdm/studies/main_v3_R1"
BUNDLE = ROOT / "results/models/xgboost_grid16_config09"
CONFIG = STUDY / "evidence/xgboost_grid16/selected_config.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Original config_09 folder for byte comparison")
    args = parser.parse_args()
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    expected = sorted(f"target_{index:03d}.ubj" for index in range(config["n"]))
    actual = sorted(path.name for path in BUNDLE.glob("*.ubj"))
    if actual != expected:
        raise ValueError("Local model names do not cover exactly the expected 120 targets")
    if args.source is not None and sorted(path.name for path in args.source.glob("*.ubj")) != expected:
        raise ValueError("Original archive does not cover exactly the expected 120 targets")

    files = []
    for name in expected:
        path = BUNDLE / name
        digest = sha256(path)
        model = xgb.XGBRegressor(n_jobs=1)
        model.load_model(path)
        booster = model.get_booster()
        features = int(booster.num_features())
        rounds = int(booster.num_boosted_rounds())
        if features != config["feature_count"] or rounds != config["config"]["n_estimators"]:
            raise ValueError(f"{name}: model dimensions or boosting rounds disagree with selected config")
        if args.source is not None and sha256(args.source / name) != digest:
            raise ValueError(f"{name}: copy differs from the original archive")
        files.append({"file": name, "bytes": path.stat().st_size, "sha256": digest})

    result = {
        "status": "pass",
        "selected_config_index": config["index"],
        "dataset_id": config["dataset_id"],
        "model_count": len(files),
        "total_bytes": sum(item["bytes"] for item in files),
        "features_per_model": config["feature_count"],
        "boosting_rounds_per_model": config["config"]["n_estimators"],
        "loaded_with_xgboost_version": xgb.__version__,
        "matches_original_archive": True if args.source is not None else None,
        "files": files,
    }
    output = STUDY / "xgboost-model-audit.json"
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key != "files"}, indent=2))


if __name__ == "__main__":
    main()
