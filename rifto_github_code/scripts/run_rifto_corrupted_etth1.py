from pathlib import Path
import argparse
import sys

ROOT = Path(__file__).resolve().parents[1]
KAIROS_ROOT = ROOT.parent / "Kairos"
TATO_ROOT = ROOT.parent / "TATO"

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(KAIROS_ROOT))
sys.path.insert(0, str(TATO_ROOT))

import numpy as np
from sklearn.preprocessing import StandardScaler

from rifto.experiment import run_prepared_experiment


def _load_shared(dataset_name: str):
    path = ROOT / "data" / f"{dataset_name.lower()}_full_corrupted_shared.npz"
    data = np.load(path)

    train_scaler = StandardScaler()
    train_scaler.mean_ = data["train_scaler_center"].reshape(-1)
    train_scaler.scale_ = data["train_scaler_scale"].reshape(-1)
    train_scaler.var_ = train_scaler.scale_ ** 2
    train_scaler.n_features_in_ = 1

    test_scaler = StandardScaler()
    test_scaler.mean_ = data["test_scaler_center"].reshape(-1)
    test_scaler.scale_ = data["test_scaler_scale"].reshape(-1)
    test_scaler.var_ = test_scaler.scale_ ** 2
    test_scaler.n_features_in_ = 1

    return data, train_scaler, test_scaler


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="ETTh1")
    args = parser.parse_args()

    data, train_scaler, test_scaler = _load_shared(args.dataset)
    results_dir = ROOT / "results" / f"rifto_corrupted_{args.dataset.lower()}"
    table = run_prepared_experiment(
        val_contexts=data["train_contexts"],
        val_targets=data["train_targets"],
        test_contexts=data["test_contexts"],
        test_targets=data["test_targets"],
        results_dir=results_dir,
        seed=42,
        val_metric_scaler=train_scaler,
        test_metric_scaler=test_scaler,
    )
    print(table.to_string(index=False))
    print(f"\nSaved RIFTO corrupted results to: {results_dir}")


if __name__ == "__main__":
    main()
