from pathlib import Path
import os
import sys

ROOT = Path(__file__).resolve().parents[1]
KAIROS_ROOT = ROOT.parent / "Kairos"
TATO_ROOT = ROOT.parent / "TATO"

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(KAIROS_ROOT))
sys.path.insert(0, str(TATO_ROOT))

import numpy as np

from rifto.experiment import run_prepared_experiment


def _build_split_windows(context_len: int = 1440, pred_len: int = 96, search_samples: int = 64):
    os.chdir(TATO_ROOT)
    from data.dataset import get_dataset

    ds = get_dataset("ETTh1")

    train_indices = ds.get_available_idx_list("train", context_len, pred_len)
    picked = np.linspace(0, len(train_indices) - 1, search_samples).astype(int)
    train_indices = [train_indices[i] for i in picked]

    test_indices = ds.get_available_idx_list("test", context_len, pred_len)

    def make(indices, mode):
        contexts = []
        targets = []
        for idx in indices:
            arr = ds.get_history_with_label("OT", mode, idx, context_len, pred_len).astype(np.float32)
            contexts.append(arr[:context_len])
            targets.append(arr[context_len:])
        return np.asarray(contexts, dtype=np.float32), np.asarray(targets, dtype=np.float32)

    val_contexts, val_targets = make(train_indices, "train")
    test_contexts, test_targets = make(test_indices, "test")
    val_scaler = ds.get_mode_scaler("train", "standard", "OT")
    test_scaler = ds.get_mode_scaler("test", "standard", "OT")
    return val_contexts, val_targets, test_contexts, test_targets, val_scaler, test_scaler


def main() -> None:
    val_contexts, val_targets, test_contexts, test_targets, val_scaler, test_scaler = _build_split_windows()
    results_dir = ROOT / "results" / "etth1_full_tato_split"
    table = run_prepared_experiment(
        val_contexts=val_contexts,
        val_targets=val_targets,
        test_contexts=test_contexts,
        test_targets=test_targets,
        results_dir=results_dir,
        seed=42,
        val_metric_scaler=val_scaler,
        test_metric_scaler=test_scaler,
    )
    print(table.to_string(index=False))
    print(f"\nSaved results to: {results_dir}")


if __name__ == "__main__":
    main()
