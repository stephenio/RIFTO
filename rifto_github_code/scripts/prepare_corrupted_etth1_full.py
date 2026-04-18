from pathlib import Path
import argparse
import os
import sys

ROOT = Path(__file__).resolve().parents[1]
TATO_ROOT = ROOT.parent / "TATO"
KAIROS_ROOT = ROOT.parent / "Kairos"

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(TATO_ROOT))
sys.path.insert(0, str(KAIROS_ROOT))

import numpy as np

from rifto.data import apply_mixed_corruption


def _build_split_windows(dataset_name: str, context_len: int = 1440, pred_len: int = 96, search_samples: int = 64):
    os.chdir(TATO_ROOT)
    from data.dataset import get_dataset

    ds = get_dataset(dataset_name)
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

    train_contexts, train_targets = make(train_indices, "train")
    test_contexts, test_targets = make(test_indices, "test")
    train_scaler = ds.get_mode_scaler("train", "standard", "OT")
    test_scaler = ds.get_mode_scaler("test", "standard", "OT")
    return train_contexts, train_targets, test_contexts, test_targets, train_scaler, test_scaler


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="ETTh1")
    parser.add_argument("--context_len", type=int, default=1440)
    parser.add_argument("--pred_len", type=int, default=96)
    parser.add_argument("--search_samples", type=int, default=64)
    args = parser.parse_args()

    train_x, train_y, test_x, test_y, train_scaler, test_scaler = _build_split_windows(
        dataset_name=args.dataset,
        context_len=args.context_len,
        pred_len=args.pred_len,
        search_samples=args.search_samples,
    )

    train_x_corrupt = apply_mixed_corruption(train_x, seed=202, random_missing_ratio=0.12, block_missing_ratio=0.18, outlier_ratio=0.06, outlier_scale=5.0)
    test_x_corrupt = apply_mixed_corruption(test_x, seed=303, random_missing_ratio=0.12, block_missing_ratio=0.18, outlier_ratio=0.06, outlier_scale=5.0)

    out_dir = ROOT / "data"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{args.dataset.lower()}_full_corrupted_shared.npz"

    np.savez_compressed(
        out_path,
        train_contexts=train_x_corrupt.astype(np.float32),
        train_targets=train_y.astype(np.float32),
        test_contexts=test_x_corrupt.astype(np.float32),
        test_targets=test_y.astype(np.float32),
        dataset_name=np.array(args.dataset),
        train_scaler_center=train_scaler.mean_.astype(np.float32),
        train_scaler_scale=train_scaler.scale_.astype(np.float32),
        test_scaler_center=test_scaler.mean_.astype(np.float32),
        test_scaler_scale=test_scaler.scale_.astype(np.float32),
    )
    print(f"Saved shared corrupted benchmark to: {out_path}")
    print(f"train_contexts: {train_x_corrupt.shape}, test_contexts: {test_x_corrupt.shape}")


if __name__ == "__main__":
    main()
