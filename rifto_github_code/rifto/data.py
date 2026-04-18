from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd


@dataclass
class WindowSplit:
    contexts: np.ndarray
    targets: np.ndarray


def load_univariate_csv(csv_path: Path) -> np.ndarray:
    df = pd.read_csv(csv_path)
    if "Target" in df.columns:
        series = df["Target"].to_numpy(dtype=np.float32)
    elif "OT" in df.columns:
        series = df["OT"].to_numpy(dtype=np.float32)
    else:
        numeric_cols = df.select_dtypes(include=["number"]).columns
        if len(numeric_cols) == 0:
            raise ValueError(f"No numeric target column found in {csv_path}")
        series = df[numeric_cols[-1]].to_numpy(dtype=np.float32)
    return series


def make_windows(
    series: np.ndarray,
    context_len: int,
    pred_len: int,
    split: Tuple[float, float, float] = (0.5, 0.25, 0.25),
    stride: int = 96,
) -> Dict[str, WindowSplit]:
    n = len(series)
    train_end = int(n * split[0])
    val_end = int(n * (split[0] + split[1]))

    ranges = {
        "train": (context_len, train_end - pred_len),
        "val": (train_end, val_end - pred_len),
        "test": (val_end, n - pred_len),
    }

    out: Dict[str, WindowSplit] = {}
    for mode, (start, end) in ranges.items():
        contexts = []
        targets = []
        for idx in range(start, end, stride):
            context = series[idx - context_len : idx]
            target = series[idx : idx + pred_len]
            if len(context) == context_len and len(target) == pred_len:
                contexts.append(context)
                targets.append(target)
        out[mode] = WindowSplit(
            contexts=np.asarray(contexts, dtype=np.float32),
            targets=np.asarray(targets, dtype=np.float32),
        )
    return out


def apply_mixed_corruption(
    contexts: np.ndarray,
    seed: int,
    random_missing_ratio: float = 0.1,
    block_missing_ratio: float = 0.16,
    outlier_ratio: float = 0.05,
    outlier_scale: float = 4.5,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    corrupted = contexts.copy()

    for i in range(len(corrupted)):
        x = corrupted[i]
        std = np.nanstd(x) + 1e-6
        scenario = rng.choice(
            ["random_missing", "block_missing", "outlier_burst", "seasonal_gaps", "mixed"],
            p=[0.18, 0.2, 0.2, 0.16, 0.26],
        )

        if scenario in {"random_missing", "mixed"}:
            sample_missing = float(random_missing_ratio * rng.uniform(0.8, 2.2))
            rand_mask = rng.random(len(x)) < sample_missing
            x[rand_mask] = np.nan

        if scenario in {"block_missing", "mixed"}:
            sample_block = float(block_missing_ratio * rng.uniform(0.7, 2.0))
            block_len = max(6, int(len(x) * sample_block))
            if block_len < len(x):
                start = int(rng.integers(0, len(x) - block_len))
                x[start : start + block_len] = np.nan

        if scenario == "seasonal_gaps":
            step = int(rng.integers(6, 18))
            offset = int(rng.integers(0, step))
            x[offset::step] = np.nan

        if scenario in {"outlier_burst", "mixed"}:
            sample_outlier = float(outlier_ratio * rng.uniform(1.0, 2.5))
            sample_scale = float(outlier_scale * rng.uniform(1.0, 1.8))
            valid_idx = np.where(~np.isnan(x))[0]
            spike_count = max(2, int(len(valid_idx) * sample_outlier))
            if len(valid_idx) > 0:
                chosen = rng.choice(valid_idx, size=min(spike_count, len(valid_idx)), replace=False)
                spike = rng.normal(loc=0.0, scale=sample_scale * std, size=len(chosen))
                x[chosen] = x[chosen] + spike.astype(np.float32)

        corrupted[i] = x

    return corrupted
