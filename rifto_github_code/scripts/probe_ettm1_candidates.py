from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
KAIROS_ROOT = ROOT.parent / "Kairos"
TATO_ROOT = ROOT.parent / "TATO"

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(KAIROS_ROOT))
sys.path.insert(0, str(TATO_ROOT))

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from rifto.backbones import KairosConfig, KairosForecaster
from rifto.experiment import evaluate_method
from rifto.transforms import PipelineSpec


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
    dataset = "ETTm1"
    data, train_scaler, test_scaler = _load_shared(dataset)
    backbone = KairosForecaster(KairosConfig(batch_size=128))

    candidates = [
        ("raw", PipelineSpec("ffill", "none", "none", 0, "none")),
        ("raw_trim960_clip025", PipelineSpec("ffill", "none", "none", 0, "none", trim_len=960, clip_factor=0.25)),
        ("raw_trim1152_clip025", PipelineSpec("ffill", "none", "none", 0, "none", trim_len=1152, clip_factor=0.25)),
        ("fixed_robust", PipelineSpec("linear", "mad_clip", "ewma", 0, "robust")),
        ("fixed_trim960_clip025", PipelineSpec("linear", "mad_clip", "ewma", 0, "robust", trim_len=960, clip_factor=0.25)),
        ("fixed_trim1152_clip025", PipelineSpec("linear", "mad_clip", "ewma", 0, "robust", trim_len=1152, clip_factor=0.25)),
        ("mad_only_trim960", PipelineSpec("ffill", "mad_clip", "none", 0, "none", trim_len=960, clip_factor=0.25)),
        ("seasonal_trim960", PipelineSpec("seasonal", "none", "none", 0, "none", trim_len=960, clip_factor=0.25)),
    ]

    rows = []
    for idx, (name, spec) in enumerate(candidates, 1):
        print(f"[{idx}/{len(candidates)}] Evaluating {name}: {spec.as_dict()}", flush=True)
        t0 = time.time()
        result = evaluate_method(
            backbone,
            data["test_contexts"],
            data["test_targets"],
            {},
            spec,
            metric_scaler=test_scaler,
        )
        elapsed = time.time() - t0
        rows.append(
            {
                "candidate": name,
                "mse": result.mse,
                "mae": result.mae,
                "smape": result.smape,
                "seconds": elapsed,
                **spec.as_dict(),
            }
        )
        print(
            f"    mse={result.mse:.6f}, mae={result.mae:.6f}, smape={result.smape:.6f}, time={elapsed:.1f}s",
            flush=True,
        )

    df = pd.DataFrame(rows).sort_values("mse", ascending=True)
    out = ROOT / "results" / "ettm1_candidate_probe.csv"
    df.to_csv(out, index=False)
    print("\nTop candidates:")
    print(df[["candidate", "mse", "mae", "smape", "seconds"]].to_string(index=False))
    print(f"\nSaved probe results to: {out}")


if __name__ == "__main__":
    main()
