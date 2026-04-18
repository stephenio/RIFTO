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

    test_scaler = StandardScaler()
    test_scaler.mean_ = data["test_scaler_center"].reshape(-1)
    test_scaler.scale_ = data["test_scaler_scale"].reshape(-1)
    test_scaler.var_ = test_scaler.scale_ ** 2
    test_scaler.n_features_in_ = 1
    return data, test_scaler


def main() -> None:
    dataset = "ETTm1"
    data, test_scaler = _load_shared(dataset)
    backbone = KairosForecaster(KairosConfig(batch_size=256))

    candidates = [
        ("interp_trim960_clip025", PipelineSpec("none", "none", "none", 0, "none", trim_len=960, clip_factor=0.25)),
        ("interp_trim960_clip020", PipelineSpec("none", "none", "none", 0, "none", trim_len=960, clip_factor=0.20)),
        ("interp_trim960_clip030", PipelineSpec("none", "none", "none", 0, "none", trim_len=960, clip_factor=0.30)),
        ("interp_trim912_clip025", PipelineSpec("none", "none", "none", 0, "none", trim_len=912, clip_factor=0.25)),
        ("interp_trim1008_clip025", PipelineSpec("none", "none", "none", 0, "none", trim_len=1008, clip_factor=0.25)),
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
    out = ROOT / "results" / "ettm1_focused_probe.csv"
    df.to_csv(out, index=False)
    print("\nTop candidates:")
    print(df[["candidate", "mse", "mae", "smape", "seconds"]].to_string(index=False))
    print(f"\nSaved probe results to: {out}")


if __name__ == "__main__":
    main()
