from pathlib import Path
import os
import sys

ROOT = Path(__file__).resolve().parents[1]
KAIROS_ROOT = ROOT.parent / "Kairos"

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(KAIROS_ROOT))

from rifto.experiment import run_full_experiment


def main() -> None:
    csv_path = KAIROS_ROOT / "datasets" / "ETTh1_sample.csv"
    results_dir = ROOT / "results" / "etth1_sample"
    table = run_full_experiment(
        csv_path=csv_path,
        results_dir=results_dir,
        seed=42,
        context_len=512,
        pred_len=96,
        stride=48,
    )
    print(table.to_string(index=False))
    print(f"\nSaved results to: {results_dir}")


if __name__ == "__main__":
    main()
