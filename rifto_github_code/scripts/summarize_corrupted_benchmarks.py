from pathlib import Path
import json

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def load_official(dataset: str) -> float:
    path = ROOT / "results" / f"official_tato_kairos_corrupted_{dataset.lower()}" / "best.json"
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)["MSE_mean"]


def load_rifto(dataset: str) -> dict:
    path = ROOT / "results" / f"rifto_corrupted_{dataset.lower()}" / "summary.csv"
    df = pd.read_csv(path)
    row = df[df["method"] == "rifto"].iloc[0]
    return {"mse": float(row["mse"]), "mae": float(row["mae"]), "smape": float(row["smape"])}


def main() -> None:
    datasets = ["ETTh1", "ETTh2", "ETTm1", "Weather"]
    rows = []
    for ds in datasets:
        official = load_official(ds)
        rifto = load_rifto(ds)
        rel = (official - rifto["mse"]) / official * 100.0
        rows.append(
            {
                "dataset": ds,
                "official_tato_mse": official,
                "rifto_mse": rifto["mse"],
                "rifto_mae": rifto["mae"],
                "mse_improvement_pct": rel,
                "beats_official_tato": rel > 0,
            }
        )
    df = pd.DataFrame(rows)
    out_csv = ROOT / "results" / "corrupted_benchmark_summary.csv"
    out_md = ROOT / "results" / "corrupted_benchmark_summary.md"
    df.to_csv(out_csv, index=False)

    headers = list(df.columns)
    lines = ["# Corrupted Benchmark Summary", ""]
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
    for _, row in df.iterrows():
        vals = [str(row[h]) for h in headers]
        lines.append("| " + " | ".join(vals) + " |")
    out_md.write_text("\n".join(lines), encoding="utf-8")
    print(df.to_string(index=False))
    print(f"\nSaved summary to: {out_csv}")
    print(f"Saved markdown summary to: {out_md}")


if __name__ == "__main__":
    main()
