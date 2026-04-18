from pathlib import Path
import json

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


BENCHMARKS = [
    ("ETTh1 Sample", RESULTS / "etth1_sample" / "summary.csv", None),
    ("ETTh1 Full Clean", RESULTS / "etth1_full_tato_split" / "summary.csv", ROOT / "results" / "compare_clean_full_etth1.md"),
    ("ETTh1 Corrupted", RESULTS / "rifto_corrupted_etth1" / "summary.csv", RESULTS / "official_tato_kairos_corrupted_etth1" / "best.json"),
    ("ETTh2 Corrupted", RESULTS / "rifto_corrupted_etth2" / "summary.csv", RESULTS / "official_tato_kairos_corrupted_etth2" / "best.json"),
    ("ETTm1 Corrupted", RESULTS / "rifto_corrupted_ettm1" / "summary.csv", RESULTS / "official_tato_kairos_corrupted_ettm1" / "best.json"),
    ("Weather Corrupted", RESULTS / "rifto_corrupted_weather" / "summary.csv", RESULTS / "official_tato_kairos_corrupted_weather" / "best.json"),
]

METHOD_ORDER = [
    "official_tato",
    "raw",
    "fixed_robust",
    "tato_global",
    "rifto",
    "rifto_no_profile",
    "rifto_no_consistency",
    "rifto_pruned",
]


def _load_summary(summary_path: Path) -> pd.DataFrame:
    if not summary_path.exists():
        return pd.DataFrame(columns=["method", "mse", "mae", "smape"])
    return pd.read_csv(summary_path)


def _load_official(best_path: Path):
    if best_path is None or not best_path.exists() or best_path.suffix != ".json":
        return None
    with open(best_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return {"method": "official_tato", "mse": data["MSE_mean"], "mae": data["MAE_mean"], "smape": None}


def _build_metric_pivot(metric: str) -> pd.DataFrame:
    rows = []
    for bench_name, summary_path, official_path in BENCHMARKS:
        summary = _load_summary(summary_path)
        official = _load_official(official_path)

        values = {"benchmark": bench_name}
        for method in METHOD_ORDER:
            values[method] = None

        if official is not None:
            values["official_tato"] = float(official[metric])

        for _, row in summary.iterrows():
            method = row["method"]
            if method in values:
                values[method] = float(row[metric])

        rows.append(values)

    df = pd.DataFrame(rows)
    return df


def _to_markdown_table(df: pd.DataFrame) -> str:
    headers = list(df.columns)
    lines = []
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
    for _, row in df.iterrows():
        vals = []
        for h in headers:
            v = row[h]
            if isinstance(v, float):
                vals.append(f"{v:.6f}")
            elif pd.isna(v):
                vals.append("")
            else:
                vals.append(str(v))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def main() -> None:
    mse_df = _build_metric_pivot("mse")
    mae_df = _build_metric_pivot("mae")

    mse_csv = RESULTS / "ablation_mse_table.csv"
    mae_csv = RESULTS / "ablation_mae_table.csv"
    md_path = RESULTS / "ablation_tables.md"

    mse_df.to_csv(mse_csv, index=False)
    mae_df.to_csv(mae_csv, index=False)

    md = [
        "# Ablation Tables",
        "",
        "## MSE",
        "",
        _to_markdown_table(mse_df),
        "",
        "## MAE",
        "",
        _to_markdown_table(mae_df),
    ]
    md_path.write_text("\n".join(md), encoding="utf-8")

    print("Saved:")
    print(mse_csv)
    print(mae_csv)
    print(md_path)


if __name__ == "__main__":
    main()
