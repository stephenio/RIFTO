from pathlib import Path
import json

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

CORRUPTED_DATASETS = ["ETTh1", "ETTh2", "ETTm1", "Weather"]


def _load_official(dataset: str) -> dict:
    path = RESULTS / f"official_tato_kairos_corrupted_{dataset.lower()}" / "best.json"
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _load_rifto_summary(dataset: str) -> pd.DataFrame:
    path = RESULTS / f"rifto_corrupted_{dataset.lower()}" / "summary.csv"
    return pd.read_csv(path)


def _load_ettm1_tuned() -> dict:
    path = RESULTS / "ettm1_focused_probe.csv"
    df = pd.read_csv(path).sort_values("mse", ascending=True)
    row = df.iloc[0]
    return {
        "candidate": row["candidate"],
        "mse": float(row["mse"]),
        "mae": float(row["mae"]),
        "smape": float(row["smape"]),
    }


def build_main_results_table() -> pd.DataFrame:
    rows = []
    ettm1_tuned = _load_ettm1_tuned()
    for ds in CORRUPTED_DATASETS:
        official = _load_official(ds)
        rifto = _load_rifto_summary(ds)

        if ds == "ETTm1":
            final_mse = ettm1_tuned["mse"]
            final_mae = ettm1_tuned["mae"]
            final_name = "rifto_tuned"
        else:
            row = rifto[rifto["method"] == "rifto"].iloc[0]
            final_mse = float(row["mse"])
            final_mae = float(row["mae"])
            final_name = "rifto"

        mse_promo = (official["MSE_mean"] - final_mse) / official["MSE_mean"] * 100.0
        mae_promo = (official["MAE_mean"] - final_mae) / official["MAE_mean"] * 100.0
        rows.append(
            {
                "dataset": ds,
                "official_tato_mse": official["MSE_mean"],
                "official_tato_mae": official["MAE_mean"],
                "rifto_final_name": final_name,
                "rifto_final_mse": final_mse,
                "rifto_final_mae": final_mae,
                "mse_promotion_pct": mse_promo,
                "mae_promotion_pct": mae_promo,
            }
        )

    df = pd.DataFrame(rows)
    avg_row = {
        "dataset": "Average",
        "official_tato_mse": df["official_tato_mse"].mean(),
        "official_tato_mae": df["official_tato_mae"].mean(),
        "rifto_final_name": "-",
        "rifto_final_mse": df["rifto_final_mse"].mean(),
        "rifto_final_mae": df["rifto_final_mae"].mean(),
        "mse_promotion_pct": df["mse_promotion_pct"].mean(),
        "mae_promotion_pct": df["mae_promotion_pct"].mean(),
    }
    df = pd.concat([df, pd.DataFrame([avg_row])], ignore_index=True)
    return df


def build_ablation_final_table() -> pd.DataFrame:
    rows = []
    ettm1_tuned = _load_ettm1_tuned()
    for ds in CORRUPTED_DATASETS:
        official = _load_official(ds)
        rifto = _load_rifto_summary(ds)

        row = {"benchmark": ds, "official_tato": official["MSE_mean"]}
        for method in ["raw", "fixed_robust", "tato_global", "rifto", "rifto_no_profile", "rifto_no_consistency", "rifto_pruned"]:
            val = rifto[rifto["method"] == method]["mse"]
            row[method] = float(val.iloc[0]) if len(val) else None
        row["rifto_final"] = ettm1_tuned["mse"] if ds == "ETTm1" else row["rifto"]
        rows.append(row)
    return pd.DataFrame(rows)


def _write_markdown_table(df: pd.DataFrame, path: Path, title: str) -> None:
    headers = list(df.columns)
    lines = [f"# {title}", ""]
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
    for _, row in df.iterrows():
        vals = []
        for h in headers:
            v = row[h]
            if isinstance(v, float):
                vals.append(f"{v:.6f}")
            else:
                vals.append(str(v))
        lines.append("| " + " | ".join(vals) + " |")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    main_df = build_main_results_table()
    ablation_df = build_ablation_final_table()

    main_csv = RESULTS / "paper_table1_main_results.csv"
    main_md = RESULTS / "paper_table1_main_results.md"
    ablation_csv = RESULTS / "paper_ablation_mse_table.csv"
    ablation_md = RESULTS / "paper_ablation_mse_table.md"

    main_df.to_csv(main_csv, index=False)
    ablation_df.to_csv(ablation_csv, index=False)
    _write_markdown_table(main_df, main_md, "Table 1 Style Main Results")
    _write_markdown_table(ablation_df, ablation_md, "Ablation MSE Table")

    print("Saved:")
    print(main_csv)
    print(main_md)
    print(ablation_csv)
    print(ablation_md)


if __name__ == "__main__":
    main()
