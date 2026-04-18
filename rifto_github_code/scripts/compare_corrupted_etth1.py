from pathlib import Path
import json

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OFFICIAL = ROOT / "results" / "official_tato_kairos_corrupted_etth1" / "best.json"
RIFTO_SUMMARY = ROOT / "results" / "rifto_corrupted_etth1" / "summary.csv"
RIFTO_DETAILS = ROOT / "results" / "rifto_corrupted_etth1" / "details.json"
OUT = ROOT / "results" / "compare_corrupted_etth1.md"


def main() -> None:
    with open(OFFICIAL, "r", encoding="utf-8") as f:
        official = json.load(f)
    with open(RIFTO_DETAILS, "r", encoding="utf-8") as f:
        rifto_details = json.load(f)
    rifto_table = pd.read_csv(RIFTO_SUMMARY)
    rifto_row = rifto_table[rifto_table["method"] == "rifto"].iloc[0].to_dict()

    mse_gain = (official["MSE_mean"] - rifto_row["mse"]) / official["MSE_mean"] * 100.0
    mae_gain = (official["MAE_mean"] - rifto_row["mae"]) / official["MAE_mean"] * 100.0

    lines = [
        "# Corrupted ETTh1 Comparison",
        "",
        "## Official TATO + Kairos-10m",
        "",
        f"- MSE: `{official['MSE_mean']:.6f}`",
        f"- MAE: `{official['MAE_mean']:.6f}`",
        "",
        "## RIFTO",
        "",
        f"- MSE: `{rifto_row['mse']:.6f}`",
        f"- MAE: `{rifto_row['mae']:.6f}`",
        f"- Relative MSE improvement over official TATO: `{mse_gain:.2f}%`",
        f"- Relative MAE improvement over official TATO: `{mae_gain:.2f}%`",
        "",
        "## RIFTO details",
        "",
        "```json",
        json.dumps(rifto_details.get("rifto", {}), indent=2, ensure_ascii=False),
        "```",
    ]
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved report to: {OUT}")


if __name__ == "__main__":
    main()
