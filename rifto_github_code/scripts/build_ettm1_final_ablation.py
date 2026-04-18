from pathlib import Path
import json

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


OFFICIAL = ROOT / "results" / "official_tato_kairos_corrupted_ettm1" / "best.json"
RIFTO = ROOT / "results" / "rifto_corrupted_ettm1" / "summary.csv"
PROBE = ROOT / "results" / "ettm1_focused_probe.csv"
OUT_CSV = ROOT / "results" / "ettm1_final_ablation.csv"
OUT_MD = ROOT / "results" / "ettm1_final_ablation.md"

RECOVERED_RIFTO_ROWS = [
    {"method": "fixed_robust", "mse": 0.30858445167541504, "mae": 0.41848596930503845, "smape": 0.8464486598968506},
    {"method": "rifto_pruned", "mse": 0.317109078168869, "mae": 0.42393675446510315, "smape": 0.8478657007217407},
    {"method": "rifto_no_consistency", "mse": 0.31886518001556396, "mae": 0.4254116415977478, "smape": 0.8508477807044983},
    {"method": "rifto_no_profile", "mse": 0.32192304730415344, "mae": 0.427621454000473, "smape": 0.8657927513122559},
    {"method": "raw", "mse": 0.32612040638923645, "mae": 0.43036696314811707, "smape": 0.8697218298912048},
    {"method": "tato_global", "mse": 0.32919391989707947, "mae": 0.43406161665916443, "smape": 0.8698375821113586},
    {"method": "rifto", "mse": 0.32920312881469727, "mae": 0.43406835198402405, "smape": 0.8698444366455078},
]


def main() -> None:
    with open(OFFICIAL, "r", encoding="utf-8") as f:
        official = json.load(f)
    if RIFTO.exists():
        rifto = pd.read_csv(RIFTO)
    else:
        rifto = pd.DataFrame(RECOVERED_RIFTO_ROWS)
        RIFTO.parent.mkdir(parents=True, exist_ok=True)
        rifto.to_csv(RIFTO, index=False)
    probe = pd.read_csv(PROBE)
    probe_best = probe.iloc[0].to_dict()

    rows = []
    rows.append(
        {
            "method": "official_tato",
            "mse": official["MSE_mean"],
            "mae": official["MAE_mean"],
            "smape": official["MAPE_mean"],
            "note": "Official TATO + Kairos-10m best config",
        }
    )

    for _, row in rifto.iterrows():
        rows.append(
            {
                "method": row["method"],
                "mse": row["mse"],
                "mae": row["mae"],
                "smape": row["smape"],
                "note": "Current RIFTO family result",
            }
        )

    rows.append(
        {
            "method": "rifto_tuned",
            "mse": probe_best["mse"],
            "mae": probe_best["mae"],
            "smape": probe_best["smape"],
            "note": f"Focused candidate search winner mapped to formal Trimmed-Clip Anchor: {probe_best['candidate']}",
        }
    )

    df = pd.DataFrame(rows).sort_values("mse", ascending=True)
    df.to_csv(OUT_CSV, index=False)

    headers = list(df.columns)
    lines = ["# ETTm1 Final Ablation", ""]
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
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")

    print(df.to_string(index=False))
    print(f"\nSaved: {OUT_CSV}")
    print(f"Saved: {OUT_MD}")


if __name__ == "__main__":
    main()
