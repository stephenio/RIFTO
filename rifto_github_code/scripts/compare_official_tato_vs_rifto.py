from pathlib import Path
import json

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
TATO_TEST_RANK = (
    ROOT.parent
    / "TATO"
    / "results_kairos"
    / "SD-0-P-18-S-64-topk-6"
    / "Kairos-10m"
    / "ETTh1"
    / "pred_96"
    / "test_rank.csv"
)
RIFTO_SUMMARY = ROOT / "results" / "etth1_full_tato_split" / "summary.csv"
RIFTO_DETAILS = ROOT / "results" / "etth1_full_tato_split" / "details.json"
OUT_MD = ROOT / "results" / "compare_clean_full_etth1.md"


def main() -> None:
    tato = pd.read_csv(TATO_TEST_RANK)
    tato_best_mse = tato.loc[tato["MSE_mean"].idxmin()].to_dict()
    tato_best_rank = tato.loc[tato["final_rank"].idxmin()].to_dict()

    rifto = pd.read_csv(RIFTO_SUMMARY)
    rifto_best = rifto.iloc[0].to_dict()

    with open(RIFTO_DETAILS, "r", encoding="utf-8") as f:
        rifto_details = json.load(f)

    lines = [
        "# Clean ETTh1 Comparison",
        "",
        "This report compares the official `TATO + Kairos-10m` run against the current `RIFTO` full ETTh1 benchmark.",
        "",
        "## Official TATO",
        "",
        f"- Best by `MSE_mean`: `{tato_best_mse['MSE_mean']:.6f}`",
        f"- Best by `final_rank`: `{tato_best_rank['MSE_mean']:.6f}`",
        f"- Best-rank configuration: `{ {k: tato_best_rank[k] for k in ['trimmer_seq_l','inputer_detect_method','denoiser_method','warper_method','differentiator_n','normalizer_method','sampler_factor','aligner_mode']} }`",
        "",
        "## Current RIFTO",
        "",
        f"- Best method in clean full benchmark: `{rifto_best['method']}`",
        f"- MSE: `{rifto_best['mse']:.6f}`",
        f"- MAE: `{rifto_best['mae']:.6f}`",
        f"- SMAPE: `{rifto_best['smape']:.6f}`",
        "",
        "## RIFTO method details",
        "",
        "```json",
        json.dumps(rifto_details.get("rifto", {}), indent=2, ensure_ascii=False),
        "```",
    ]

    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved comparison report to: {OUT_MD}")


if __name__ == "__main__":
    main()
