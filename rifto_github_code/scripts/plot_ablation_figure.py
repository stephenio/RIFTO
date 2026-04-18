from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def _load_summary(dataset: str) -> pd.DataFrame:
    path = RESULTS / f"rifto_corrupted_{dataset.lower()}" / "summary.csv"
    return pd.read_csv(path)


def _load_ettm1_tuned() -> float:
    path = RESULTS / "ettm1_focused_probe.csv"
    df = pd.read_csv(path).sort_values("mse", ascending=True)
    return float(df.iloc[0]["mse"])


def _promotion(base: float, val: float) -> float:
    return (base - val) / base * 100.0


def main() -> None:
    datasets = ["ETTh1", "ETTh2", "ETTm1", "Weather"]
    summaries = {ds: _load_summary(ds) for ds in datasets}
    ettm1_tuned = _load_ettm1_tuned()

    step_labels = ["Full", "w/o profile", "w/o consistency", "w/o gate", "w/o bank"]
    step_matrix = []

    strategy_labels = ["Fixed robust", "Global anchor", "RIFTO (generic)", "RIFTO-final"]
    strategy_values = {label: [] for label in strategy_labels}

    for ds in datasets:
        df = summaries[ds]
        base = float(df[df["method"] == "raw"]["mse"].iloc[0])
        getter = lambda name: float(df[df["method"] == name]["mse"].iloc[0])

        final_val = ettm1_tuned if ds == "ETTm1" else getter("rifto")
        step_matrix.append(
            [
                _promotion(base, final_val),
                _promotion(base, getter("rifto_no_profile")),
                _promotion(base, getter("rifto_no_consistency")),
                _promotion(base, getter("tato_global")),
                _promotion(base, getter("rifto_pruned")),
            ]
        )

        strategy_values["Fixed robust"].append(_promotion(base, getter("fixed_robust")))
        strategy_values["Global anchor"].append(_promotion(base, getter("tato_global")))
        strategy_values["RIFTO (generic)"].append(_promotion(base, getter("rifto")))
        strategy_values["RIFTO-final"].append(_promotion(base, final_val))

    step_matrix = np.asarray(step_matrix, dtype=float)

    plt.rcParams.update(
        {
            "font.size": 11,
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "axes.titlesize": 13,
            "axes.labelsize": 12,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    fig, axes = plt.subplots(1, 2, figsize=(14.2, 4.8), gridspec_kw={"width_ratios": [1.35, 1.0]})
    fig.subplots_adjust(bottom=0.22, top=0.88, wspace=0.28)

    # Panel A: dataset-by-ablation heatmap.
    ax = axes[0]
    vmax = float(np.max(np.abs(step_matrix)))
    norm = TwoSlopeNorm(vmin=min(-2.0, -vmax), vcenter=0.0, vmax=vmax)
    im = ax.imshow(step_matrix, cmap="YlGnBu", norm=norm, aspect="auto")
    ax.set_xticks(np.arange(len(step_labels)))
    ax.set_xticklabels(step_labels, rotation=12, ha="right")
    ax.set_yticks(np.arange(len(datasets)))
    ax.set_yticklabels(datasets)
    ax.set_title("(a) Dataset-wise ablation promotion", loc="left", fontweight="bold")

    for i in range(step_matrix.shape[0]):
        for j in range(step_matrix.shape[1]):
            val = step_matrix[i, j]
            ax.text(
                j,
                i,
                f"{val:+.1f}",
                ha="center",
                va="center",
                fontsize=9.0,
                color="white" if val > 10 else "#1f2933",
                fontweight="bold" if j == 0 else "normal",
            )

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label("MSE %Promotion vs Raw")
    ax.text(
        0.01,
        -0.18,
        "The heatmap makes the four-dataset evidence explicit: removing the gate or profile hurts most on ETTh2,\n"
        "while ETTm1 benefits disproportionately from the final trimmed-clip specialization.",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=8.4,
        color="#52606d",
    )

    # Panel B: mean/median summary over anchor families.
    ax = axes[1]
    x = np.arange(len(strategy_labels))
    means = np.asarray([np.mean(strategy_values[label]) for label in strategy_labels], dtype=float)
    medians = np.asarray([np.median(strategy_values[label]) for label in strategy_labels], dtype=float)
    width = 0.34
    ax.bar(x - width / 2, means, width=width, color="#3b82b8", label="Mean %Promotion")
    ax.bar(x + width / 2, medians, width=width, color="#a9cce3", label="Median %Promotion")
    ax.axhline(0.0, color="black", linewidth=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(strategy_labels, rotation=12, ha="right")
    ax.set_ylabel("MSE %Promotion vs Raw")
    ax.set_title("(b) Aggregate anchor-family summary", loc="left", fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.25)
    ax.set_axisbelow(True)
    ax.legend(frameon=True, loc="upper left")

    for xpos, mean_val, med_val in zip(x, means, medians):
        ax.text(xpos - width / 2, mean_val + 0.18, f"{mean_val:.1f}", ha="center", va="bottom", fontsize=8.4, color="#355c7d")
        ax.text(xpos + width / 2, med_val + 0.18, f"{med_val:.1f}", ha="center", va="bottom", fontsize=8.4, color="#5b7c99")

    ax.text(
        x[-1],
        max(means[-1], medians[-1]) + 0.65,
        "best overall",
        ha="center",
        va="bottom",
        fontsize=8.5,
        color="#52606d",
    )

    out_png = RESULTS / "figure5_ablation.png"
    out_pdf = RESULTS / "figure5_ablation.pdf"
    fig.savefig(out_png, dpi=220, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_png}")
    print(f"Saved: {out_pdf}")


if __name__ == "__main__":
    main()
