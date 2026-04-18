from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def _gain_vs_official(official: float, value: float) -> float:
    return (official - value) / official * 100.0


def main() -> None:
    df = pd.read_csv(RESULTS / "paper_ablation_mse_table.csv")
    df = df[df["benchmark"].isin(["ETTh1", "ETTh2", "ETTm1", "Weather"])].copy()

    method_cols = [
        ("fixed_robust", "Fixed robust"),
        ("tato_global", "Global anchor"),
        ("rifto", "RIFTO (generic)"),
        ("rifto_final", "RIFTO-final"),
    ]

    gain_matrix = np.asarray(
        [
            [_gain_vs_official(float(row["official_tato"]), float(row[col])) for col, _ in method_cols]
            for _, row in df.iterrows()
        ],
        dtype=float,
    )

    spreads = gain_matrix.max(axis=1) - gain_matrix.min(axis=1)
    best_labels = [method_cols[idx][1] for idx in gain_matrix.argmax(axis=1)]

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

    fig, axes = plt.subplots(1, 2, figsize=(14.0, 4.7), gridspec_kw={"width_ratios": [1.25, 1.0]})
    fig.subplots_adjust(bottom=0.20, top=0.88, wspace=0.28)

    # Panel (a): annotated heatmap so small nonzero differences remain visible.
    ax = axes[0]
    vmax = float(np.max(np.abs(gain_matrix)))
    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)
    im = ax.imshow(gain_matrix, cmap="RdYlGn", norm=norm, aspect="auto")
    ax.set_xticks(np.arange(len(method_cols)))
    ax.set_xticklabels([label for _, label in method_cols], rotation=12, ha="right")
    ax.set_yticks(np.arange(len(df)))
    ax.set_yticklabels(df["benchmark"].tolist())
    ax.set_title("(a) Gain matrix against aligned baseline", loc="left", fontweight="bold")

    for i in range(gain_matrix.shape[0]):
        for j in range(gain_matrix.shape[1]):
            val = gain_matrix[i, j]
            ax.text(
                j,
                i,
                f"{val:+.2f}",
                ha="center",
                va="center",
                fontsize=9.2,
                color="#1f2933" if abs(val) < 9.0 else "white",
                fontweight="bold" if j == gain_matrix[i].argmax() else "normal",
            )

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label("MSE gain vs aligned baseline (%)")
    ax.text(
        0.01,
        -0.18,
        "Annotated cells make the small but nonzero differences on ETTh1/ETTh2/Weather visible,\n"
        "while also showing that ETTm1 is the only dataset where the final branch changes the outcome.",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=8.5,
        color="#52606d",
    )

    # Panel (b): anchor sensitivity summary with explicit values.
    ax = axes[1]
    bars = ax.bar(df["benchmark"], spreads, color="#8ecae6", edgecolor="#4b6b88", width=0.62)
    ax.set_ylabel("Anchor sensitivity (best - worst gain, %)")
    ax.set_title("(b) Sensitivity spread by dataset", loc="left", fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.22)
    ax.set_axisbelow(True)
    for bar, spread, label in zip(bars, spreads, best_labels):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(0.08, 0.03 * max(spreads)),
            f"{spread:.2f}\nbest: {label}",
            ha="center",
            va="bottom",
            fontsize=8.2,
            color="#52606d",
        )
    ax.text(
        0.98,
        0.93,
        "ETTm1 stands out because the trimmed-clip final branch\nadds a real regime-specific benefit there; the other benchmarks\nare already well served by simpler fixed anchors.",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=8.2,
        color="#52606d",
        bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor="#d9d9d9", alpha=0.92),
    )

    out_png = RESULTS / "figure4_scalability.png"
    out_pdf = RESULTS / "figure4_scalability.pdf"
    fig.savefig(out_png, dpi=220, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_png}")
    print(f"Saved: {out_pdf}")


if __name__ == "__main__":
    main()
