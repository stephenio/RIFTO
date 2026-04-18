from pathlib import Path
import json
import os
import sys
import types

ROOT = Path(__file__).resolve().parents[1]
KAIROS_ROOT = ROOT.parent / "Kairos"
TATO_ROOT = ROOT.parent / "TATO"

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(KAIROS_ROOT))
sys.path.insert(0, str(TATO_ROOT))

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset, DataLoader
import torch

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"

from rifto.backbones import KairosConfig, KairosForecaster
from rifto.transforms import PipelineSpec, TransformPipeline


class ArrayWindowDataset(Dataset):
    def __init__(self, contexts: np.ndarray, targets: np.ndarray):
        self.contexts = contexts.astype(np.float32)
        self.targets = targets.astype(np.float32)

    def __len__(self):
        return len(self.contexts)

    def __getitem__(self, idx):
        return idx, self.contexts[idx][:, None], self.targets[idx][:, None]


def _load_shared(dataset_name: str):
    path = ROOT / "data" / f"{dataset_name.lower()}_full_corrupted_shared.npz"
    data = np.load(path)
    scaler = StandardScaler()
    scaler.mean_ = data["test_scaler_center"].reshape(-1)
    scaler.scale_ = data["test_scaler_scale"].reshape(-1)
    scaler.var_ = scaler.scale_ ** 2
    scaler.n_features_in_ = 1
    return data, scaler


def _scaled(x: np.ndarray, scaler: StandardScaler) -> np.ndarray:
    return scaler.transform(x.reshape(-1, 1)).reshape(x.shape)


def _official_best_params(dataset: str) -> dict:
    path = ROOT / "results" / f"official_tato_kairos_corrupted_{dataset.lower()}" / "best.json"
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _rifto_final_spec(dataset: str) -> PipelineSpec:
    if dataset == "ETTm1":
        return PipelineSpec("none", "none", "none", 0, "none", trim_len=960, clip_factor=0.20)

    path = ROOT / "results" / f"rifto_corrupted_{dataset.lower()}" / "details.json"
    with open(path, "r", encoding="utf-8") as f:
        details = json.load(f)["rifto"]
    spec = details["selected_global_spec"]
    return PipelineSpec(
        spec["missing"],
        spec["outlier"],
        spec["smooth"],
        int(spec["diff"]),
        spec["norm"],
        trim_len=int(spec.get("trim_len", 0)),
        clip_factor=float(spec.get("clip_factor", -1.0)),
    )


def _predict_official(dataset: str, max_windows: int):
    os.chdir(TATO_ROOT)
    from model.model_factory import ModelFactory
    from pipeline.pipeline_factory import PipelineFactory

    params = _official_best_params(dataset)
    data, scaler = _load_shared(dataset)
    contexts = data["test_contexts"][:max_windows]
    targets = data["test_targets"][:max_windows]

    model = ModelFactory.load_model("Kairos-10m", device=DEVICE)
    fake_trial = types.SimpleNamespace(params={k: v for k, v in params.items() if k in {
        "inference_mode","clip_factor","trimmer_seq_l","inputer_detect_method","inputer_fill_method",
        "denoiser_method","warper_method","differentiator_n","normalizer_method","normalizer_mode",
        "sampler_factor","aligner_mode","aligner_method"
    }})
    pipeline = PipelineFactory.build_trial_pipeline_by_transformation_names(
        fake_trial,
        model,
        ['trimmer', 'inputer', 'denoiser', 'warper', 'differentiator', 'normalizer', 'sampler', 'aligner'],
        {'patch_len': 96, 'pred_len': 96, 'data_patch_len': 96, 'model_patch_len': 96},
        None,
        'test',
    )
    loader = DataLoader(ArrayWindowDataset(contexts, targets), batch_size=32)
    pred, label = pipeline.predict(loader, scaler)
    mae = np.mean(np.abs(pred - label), axis=(1, 2))
    return mae


def _predict_rifto(dataset: str, max_windows: int):
    data, scaler = _load_shared(dataset)
    contexts = data["test_contexts"][:max_windows]
    targets = data["test_targets"][:max_windows]
    spec = _rifto_final_spec(dataset)
    model = KairosForecaster(KairosConfig(batch_size=8 if DEVICE == "cpu" else 32, device=DEVICE))

    preds = []
    for start in range(0, len(contexts), 32):
        batch = contexts[start : start + 32]
        batch_preds = []
        for x in batch:
            pipe = TransformPipeline(spec)
            z = pipe.transform_context(x)
            p = model.forecast(z[None, :, None], pred_len=targets.shape[1])[0, :, 0]
            batch_preds.append(pipe.invert_forecast(p))
        preds.append(np.asarray(batch_preds, dtype=np.float32))
    pred = np.concatenate(preds, axis=0)
    pred = _scaled(pred, scaler)
    label = _scaled(targets, scaler)
    mae = np.mean(np.abs(pred - label), axis=1)
    return mae


def _summary_stats(x: np.ndarray) -> tuple[float, float, float]:
    return float(np.mean(x)), float(np.median(x)), float(np.percentile(x, 90))


def main() -> None:
    tasks = [
        ("ETTh1", 2785),
        ("ETTm1", 3000),
        ("Weather", 3000),
    ]

    plt.rcParams.update({
        "font.size": 11,
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "axes.titlesize": 13,
        "axes.labelsize": 12,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    fig, axes = plt.subplots(1, 3, figsize=(14.8, 4.6))
    fig.subplots_adjust(wspace=0.18, bottom=0.18, top=0.84)

    for idx, (ax, (dataset, max_windows)) in enumerate(zip(axes, tasks)):
        print(f"Running error distribution task: {dataset} (max_windows={max_windows})", flush=True)
        official_mae = _predict_official(dataset, max_windows=max_windows)
        rifto_mae = _predict_rifto(dataset, max_windows=max_windows)

        bins = np.linspace(
            min(float(np.min(official_mae)), float(np.min(rifto_mae))),
            max(float(np.max(official_mae)), float(np.max(rifto_mae))),
            28,
        )
        ax.hist(official_mae, bins=bins, alpha=0.48, label="Official TATO", color="#d9a441", edgecolor="none")
        ax.hist(rifto_mae, bins=bins, alpha=0.48, label="RIFTO", color="#2b9348", edgecolor="none")

        off_mean, off_med, off_p90 = _summary_stats(official_mae)
        rif_mean, rif_med, rif_p90 = _summary_stats(rifto_mae)
        ax.axvline(off_mean, color="#c17d11", linestyle="--", linewidth=1.2)
        ax.axvline(rif_mean, color="#1f7a3f", linestyle="--", linewidth=1.2)

        ax.set_title(f"({chr(97 + idx)}) {dataset}", loc="left", fontweight="bold")
        ax.set_xlabel("Window MAE")
        ax.set_ylabel("Window count")
        ax.grid(axis="y", linestyle="--", alpha=0.22)

        delta_mean = (off_mean - rif_mean) / off_mean * 100.0
        ax.text(
            0.97,
            0.95,
            f"mean: {off_mean:.3f} ->{rif_mean:.3f}\n"
            f"median: {off_med:.3f} ->{rif_med:.3f}\n"
            f"p90: {off_p90:.3f} ->{rif_p90:.3f}\n"
            f"mean gain: {delta_mean:.1f}%",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=7.9,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#d9d9d9", alpha=0.9),
        )
    handles = [
        Patch(facecolor="#d9a441", edgecolor="none", alpha=0.48, label="Aligned baseline histogram"),
        Patch(facecolor="#2b9348", edgecolor="none", alpha=0.48, label="RIFTO histogram"),
        Line2D([0], [0], color="#c17d11", linestyle="--", linewidth=1.2, label="Aligned baseline mean"),
        Line2D([0], [0], color="#1f7a3f", linestyle="--", linewidth=1.2, label="RIFTO mean"),
    ]
    fig.legend(handles=handles, ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 0.99))
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.90))
    out_png = ROOT / "results" / "figure3_error_distribution.png"
    out_pdf = ROOT / "results" / "figure3_error_distribution.pdf"
    fig.savefig(out_png, dpi=220, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_png}")
    print(f"Saved: {out_pdf}")


if __name__ == "__main__":
    main()



