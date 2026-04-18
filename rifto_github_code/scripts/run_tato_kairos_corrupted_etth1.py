from __future__ import annotations

from pathlib import Path
import argparse
import json
import os
import sys

ROOT = Path(__file__).resolve().parents[1]
TATO_ROOT = ROOT.parent / "TATO"

sys.path.insert(0, str(TATO_ROOT))

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler


class ArrayWindowDataset(Dataset):
    def __init__(self, contexts: np.ndarray, targets: np.ndarray):
        self.contexts = contexts.astype(np.float32)
        self.targets = targets.astype(np.float32)

    def __len__(self):
        return len(self.contexts)

    def __getitem__(self, idx):
        return idx, self.contexts[idx][:, None], self.targets[idx][:, None]


def _bad_metric_dict() -> dict:
    keys = [
        "MSE_mean", "MAE_mean", "RMSE_mean", "MAPE_mean", "MSPE_mean",
        "MSE_std", "MAE_std", "RMSE_std", "MAPE_std", "MSPE_std",
        "MSE_median", "MAE_median", "RMSE_median", "MAPE_median", "MSPE_median",
        "MSE_iqr", "MAE_iqr", "RMSE_iqr", "MAPE_iqr", "MSPE_iqr",
        "MSE_max", "MAE_max", "RMSE_max", "MAPE_max", "MSPE_max",
        "MSE_min", "MAE_min", "RMSE_min", "MAPE_min", "MSPE_min",
    ]
    return {k: float("inf") for k in keys}


def _load_shared(dataset_name: str):
    path = ROOT / "data" / f"{dataset_name.lower()}_full_corrupted_shared.npz"
    data = np.load(path)

    train_scaler = StandardScaler()
    train_scaler.mean_ = data["train_scaler_center"].reshape(-1)
    train_scaler.scale_ = data["train_scaler_scale"].reshape(-1)
    train_scaler.var_ = train_scaler.scale_ ** 2
    train_scaler.n_features_in_ = 1

    test_scaler = StandardScaler()
    test_scaler.mean_ = data["test_scaler_center"].reshape(-1)
    test_scaler.scale_ = data["test_scaler_scale"].reshape(-1)
    test_scaler.var_ = test_scaler.scale_ ** 2
    test_scaler.n_features_in_ = 1

    return {
        "train_contexts": data["train_contexts"],
        "train_targets": data["train_targets"],
        "test_contexts": data["test_contexts"],
        "test_targets": data["test_targets"],
        "train_scaler": train_scaler,
        "test_scaler": test_scaler,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="ETTh1")
    parser.add_argument("--pred_len", type=int, default=96)
    parser.add_argument("--patch_len", type=int, default=96)
    parser.add_argument("--train_trials", type=int, default=18)
    parser.add_argument("--search_samples", type=int, default=64)
    args = parser.parse_args()

    os.chdir(TATO_ROOT)
    from tuner.tuner_factory import TunerFactory
    from pipeline.pipeline_factory import PipelineFactory
    from model.model_factory import ModelFactory
    from utils.metrics import cal_metric_stat, set_seed
    from utils.tools import topk_by_wrank, pareto_select

    shared = _load_shared(args.dataset)
    transformation_names = ['trimmer', 'inputer', 'denoiser', 'warper', 'differentiator', 'normalizer', 'sampler', 'aligner']
    ori_param = {
        'inference_mode': 'infer1',
        'clip_factor': 'none',
        'trimmer_seq_l': 7,
        'inputer_detect_method': 'none',
        'inputer_fill_method': 'linear_interpolate',
        'denoiser_method': 'none',
        'warper_method': 'none',
        'differentiator_n': 0,
        'normalizer_method': 'none',
        'normalizer_mode': 'input',
        'sampler_factor': 1,
        'aligner_mode': 'none',
        'aligner_method': 'edge_pad'
    }

    device = "cuda:0"
    model_name = "Kairos-10m"
    patch_len = args.patch_len
    pred_len = args.pred_len
    save_dir = ROOT / "results" / f"official_tato_kairos_corrupted_{args.dataset.lower()}"
    save_dir.mkdir(parents=True, exist_ok=True)

    set_seed(42)
    distribution = TunerFactory.build_search_space(transformation_names, patch_len)
    model = ModelFactory.load_model(model_name, device=device)

    train_loader = DataLoader(ArrayWindowDataset(shared["train_contexts"], shared["train_targets"]), batch_size=64)
    test_loader = DataLoader(ArrayWindowDataset(shared["test_contexts"], shared["test_targets"]), batch_size=256)
    configs = {'patch_len': patch_len, 'pred_len': pred_len, 'data_patch_len': patch_len, 'model_patch_len': patch_len}

    train_results = {}
    tuner = TunerFactory.build_optuna_tuner(enqueue_param_dicts=[ori_param], seed=42)

    for i in range(args.train_trials):
        trial = tuner.pick_trial(distribution, {})
        try:
            pipeline = PipelineFactory.build_trial_pipeline_by_transformation_names(
                trial, model, transformation_names, configs, None, 'train'
            )
            metric = pipeline.evaluate(train_loader, shared["train_scaler"])
            avg_metrics = {k: float(np.mean(v)) for k, v in metric.items()}
            all_metric = cal_metric_stat(metric, ['mean', 'std', 'median', 'iqr', 'max', 'min'])
            tuner.tell(trial, avg_metrics['MSE'])
            train_results[str(trial.params)] = all_metric
        except Exception as e:
            print(f"[TRAIN] invalid trial skipped: {trial.params}\n  reason: {e}")
            tuner.tell(trial, float("inf"))
            train_results[str(trial.params)] = _bad_metric_dict()

    metric_weight_dict = {'MSE_mean': 3, 'MAE_mean': 2, 'RMSE_mean': 1, 'MAPE_mean': 1, 'MSPE_mean': 1}
    topk_param_list = pareto_select(train_results, metric_weight_dict, top_k=6, save_dir=str(save_dir), mode='train', save=False)

    val_param_list = topk_param_list if ori_param in topk_param_list else [ori_param] + topk_param_list
    tuner = TunerFactory.build_optuna_tuner(enqueue_param_dicts=val_param_list, seed=42)
    val_results = {}
    for i in range(len(val_param_list)):
        trial = tuner.pick_trial(distribution)
        try:
            pipeline = PipelineFactory.build_trial_pipeline_by_transformation_names(
                trial, model, transformation_names, configs, None, 'val'
            )
            metric = pipeline.evaluate(train_loader, shared["train_scaler"])
            avg_metrics = {k: float(np.mean(v)) for k, v in metric.items()}
            all_metric = cal_metric_stat(metric, ['mean', 'std', 'median', 'iqr', 'max', 'min'])
            tuner.tell(trial, avg_metrics['MSE'])
            val_results[str(trial.params)] = all_metric
        except Exception as e:
            print(f"[VAL] invalid trial skipped: {trial.params}\n  reason: {e}")
            tuner.tell(trial, float("inf"))
            val_results[str(trial.params)] = _bad_metric_dict()

    metric_weight_dict = {'MSE_mean': 9, 'MAE_mean': 6, 'RMSE_mean': 3, 'MSE_median': 6, 'MAE_median': 4, 'RMSE_median': 2}
    top_param_list = topk_by_wrank(val_results, metric_weight_dict, top_k=len(val_param_list), save_dir=str(save_dir), mode='val', save=False)

    tuner = TunerFactory.build_optuna_tuner(enqueue_param_dicts=[ori_param] + top_param_list, mode='test', seed=42)
    test_results = []
    for i in range(len(top_param_list) + 1):
        trial = tuner.pick_trial(distribution)
        try:
            pipeline = PipelineFactory.build_trial_pipeline_by_transformation_names(
                trial, model, transformation_names, configs, None, 'test'
            )
            metric = pipeline.evaluate(test_loader, shared["test_scaler"])
            avg_metrics = {k: float(np.mean(v)) for k, v in metric.items()}
            all_metric = cal_metric_stat(metric, ['mean', 'std', 'median', 'iqr', 'max', 'min'])
            tuner.tell(trial, avg_metrics['MSE'])
            test_results.append({"params": trial.params, "metrics": all_metric})
        except Exception as e:
            print(f"[TEST] invalid trial skipped: {trial.params}\n  reason: {e}")
            tuner.tell(trial, float("inf"))
            test_results.append({"params": trial.params, "metrics": _bad_metric_dict()})

    rows = []
    for idx, item in enumerate(test_results, 1):
        row = {"rank": idx}
        row.update(item["params"])
        row.update(item["metrics"])
        rows.append(row)
    df = pd.DataFrame(rows).sort_values("MSE_mean", ascending=True)
    df.to_csv(save_dir / "test_rank.csv", index=False)

    best = df.iloc[0].to_dict()
    best["dataset"] = args.dataset
    with open(save_dir / "best.json", "w", encoding="utf-8") as f:
        json.dump(best, f, indent=2, ensure_ascii=False)

    print(df[["rank", "MSE_mean", "MAE_mean", "RMSE_mean"]].head(8).to_string(index=False))
    print(f"\nSaved official TATO corrupted results to: {save_dir}")


if __name__ == "__main__":
    main()
