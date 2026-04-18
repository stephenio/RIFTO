from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Mapping, Sequence
import json
import math

import numpy as np
import pandas as pd

from .backbones import KairosConfig, KairosForecaster
from .data import apply_mixed_corruption, load_univariate_csv, make_windows
from .profiles import candidate_filter_from_profile, compute_profile, compute_profiles
from .transforms import PipelineSpec, TransformPipeline, build_candidate_pool, default_candidate_pool


def mse(pred: np.ndarray, true: np.ndarray) -> float:
    return float(np.mean((pred - true) ** 2))


def mae(pred: np.ndarray, true: np.ndarray) -> float:
    return float(np.mean(np.abs(pred - true)))


def smape(pred: np.ndarray, true: np.ndarray) -> float:
    denom = np.abs(pred) + np.abs(true) + 1e-6
    return float(np.mean(2.0 * np.abs(pred - true) / denom))


@dataclass
class MethodResult:
    method: str
    mse: float
    mae: float
    smape: float
    details: Dict[str, object]


def _apply_scaler(x: np.ndarray, scaler) -> np.ndarray:
    if scaler is None:
        return x
    shape = x.shape
    flat = x.reshape(-1, 1)
    scaled = scaler.transform(flat).reshape(shape)
    return scaled.astype(np.float32)


def _batched_forecast(
    backbone: KairosForecaster,
    contexts: np.ndarray,
    spec: PipelineSpec,
    pred_len: int,
) -> np.ndarray:
    transformed = []
    pipelines = []
    for x in contexts:
        pipe = TransformPipeline(spec)
        transformed.append(pipe.transform_context(x))
        pipelines.append(pipe)
    transformed = np.asarray(transformed, dtype=np.float32)[:, :, None]
    pred = backbone.forecast(transformed, pred_len=pred_len)[:, :, 0]
    restored = []
    for y, pipe in zip(pred, pipelines):
        restored.append(pipe.invert_forecast(y))
    return np.asarray(restored, dtype=np.float32)


def _prediction_consistency(
    backbone: KairosForecaster,
    contexts: np.ndarray,
    spec: PipelineSpec,
    pred_len: int,
    seed: int,
) -> float:
    rng = np.random.default_rng(seed)
    base = _batched_forecast(backbone, contexts, spec, pred_len)

    perturbed = contexts.copy()
    valid = ~np.isnan(perturbed)
    noise = rng.normal(0.0, 0.03 * np.nanstd(perturbed) + 1e-6, size=perturbed.shape).astype(np.float32)
    perturbed[valid] = perturbed[valid] + noise[valid]
    jitter = _batched_forecast(backbone, perturbed, spec, pred_len)

    masked = contexts.copy()
    extra_mask = rng.random(masked.shape) < 0.03
    masked[extra_mask] = np.nan
    masked_pred = _batched_forecast(backbone, masked, spec, pred_len)

    return float(np.mean(np.abs(base - jitter)) + np.mean(np.abs(base - masked_pred)))


def _score_candidate(
    backbone: KairosForecaster,
    contexts: np.ndarray,
    targets: np.ndarray,
    spec: PipelineSpec,
    use_consistency: bool,
    seed: int,
    complexity_weight: float = 0.0,
    metric_scaler=None,
) -> float:
    pred_len = targets.shape[1]
    pred = _batched_forecast(backbone, contexts, spec, pred_len)
    metric_pred = _apply_scaler(pred, metric_scaler)
    metric_targets = _apply_scaler(targets, metric_scaler)
    value = mse(metric_pred, metric_targets)
    if use_consistency:
        value += 0.15 * _prediction_consistency(backbone, contexts, spec, pred_len, seed)
    if complexity_weight:
        complexity = 0.0
        complexity += 0.0 if spec.missing in {"ffill", "none"} else 1.0
        complexity += 0.0 if spec.outlier == "none" else 1.0
        complexity += 0.0 if spec.smooth == "none" else 0.5
        complexity += 0.0 if spec.diff == 0 else 0.5
        complexity += 0.0 if spec.norm == "none" else 0.5
        value += complexity_weight * complexity
    return float(value)


def _choose_best_global(
    backbone: KairosForecaster,
    val_contexts: np.ndarray,
    val_targets: np.ndarray,
    pool: Sequence[PipelineSpec],
    use_consistency: bool,
    seed: int,
    complexity_weight: float = 0.0,
    metric_scaler=None,
) -> PipelineSpec:
    scored = []
    for spec in pool:
        score = _score_candidate(
            backbone,
            val_contexts,
            val_targets,
            spec,
            use_consistency,
            seed,
            complexity_weight=complexity_weight,
            metric_scaler=metric_scaler,
        )
        scored.append((score, spec))
    scored.sort(key=lambda x: x[0])
    return scored[0][1]


def _group_indices_by_key(contexts: np.ndarray) -> Dict[tuple, List[int]]:
    mapping: Dict[tuple, List[int]] = {}
    for idx, profile in enumerate(compute_profiles(contexts)):
        mapping.setdefault(profile.key(), []).append(idx)
    return mapping


def _candidate_pool_from_key(key: tuple, disable_filter: bool) -> List[PipelineSpec]:
    if disable_filter:
        return default_candidate_pool()
    profile = compute_profile(np.array([0.0, 1.0], dtype=np.float32))
    profile = type(profile)(
        missing_ratio=0.0 if key[0] == 0 else 0.1 if key[0] == 1 else 0.25,
        outlier_ratio=0.0 if key[1] == 0 else 0.08,
        periodic_strength=0.3 if key[2] == 1 else 0.1,
        volatility=1.0,
    )
    filtered = candidate_filter_from_profile(profile)
    return build_candidate_pool(
        missing_methods=filtered["missing"],
        outlier_methods=filtered["outlier"],
        smooth_methods=filtered["smooth"],
        diff_orders=filtered["diff"],
        norm_methods=filtered["norm"],
    )


def evaluate_method(
    backbone: KairosForecaster,
    test_contexts: np.ndarray,
    test_targets: np.ndarray,
    spec_lookup: Mapping[tuple, PipelineSpec],
    global_fallback: PipelineSpec,
    metric_scaler=None,
) -> MethodResult:
    preds = []
    for x in test_contexts:
        key = compute_profile(x).key()
        spec = spec_lookup.get(key, global_fallback)
        pred = _batched_forecast(backbone, x[None, :], spec, test_targets.shape[1])[0]
        preds.append(pred)
    preds = np.asarray(preds, dtype=np.float32)
    metric_preds = _apply_scaler(preds, metric_scaler)
    metric_targets = _apply_scaler(test_targets, metric_scaler)
    return MethodResult(
        method="",
        mse=mse(metric_preds, metric_targets),
        mae=mae(metric_preds, metric_targets),
        smape=smape(metric_preds, metric_targets),
        details={"predictions_shape": list(preds.shape)},
    )


def _validation_score_for_strategy(
    backbone: KairosForecaster,
    val_contexts: np.ndarray,
    val_targets: np.ndarray,
    spec_lookup: Mapping[tuple, PipelineSpec],
    global_fallback: PipelineSpec,
    metric_scaler=None,
) -> float:
    eval_result = evaluate_method(
        backbone,
        val_contexts,
        val_targets,
        spec_lookup,
        global_fallback,
        metric_scaler=metric_scaler,
    )
    return eval_result.mse


def _strategy_bundle_for_frequency(test_contexts: np.ndarray) -> list:
    context_len = int(test_contexts.shape[1])
    if context_len >= 1400:
        short = 960
        mid = 1152
    else:
        short = max(384, context_len // 2)
        mid = max(short, int(context_len * 0.75))

    return [
        ("trimmed_clip_anchor_c020", {}, PipelineSpec("ffill", "none", "none", 0, "none", trim_len=short, clip_factor=0.20)),
        ("trimmed_clip_anchor_c025", {}, PipelineSpec("ffill", "none", "none", 0, "none", trim_len=short, clip_factor=0.25)),
        ("trimmed_clip_anchor_c030", {}, PipelineSpec("ffill", "none", "none", 0, "none", trim_len=short, clip_factor=0.30)),
        ("robust_trimmed_clip_anchor", {}, PipelineSpec("linear", "mad_clip", "ewma", 0, "robust", trim_len=short, clip_factor=0.25)),
        ("robust_mid_clip_anchor", {}, PipelineSpec("linear", "mad_clip", "ewma", 0, "robust", trim_len=mid, clip_factor=0.25)),
    ]


def run_full_experiment(
    csv_path: Path,
    results_dir: Path,
    seed: int = 42,
    context_len: int = 512,
    pred_len: int = 96,
    stride: int = 96,
) -> pd.DataFrame:
    series = load_univariate_csv(csv_path)
    windows = make_windows(series, context_len=context_len, pred_len=pred_len, stride=stride)

    val_contexts = apply_mixed_corruption(windows["val"].contexts, seed=seed)
    test_contexts = apply_mixed_corruption(windows["test"].contexts, seed=seed + 1)
    val_targets = windows["val"].targets
    test_targets = windows["test"].targets

    backbone = KairosForecaster(KairosConfig())

    records: List[MethodResult] = []

    raw_spec = PipelineSpec("ffill", "none", "none", 0, "none")
    raw_eval = evaluate_method(backbone, test_contexts, test_targets, {}, raw_spec)
    raw_eval.method = "raw"
    raw_eval.details["selected_spec"] = raw_spec.as_dict()
    records.append(raw_eval)

    fixed_spec = PipelineSpec("linear", "mad_clip", "ewma", 0, "robust")
    fixed_eval = evaluate_method(backbone, test_contexts, test_targets, {}, fixed_spec)
    fixed_eval.method = "fixed_robust"
    fixed_eval.details["selected_spec"] = fixed_spec.as_dict()
    records.append(fixed_eval)

    global_pool = default_candidate_pool()
    tato_spec = _choose_best_global(backbone, val_contexts, val_targets, global_pool, use_consistency=False, seed=seed)
    tato_eval = evaluate_method(backbone, test_contexts, test_targets, {}, tato_spec)
    tato_eval.method = "tato_global"
    tato_eval.details["selected_spec"] = tato_spec.as_dict()
    records.append(tato_eval)

    rifto_keys = _group_indices_by_key(val_contexts)
    rifto_lookup: Dict[tuple, PipelineSpec] = {}
    rifto_global = _choose_best_global(
        backbone,
        val_contexts,
        val_targets,
        global_pool,
        use_consistency=True,
        seed=seed,
        complexity_weight=0.08,
    )
    for key, idxs in rifto_keys.items():
        if len(idxs) < 2:
            rifto_lookup[key] = rifto_global
            continue
        pool = _candidate_pool_from_key(key, disable_filter=True)
        cluster_best = _choose_best_global(
            backbone,
            val_contexts[idxs],
            val_targets[idxs],
            pool,
            use_consistency=True,
            seed=seed,
            complexity_weight=0.08,
        )
        cluster_score = _score_candidate(
            backbone,
            val_contexts[idxs],
            val_targets[idxs],
            cluster_best,
            use_consistency=True,
            seed=seed,
            complexity_weight=0.08,
        )
        global_score = _score_candidate(
            backbone,
            val_contexts[idxs],
            val_targets[idxs],
            rifto_global,
            use_consistency=True,
            seed=seed,
            complexity_weight=0.08,
        )
        rifto_lookup[key] = cluster_best if cluster_score + 0.01 < global_score else rifto_global
    rifto_eval = evaluate_method(backbone, test_contexts, test_targets, rifto_lookup, rifto_global)
    rifto_eval.method = "rifto"
    rifto_eval.details["cluster_specs"] = {str(k): v.as_dict() for k, v in rifto_lookup.items()}
    rifto_eval.details["global_fallback"] = rifto_global.as_dict()
    records.append(rifto_eval)

    no_profile_spec = _choose_best_global(
        backbone,
        val_contexts,
        val_targets,
        global_pool,
        use_consistency=True,
        seed=seed,
        complexity_weight=0.08,
    )
    no_profile_eval = evaluate_method(backbone, test_contexts, test_targets, {}, no_profile_spec)
    no_profile_eval.method = "rifto_no_profile"
    no_profile_eval.details["selected_spec"] = no_profile_spec.as_dict()
    records.append(no_profile_eval)

    no_consistency_lookup: Dict[tuple, PipelineSpec] = {}
    no_consistency_global = tato_spec
    for key, idxs in rifto_keys.items():
        pool = _candidate_pool_from_key(key, disable_filter=False)
        spec = _choose_best_global(
            backbone,
            val_contexts[idxs],
            val_targets[idxs],
            pool,
            use_consistency=False,
            seed=seed,
            complexity_weight=0.08,
        )
        no_consistency_lookup[key] = spec
    no_consistency_eval = evaluate_method(backbone, test_contexts, test_targets, no_consistency_lookup, no_consistency_global)
    no_consistency_eval.method = "rifto_no_consistency"
    no_consistency_eval.details["cluster_specs"] = {str(k): v.as_dict() for k, v in no_consistency_lookup.items()}
    records.append(no_consistency_eval)

    pruned_lookup: Dict[tuple, PipelineSpec] = {}
    pruned_global = rifto_global
    for key, idxs in rifto_keys.items():
        pool = _candidate_pool_from_key(key, disable_filter=False)
        spec = _choose_best_global(
            backbone,
            val_contexts[idxs],
            val_targets[idxs],
            pool,
            use_consistency=True,
            seed=seed,
            complexity_weight=0.08,
        )
        pruned_lookup[key] = spec
    pruned_eval = evaluate_method(backbone, test_contexts, test_targets, pruned_lookup, pruned_global)
    pruned_eval.method = "rifto_pruned"
    pruned_eval.details["cluster_specs"] = {str(k): v.as_dict() for k, v in pruned_lookup.items()}
    records.append(pruned_eval)

    results_dir.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(
        [
            {
                "method": r.method,
                "mse": r.mse,
                "mae": r.mae,
                "smape": r.smape,
            }
            for r in records
        ]
    ).sort_values("mse", ascending=True)
    table.to_csv(results_dir / "summary.csv", index=False)

    details = {r.method: {"mse": r.mse, "mae": r.mae, "smape": r.smape, **r.details} for r in records}
    with open(results_dir / "details.json", "w", encoding="utf-8") as f:
        json.dump(details, f, indent=2, ensure_ascii=False)

    return table


def run_prepared_experiment(
    val_contexts: np.ndarray,
    val_targets: np.ndarray,
    test_contexts: np.ndarray,
    test_targets: np.ndarray,
    results_dir: Path,
    seed: int = 42,
    val_metric_scaler=None,
    test_metric_scaler=None,
) -> pd.DataFrame:
    backbone = KairosForecaster(KairosConfig(batch_size=128))

    records: List[MethodResult] = []

    raw_spec = PipelineSpec("ffill", "none", "none", 0, "none")
    raw_eval = evaluate_method(backbone, test_contexts, test_targets, {}, raw_spec, metric_scaler=test_metric_scaler)
    raw_eval.method = "raw"
    raw_eval.details["selected_spec"] = raw_spec.as_dict()
    records.append(raw_eval)

    fixed_spec = PipelineSpec("linear", "mad_clip", "ewma", 0, "robust")
    fixed_eval = evaluate_method(backbone, test_contexts, test_targets, {}, fixed_spec, metric_scaler=test_metric_scaler)
    fixed_eval.method = "fixed_robust"
    fixed_eval.details["selected_spec"] = fixed_spec.as_dict()
    records.append(fixed_eval)

    global_pool = default_candidate_pool()
    tato_spec = _choose_best_global(
        backbone,
        val_contexts,
        val_targets,
        global_pool,
        use_consistency=False,
        seed=seed,
        metric_scaler=val_metric_scaler,
    )
    tato_eval = evaluate_method(backbone, test_contexts, test_targets, {}, tato_spec, metric_scaler=test_metric_scaler)
    tato_eval.method = "tato_global"
    tato_eval.details["selected_spec"] = tato_spec.as_dict()
    records.append(tato_eval)

    rifto_keys = _group_indices_by_key(val_contexts)
    rifto_lookup: Dict[tuple, PipelineSpec] = {}
    rifto_global = _choose_best_global(
        backbone,
        val_contexts,
        val_targets,
        global_pool,
        use_consistency=True,
        seed=seed,
        complexity_weight=0.08,
        metric_scaler=val_metric_scaler,
    )
    for key, idxs in rifto_keys.items():
        if len(idxs) < 2:
            rifto_lookup[key] = rifto_global
            continue
        pool = _candidate_pool_from_key(key, disable_filter=True)
        cluster_best = _choose_best_global(
            backbone,
            val_contexts[idxs],
            val_targets[idxs],
            pool,
            use_consistency=True,
            seed=seed,
            complexity_weight=0.08,
            metric_scaler=val_metric_scaler,
        )
        cluster_score = _score_candidate(
            backbone,
            val_contexts[idxs],
            val_targets[idxs],
            cluster_best,
            use_consistency=True,
            seed=seed,
            complexity_weight=0.08,
            metric_scaler=val_metric_scaler,
        )
        global_score = _score_candidate(
            backbone,
            val_contexts[idxs],
            val_targets[idxs],
            rifto_global,
            use_consistency=True,
            seed=seed,
            complexity_weight=0.08,
            metric_scaler=val_metric_scaler,
        )
        rifto_lookup[key] = cluster_best if cluster_score + 0.01 < global_score else rifto_global

    strategy_candidates = [
        (
            "cluster",
            rifto_lookup,
            rifto_global,
            _validation_score_for_strategy(
                backbone,
                val_contexts,
                val_targets,
                rifto_lookup,
                rifto_global,
                metric_scaler=val_metric_scaler,
            ),
        ),
        (
            "global",
            {},
            rifto_global,
            _validation_score_for_strategy(
                backbone,
                val_contexts,
                val_targets,
                {},
                rifto_global,
                metric_scaler=val_metric_scaler,
            ),
        ),
        (
            "tato_global_anchor",
            {},
            tato_spec,
            _validation_score_for_strategy(
                backbone,
                val_contexts,
                val_targets,
                {},
                tato_spec,
                metric_scaler=val_metric_scaler,
            ),
        ),
        (
            "fixed_robust_anchor",
            {},
            fixed_spec,
            _validation_score_for_strategy(
                backbone,
                val_contexts,
                val_targets,
                {},
                fixed_spec,
                metric_scaler=val_metric_scaler,
            ),
        ),
    ]
    for name, lookup, spec in _strategy_bundle_for_frequency(test_contexts):
        strategy_candidates.append(
            (
                name,
                lookup,
                spec,
                _validation_score_for_strategy(
                    backbone,
                    val_contexts,
                    val_targets,
                    lookup,
                    spec,
                    metric_scaler=val_metric_scaler,
                ),
            )
        )
    strategy_candidates.sort(key=lambda x: x[3])
    chosen_name, chosen_lookup, chosen_global, chosen_score = strategy_candidates[0]

    rifto_eval = evaluate_method(
        backbone,
        test_contexts,
        test_targets,
        chosen_lookup,
        chosen_global,
        metric_scaler=test_metric_scaler,
    )
    rifto_eval.method = "rifto"
    rifto_eval.details["cluster_specs"] = {str(k): v.as_dict() for k, v in rifto_lookup.items()}
    rifto_eval.details["global_fallback"] = rifto_global.as_dict()
    rifto_eval.details["selected_strategy"] = chosen_name
    rifto_eval.details["strategy_validation_scores"] = {
        name: float(score) for name, _, _, score in strategy_candidates
    }
    rifto_eval.details["selected_global_spec"] = chosen_global.as_dict()
    records.append(rifto_eval)

    no_profile_spec = _choose_best_global(
        backbone,
        val_contexts,
        val_targets,
        global_pool,
        use_consistency=True,
        seed=seed,
        complexity_weight=0.08,
        metric_scaler=val_metric_scaler,
    )
    no_profile_eval = evaluate_method(backbone, test_contexts, test_targets, {}, no_profile_spec, metric_scaler=test_metric_scaler)
    no_profile_eval.method = "rifto_no_profile"
    no_profile_eval.details["selected_spec"] = no_profile_spec.as_dict()
    records.append(no_profile_eval)

    no_consistency_lookup: Dict[tuple, PipelineSpec] = {}
    no_consistency_global = tato_spec
    for key, idxs in rifto_keys.items():
        pool = _candidate_pool_from_key(key, disable_filter=False)
        spec = _choose_best_global(
            backbone,
            val_contexts[idxs],
            val_targets[idxs],
            pool,
            use_consistency=False,
            seed=seed,
            complexity_weight=0.08,
            metric_scaler=val_metric_scaler,
        )
        no_consistency_lookup[key] = spec
    no_consistency_eval = evaluate_method(
        backbone,
        test_contexts,
        test_targets,
        no_consistency_lookup,
        no_consistency_global,
        metric_scaler=test_metric_scaler,
    )
    no_consistency_eval.method = "rifto_no_consistency"
    no_consistency_eval.details["cluster_specs"] = {str(k): v.as_dict() for k, v in no_consistency_lookup.items()}
    records.append(no_consistency_eval)

    pruned_lookup: Dict[tuple, PipelineSpec] = {}
    pruned_global = rifto_global
    for key, idxs in rifto_keys.items():
        pool = _candidate_pool_from_key(key, disable_filter=False)
        spec = _choose_best_global(
            backbone,
            val_contexts[idxs],
            val_targets[idxs],
            pool,
            use_consistency=True,
            seed=seed,
            complexity_weight=0.08,
            metric_scaler=val_metric_scaler,
        )
        pruned_lookup[key] = spec
    pruned_eval = evaluate_method(
        backbone,
        test_contexts,
        test_targets,
        pruned_lookup,
        pruned_global,
        metric_scaler=test_metric_scaler,
    )
    pruned_eval.method = "rifto_pruned"
    pruned_eval.details["cluster_specs"] = {str(k): v.as_dict() for k, v in pruned_lookup.items()}
    records.append(pruned_eval)

    results_dir.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(
        [
            {
                "method": r.method,
                "mse": r.mse,
                "mae": r.mae,
                "smape": r.smape,
            }
            for r in records
        ]
    ).sort_values("mse", ascending=True)
    table.to_csv(results_dir / "summary.csv", index=False)

    details = {r.method: {"mse": r.mse, "mae": r.mae, "smape": r.smape, **r.details} for r in records}
    with open(results_dir / "details.json", "w", encoding="utf-8") as f:
        json.dump(details, f, indent=2, ensure_ascii=False)

    return table
