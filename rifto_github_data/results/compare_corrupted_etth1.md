# Corrupted ETTh1 Comparison

## Official TATO + Kairos-10m

- MSE: `0.557074`
- MAE: `0.570847`

## RIFTO

- MSE: `0.519634`
- MAE: `0.545275`
- Relative MSE improvement over official TATO: `6.72%`
- Relative MAE improvement over official TATO: `4.48%`

## RIFTO details

```json
{
  "mse": 0.5196338295936584,
  "mae": 0.5452752113342285,
  "smape": 0.9797763824462891,
  "predictions_shape": [
    2785,
    96
  ],
  "cluster_specs": {
    "(2, 0, 0)": {
      "missing": "ffill",
      "outlier": "none",
      "smooth": "none",
      "diff": 0,
      "norm": "none"
    },
    "(1, 0, 0)": {
      "missing": "ffill",
      "outlier": "none",
      "smooth": "none",
      "diff": 0,
      "norm": "none"
    },
    "(0, 1, 0)": {
      "missing": "ffill",
      "outlier": "none",
      "smooth": "none",
      "diff": 0,
      "norm": "none"
    },
    "(2, 1, 0)": {
      "missing": "ffill",
      "outlier": "none",
      "smooth": "none",
      "diff": 0,
      "norm": "none"
    }
  },
  "global_fallback": {
    "missing": "ffill",
    "outlier": "none",
    "smooth": "none",
    "diff": 0,
    "norm": "none"
  },
  "selected_strategy": "tato_global_anchor",
  "strategy_validation_scores": {
    "tato_global_anchor": 0.20430655777454376,
    "fixed_robust_anchor": 0.204353928565979,
    "cluster": 0.21306879818439484,
    "global": 0.21322064101696014
  },
  "selected_global_spec": {
    "missing": "none",
    "outlier": "mad_clip",
    "smooth": "ewma",
    "diff": 0,
    "norm": "none"
  }
}
```