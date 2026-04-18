# Clean ETTh1 Comparison

This report compares the official `TATO + Kairos-10m` run against the current `RIFTO` full ETTh1 benchmark.

## Official TATO

- Best by `MSE_mean`: `0.469171`
- Best by `final_rank`: `0.469171`
- Best-rank configuration: `{'trimmer_seq_l': 15, 'inputer_detect_method': '3_sigma', 'denoiser_method': 'ewma', 'warper_method': 'log', 'differentiator_n': 0, 'normalizer_method': 'robust', 'sampler_factor': 1, 'aligner_mode': 'data_patch'}`

## Current RIFTO

- Best method in clean full benchmark: `tato_global`
- MSE: `0.496684`
- MAE: `0.534828`
- SMAPE: `0.970011`

## RIFTO method details

```json
{
  "mse": 0.5018163919448853,
  "mae": 0.5411680340766907,
  "smape": 0.9633627533912659,
  "predictions_shape": [
    2785,
    96
  ],
  "cluster_specs": {
    "(0, 0, 0)": {
      "missing": "none",
      "outlier": "none",
      "smooth": "none",
      "diff": 0,
      "norm": "none"
    }
  },
  "global_fallback": {
    "missing": "none",
    "outlier": "none",
    "smooth": "none",
    "diff": 0,
    "norm": "none"
  }
}
```