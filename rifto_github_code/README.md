# RIFTO Code

This repository contains the core code and experiment scripts for **RIFTO** (Reliability-Gated Data-Centric Adaptation for Frozen Time-Series Foundation Models).

## Contents

- `rifto/`
  - Core library code: backbones, data handling, experiment orchestration, profiles, and transforms.
- `scripts/`
  - Experiment runners, table builders, plotting scripts, and probing utilities.

## Method summary

RIFTO is a lightweight reliability layer for frozen time-series forecasting backbones. The implementation centers on:

1. `Quality profile`
   - Extracts coarse corruption descriptors from each window.
2. `Strategy bank`
   - Evaluates several trusted anchor behaviors, including:
     - global searched anchor
     - fixed robust anchor
     - trimmed-clip anchor
3. `Reliability gate`
   - Chooses the anchor supported by validation evidence while preserving a global fallback.

## Main compared methods

- `raw`
- `fixed_robust`
- `tato_global`
- `rifto`
- `rifto_no_profile`
- `rifto_no_consistency`
- `rifto_pruned`

## Notes on dependencies

This codebase assumes access to the sibling `Kairos` and `TATO` components used in the local experiments. Some scripts also depend on:

- `numpy`
- `pandas`
- `matplotlib`
- `scikit-learn`
- `torch`
- `transformers`
- `gluonts`
- `optuna`
- `einops`

## Typical usage

Example scripts are in `scripts/`, for example:

- `run_etth1_sample.py`
- `build_paper_tables.py`
- `plot_error_distributions.py`
- `plot_scalability_figure.py`
- `plot_ablation_figure.py`

## Related repository

The datasets and result artifacts are split into a separate repository/package:

- `rifto_github_data`

This separation keeps the code repository smaller and easier to reuse.
