# RIFTO Data and Results

This repository contains the dataset snapshots and result artifacts used by the local RIFTO experiments.

## Contents

- `data/`
  - Shared corrupted benchmark splits used in the experiments:
    - `etth1_full_corrupted_shared.npz`
    - `etth2_full_corrupted_shared.npz`
    - `ettm1_full_corrupted_shared.npz`
    - `weather_full_corrupted_shared.npz`
- `results/`
  - Benchmark outputs, summary tables, ablation exports, focused ETTm1 probes, and generated figure files.

## What is included

- aligned corrupted benchmark data
- official aligned baseline outputs
- RIFTO outputs
- summary CSV/MD tables used by the paper
- figure assets for error distribution, anchor sensitivity, and ablation

## What is not included

- transient local log noise was removed from this package
- source code is intentionally not included here

## Related repository

The corresponding code repository/package is:

- `rifto_github_code`

This split keeps data/results separate from implementation code so each can be versioned independently on GitHub.
