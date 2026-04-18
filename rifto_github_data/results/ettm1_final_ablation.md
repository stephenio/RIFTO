# ETTm1 Final Ablation

| method | mse | mae | smape | note |
| --- | --- | --- | --- | --- |
| rifto_tuned | 0.299368 | 0.415533 | 0.852225 | Focused candidate search winner mapped to formal Trimmed-Clip Anchor: interp_trim960_clip020 |
| official_tato | 0.305429 | 0.421018 | 2.715649 | Official TATO + Kairos-10m best config |
| fixed_robust | 0.308584 | 0.418486 | 0.846449 | Current RIFTO family result |
| rifto_pruned | 0.317109 | 0.423937 | 0.847866 | Current RIFTO family result |
| rifto_no_consistency | 0.318865 | 0.425412 | 0.850848 | Current RIFTO family result |
| rifto_no_profile | 0.321923 | 0.427621 | 0.865793 | Current RIFTO family result |
| raw | 0.326120 | 0.430367 | 0.869722 | Current RIFTO family result |
| tato_global | 0.329194 | 0.434062 | 0.869838 | Current RIFTO family result |
| rifto | 0.329203 | 0.434068 | 0.869844 | Current RIFTO family result |