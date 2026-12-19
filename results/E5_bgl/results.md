# E1 on BGL and E5 transfer HDFS -> BGL (BGL test split, 60 s windows)

Mean +/- std over seeds. Thresholds: best F1 on BGL validation.

| Labels | Model | Labelled windows | Seeds | PR-AUC | F1 |
|---|---|---|---|---|---|
| 100% | pca_semi | 16,602 | 1 | 0.075 +/- 0.000 | 0.192 +/- 0.000 |
| 100% | iforest_unsup | 16,602 | 3 | 0.327 +/- 0.009 | 0.362 +/- 0.002 |
| 100% | lightgbm | 16,602 | 3 | 0.487 +/- 0.003 | 0.504 +/- 0.022 |
| 100% | deeplog | 16,602 | 3 | 0.171 +/- 0.029 | 0.244 +/- 0.059 |
| 100% | driftsense | 16,602 | 3 | 0.532 +/- 0.042 | 0.365 +/- 0.083 |
| 0% | transfer_zero_shot | 0 | 3 | 0.045 +/- 0.002 | 0.132 +/- 0.002 |
| 1% | transfer_head | 166 | 3 | 0.123 +/- 0.036 | 0.231 +/- 0.088 |
| 1% | scratch_driftsense | 166 | 3 | 0.175 +/- 0.070 | 0.231 +/- 0.047 |
| 1% | scratch_lightgbm | 166 | 3 | 0.212 +/- 0.017 | 0.282 +/- 0.071 |
| 5% | transfer_head | 830 | 3 | 0.122 +/- 0.010 | 0.252 +/- 0.019 |
| 5% | scratch_driftsense | 830 | 3 | 0.244 +/- 0.001 | 0.336 +/- 0.039 |
| 5% | scratch_lightgbm | 830 | 3 | 0.394 +/- 0.048 | 0.361 +/- 0.033 |
