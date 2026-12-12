# E1 DriftSense Transformer (HDFS, chronological split, test set)

Threshold chosen on validation (best F1), applied unchanged to test. Mean +/- std over seeds; 95% CI from 1,000 bootstrap resamples (seed 0).

| Model | Seeds | PR-AUC | PR-AUC 95% CI | F1 | F1 95% CI | Precision | Recall |
|---|---|---|---|---|---|---|---|
| driftsense_0.1 | 1 | 0.9819 +/- 0.0000 | [0.9786, 0.9856] | 0.9383 +/- 0.0000 | [0.9299, 0.9463] | 0.8875 | 0.9952 |
