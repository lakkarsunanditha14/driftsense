# E1 DriftSense Transformer (HDFS, chronological split, test set)

Threshold chosen on validation (best F1), applied unchanged to test. Mean +/- std over seeds; 95% CI from 1,000 bootstrap resamples (seed 0).

| Model | Seeds | PR-AUC | PR-AUC 95% CI | F1 | F1 95% CI | Precision | Recall |
|---|---|---|---|---|---|---|---|
| driftsense | 5 | 0.9961 +/- 0.0044 | [0.9958, 0.9990] | 0.9731 +/- 0.0200 | [0.9682, 0.9793] | 0.9613 | 0.9856 |
