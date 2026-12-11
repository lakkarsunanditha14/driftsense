# E1 baselines (HDFS, chronological split, test set)

Threshold chosen on validation (best F1), applied unchanged to test. Mean +/- std over seeds; 95% CI from 1,000 bootstrap resamples (seed 0).

| Model | Seeds | PR-AUC | PR-AUC 95% CI | F1 | F1 95% CI | Precision | Recall |
|---|---|---|---|---|---|---|---|
| pca_semi | 1 | 0.9306 +/- 0.0000 | [0.9223, 0.9379] | 0.8734 +/- 0.0000 | [0.8623, 0.8854] | 0.7753 | 1.0000 |
| pca_unsup | 1 | 0.5695 +/- 0.0000 | [0.5454, 0.5914] | 0.6772 +/- 0.0000 | [0.6576, 0.6951] | 0.6946 | 0.6607 |
| iforest_semi | 5 | 0.1271 +/- 0.0207 | [0.1395, 0.1629] | 0.1174 +/- 0.0177 | [0.1085, 0.1198] | 0.0636 | 0.7870 |
| iforest_unsup | 5 | 0.7372 +/- 0.0074 | [0.7277, 0.7672] | 0.5676 +/- 0.1402 | [0.7029, 0.7386] | 0.4935 | 0.7358 |
| lightgbm | 5 | 0.9997 +/- 0.0001 | [0.9992, 0.9999] | 0.9906 +/- 0.0093 | [0.9965, 0.9994] | 0.9848 | 0.9965 |
