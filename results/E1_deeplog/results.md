# E1 DeepLog (HDFS, chronological split, test set)

Threshold chosen on validation (best F1), applied unchanged to test. Mean +/- std over seeds; 95% CI from 1,000 bootstrap resamples (seed 0).

| Model | Seeds | PR-AUC | PR-AUC 95% CI | F1 | F1 95% CI | Precision | Recall |
|---|---|---|---|---|---|---|---|
| deeplog | 5 | 0.6068 +/- 0.0184 | [0.5909, 0.6412] | 0.7182 +/- 0.0298 | [0.6859, 0.7194] | 0.7287 | 0.7130 |
