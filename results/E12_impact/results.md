# E12 Drift Impact Score (HDFS test split, odd seeds, FINAL word lists)

12600 windows of 1500 sessions with at least 10 anomalies, 7 models, 25 scenarios. Windows of the same scenario share sessions, so they are not independent.

Spearman: does a higher score mean a larger real F1 loss? AUROC: does it find windows that lost more than 0.10? Error: mean absolute difference to the real loss.

| Estimate | Spearman | AUROC | Error | Spearman (only new texts) | AUROC | Error |
|---|---|---|---|---|---|---|
| **Impact score** (undo and compare) | 0.896 | 0.976 | 0.080 | 0.961 | 1.000 | 0.062 |
| Weighted sum of all signals | 0.717 | 0.976 | 0.108 | 0.730 | 0.988 | 0.098 |
| Weighted sum without undo-and-compare | 0.316 | 0.716 | 0.185 | 0.314 | 0.707 | 0.181 |
| Drift monitor alarm (yes/no) | 0.267 | 0.616 | - | 0.297 | 0.612 | - |
| Unknown-line rate | 0.119 | 0.571 | - | 0.056 | 0.517 | - |
| Alert-rate change | 0.187 | 0.594 | 0.179 | 0.190 | 0.598 | 0.169 |
| Always 0 | - | 0.500 | 0.167 | - | 0.500 | 0.150 |

Only new texts = without merge, order and all_seven, which the score cannot fully undo.
Weights fitted on validation: unknown_rate 0.00, mmd 0.00, score_ks 0.00, score_shift 2.08, alert_change 0.35, verdict_change 0.98.

## Per model

| Model | Spearman | AUROC | Error | Mean real loss | Mean score / 100 |
|---|---|---|---|---|---|
| driftsense:1 | 0.844 | 0.968 | 0.251 | 0.346 | 0.098 |
| driftsense:3 | 0.916 | 0.986 | 0.244 | 0.348 | 0.104 |
| driftsense_aug:1 | 0.582 | 0.641 | 0.006 | 0.007 | 0.003 |
| driftsense_aug:3 | 0.931 | 0.965 | 0.036 | 0.226 | 0.193 |
| driftsense_aug:5 | 0.925 | 0.998 | 0.003 | 0.031 | 0.031 |
| driftsense_aug:7 | 0.819 | 0.985 | 0.007 | 0.022 | 0.026 |
| driftsense_aug:9 | 0.971 | 0.990 | 0.012 | 0.187 | 0.189 |

## Per scenario (mean over windows and models)

| Scenario | Real F1 loss | Score / 100 | Monitor alarms | none / low / medium / high |
|---|---|---|---|---|
| all_rewording@0.1 | 0.042 | 0.044 | 100% | 89% / 5% / 0% / 6% |
| all_rewording@0.2 | 0.052 | 0.055 | 100% | 85% / 7% / 1% / 6% |
| all_seven@0.1 | 0.325 | 0.171 | 100% | 27% / 20% / 36% / 16% |
| all_seven@0.2 | 0.398 | 0.239 | 100% | 15% / 14% / 44% / 26% |
| clean | 0.000 | 0.000 | 3% | 100% / 0% / 0% / 0% |
| new_and_merged@0.1 | 0.295 | 0.109 | 95% | 40% / 20% / 35% / 5% |
| new_and_merged@0.2 | 0.365 | 0.148 | 100% | 31% / 20% / 36% / 13% |
| release@0.1 | 0.305 | 0.164 | 100% | 37% / 12% / 37% / 15% |
| release@0.2 | 0.378 | 0.217 | 100% | 31% / 11% / 38% / 20% |
| release_ramp | 0.289 | 0.165 | 79% | 48% / 4% / 32% / 16% |
| release_spike | 0.072 | 0.039 | 22% | 89% / 2% / 5% / 4% |
| release_step | 0.343 | 0.205 | 79% | 42% / 7% / 31% / 20% |
| reworded_reordered@0.1 | 0.047 | 0.042 | 100% | 90% / 4% / 1% / 6% |
| reworded_reordered@0.2 | 0.060 | 0.052 | 100% | 84% / 9% / 1% / 6% |
| synonym_ramp | 0.043 | 0.044 | 79% | 93% / 2% / 1% / 5% |
| synonym_step | 0.047 | 0.049 | 79% | 89% / 5% / 1% / 5% |
| unseen_ramp | 0.254 | 0.129 | 67% | 50% / 4% / 35% / 11% |
| unseen_step | 0.299 | 0.159 | 79% | 46% / 5% / 33% / 16% |
| delete@0.2 | 0.002 | 0.002 | 100% | 96% / 4% / 0% / 0% |
| insert@0.2 | 0.034 | 0.035 | 100% | 89% / 4% / 1% / 6% |
| merge@0.2 | 0.108 | 0.000 | 5% | 100% / 0% / 0% / 0% |
| order@0.2 | 0.012 | 0.000 | 0% | 100% / 0% / 0% / 0% |
| split@0.2 | 0.017 | 0.018 | 100% | 88% / 6% / 5% / 1% |
| synonym@0.2 | 0.051 | 0.052 | 100% | 88% / 6% / 0% / 6% |
| unseen@0.2 | 0.328 | 0.165 | 100% | 34% / 10% / 40% / 16% |

## BGL: real new messages (labels show what really happened)

| Seed | Impact score | F1 as logged | F1 without the new messages |
|---|---|---|---|
| 0 | 9 (low) | 0.313 | 0.299 |
| 1 | 5 (low) | 0.460 | 0.424 |
| 2 | 16 (medium) | 0.321 | 0.339 |

In parts of 500 windows (30 parts with enough anomalies over 3 seeds): the new messages lowered F1 in 12 and raised it in 17; Spearman between score and F1 loss 0.39, between score and size of the F1 change 0.62.
