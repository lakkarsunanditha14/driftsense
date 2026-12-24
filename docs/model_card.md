# Model card: DriftSense session scorer

## What it is

A small Transformer that reads one **log session** (all lines of one HDFS block) and gives the
probability that the session is anomalous. It never sees template IDs, only the *meaning* of
each message, so a reworded message after a software update still looks familiar.

| | |
|---|---|
| Version | 1.1 (seed 6 of the E9 run with benign-line augmentation, `driftsense_aug_seed6.pt`, chosen on validation by `configs/e9c_selection_dev.yaml`; exported to ONNX). Seed 1 was served until 2026-12-24, v1.0 served seed 0 of E1 |
| Type | Binary session classifier, supervised |
| Size | 77,122 trained parameters. The ONNX file alone is 452 KB (FP32, served) or 216 KB (INT8, not served). With the MiniLM encoder and the other bundle files a deployment needs 89.0 MB, plus the Python packages: see [Deployment size](architecture.md#deployment-size) |
| Text encoder | `sentence-transformers/all-MiniLM-L6-v2`, frozen, 384-d, used once per template and cached |
| Licence | Code: MIT. Training data: Loghub terms (see the README) |

## How it works

```
line -> Drain template (fitted on training lines only) -> MiniLM vector (384)
x_i  = Linear(384 -> 64) + time-gap encoding(log1p gap) + position(i)
H    = Transformer encoder: 1 layer, 4 heads, d = 64, feed-forward 128, dropout 0
s    = attention pooling over lines   (the weights are kept for explanations)
p    = sigmoid(MLP(s))                 anomaly probability of the session
```

- Sessions are cut to their first 128 lines.
- A line the parser cannot match gets a learned "unknown" vector. While serving, a new
  message's text is embedded on the fly and added to the template table, with no retraining.
- Settings came from an Optuna search (trial 19, validation PR-AUC 0.9956), saved in
  `configs/e1_driftsense_full.yaml`.

## Training

| | |
|---|---|
| Data | HDFS_v1 from Loghub: 575,061 block sessions, 2.9% anomalous |
| Split | Chronological: 60% train, 10% validation, 10% calibration, 20% test |
| Loss | Binary cross-entropy weighted by the class ratio |
| Optimiser | AdamW, learning rate 6.4e-4, weight decay 0.01, batch 128 |
| Stopping | At most 8 epochs, early stop on validation PR-AUC (patience 2) |
| Seeds | v1.0: 5 (0 to 4); v1.1: 10 (0 to 9). v1.1 serves the seed with the best worst-case F1 when DriftBench is applied to the validation split, with word lists and a mutation seed the test does not use; no test data is used for this choice |
| Hardware | Laptop CPU (Intel i5-8350U), 4 threads, no GPU |

The **alert threshold** is chosen on the validation split. A **conformal p-value** is computed
against 55,468 normal calibration sessions; the service shows the α = 0.01 threshold alongside
the alert threshold.

## v1.1: the served model (test split, 20% of lines changed)

v1.1 adds **benign-line augmentation** during training: with probability 0.1, each training
session gets one extra line copied from a message seen in normal sessions. This teaches the
model that an unfamiliar but harmless line is not, by itself, a sign of failure. Training runs
vary more with it, so ten seeds were trained and the validation check keeps the one whose
worst validation result is best (seed 6).

| F1 | v1.0 served (seed 0 of E1) | v1.1 served (seed 6 of E9) | **v1.1, mean of 10 seeds** |
|---|---|---|---|
| Clean | 0.974 | 0.959 | **0.969** |
| Reworded (synonym) | 0.974 | 0.957 | **0.889** |
| Merged messages | 0.449 | 0.841 | **0.892** |
| Brand-new messages | 0.142 | 0.927 | **0.847** |
| Worst of the 8 cases (per run) | 0.142 | 0.841 | **0.778** |

The selection rule was written after the per-seed test results had been seen; it uses only
validation data. Read the last column as the expected result of one training run; the served column
is one selected run.

**Why not seed 1 (Step 0).** The first validation check used the same word lists as the test. That is
a leak, and it picked seed 1 (test worst case 0.969). With separate lists the rule picks seed 6. Seed
1 scores higher on the test, but the test must not decide what is served. "Train 5, keep one" gives a
worst-case F1 of about 0.89 on average.

**What still goes wrong with seed 6.** It raises alarms in 40% of normal sessions that contain the new
message "Disk usage report written for volume" and in 6% with "Cache refreshed for volume" (validation;
eight other new messages: under 1%). In the live replay with a simulated new message it ends with 46
false alerts next to 147 correct ones. A write-error line added by hand to a normal session (the
"write error" example in the dashboard) raises its score from -9.31 to -6.06, below the alert line of
-1.59, so it gives **no alert**; seed 1 did alert there.

Details: `results/E9_augment`, `results/E9b_recalibration`,
`results/E9c_selection_dev`, `results/E9e_seed_variability` and `docs/CHANGELOG_SCOPE.md`.

## v1.0 results (test split, mean of 5 seeds unless marked seed 0)

| Measure | Value |
|---|---|
| PR-AUC, clean | 0.996 |
| F1, clean | 0.973 (LightGBM on counts: 0.991) |
| False-alarm rate, clean | 0.06% (72 of 113,338 normal sessions, seed 0) |
| F1 with 20% of lines reworded, word added or removed, or split | 0.972 to 0.973 |
| F1 with 20% merged messages | 0.581 |
| F1 with 20% brand-new messages | 0.145 |
| Latency, ONNX FP32, one session | 2.66 ms median, 4.35 ms p95 |

Full tables and confidence intervals: [`experiments.md`](experiments.md).

## Intended use

- Ranking and flagging HDFS block sessions for an operator to look at, together with the
  lines that explain each alert.
- A research and teaching demonstration of drift-robust log anomaly detection.

## Not intended for

- Other systems without retraining. On BGL the HDFS model without BGL labels is close to useless
  (PR-AUC 0.045, F1 0.132), and with 1% or 5% of labels it is worse than training from scratch
  (E5): what "normal" looks like is system-specific.
- Automatic actions (restarts, blocking) without a person checking the alert.
- Security or intrusion detection. It was trained on failures, not attacks.

## Known limitations

- **Natural drift (BGL).** Trained on BGL, DriftSense has a better PR-AUC than the baselines (0.532
  vs LightGBM 0.487) but a worse F1 than LightGBM (0.365 vs 0.504). Its robustness results come
  from simulated changes on HDFS.
- **Impact score.** The live Drift Impact Score is a label-free proxy, not a measurement of lost F1. It
  stayed at 0 in the replay above although the new message caused 46 false alerts.
- **New extra messages (v1.0).** One unfamiliar *or even familiar* extra line in a normal session
  raises false alarms from 0.29% to over 80%, because the model learned HDFS's rigid session
  structure. The drift monitor catches this (100% of windows at 20%), and label-free
  recalibration recovers 75% of the F1 loss (E4).
- **Time shift breaks the conformal guarantee.** Exact on exchangeable data (5.02% at a 5%
  target), but 59% false alarms on the later test period, where sessions are shorter and
  faster (E3).
- **Merged messages** hurt it (0.581 F1). Mean pooling handles them better (0.745 at 20%), at the
  cost of the attention explanations (E8).
- **Monitor blind spots:** merge, reorder and pure timing shifts raise no drift alarm. So the monitor does
  not warn when the conformal guarantee breaks: on the later test period, where a 5% target gives 59%
  false alarms, it raised an alarm in only 1.7% of windows.
- Recalibrating when there is no drift costs F1 (0.99 to 0.82), so it should only run after a
  monitor alarm.

## Explanations

Two methods name the lines behind an alert: attention weights and line occlusion (remove a
line, re-score). Both were tested for faithfulness on 500 caught anomalies (E6):

- **Occlusion** is best for the single most important line. Removing it lowers the score
  (logit) by 11.96, against 5.20 for a random line: a gap of +6.8.
- **Attention** is better for groups of lines: a gap of +6.4 over random when removing the
  top 2.

## Data and ethics

- HDFS logs come from a research Hadoop cluster and hold machine data (block IDs, IP
  addresses of cluster nodes), not personal data.
- The raw logs are not in the repository. Use and distribution follow Loghub's terms: link
  https://github.com/logpai/loghub and cite Zhu et al., ISSRE 2023.
