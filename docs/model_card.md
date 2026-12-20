# Model card: DriftSense session scorer

## What it is

A small Transformer that reads one **log session** (all lines of one HDFS block) and gives the
probability that the session is anomalous. It never sees template IDs, only the *meaning* of
each message, so a reworded message after a software update still looks familiar.

| | |
|---|---|
| Version | 0.1.0 (seed 0 of the final E1 run, exported to ONNX) |
| Type | Binary session classifier, supervised |
| Size | 77,122 trained parameters; ONNX FP32 452 KB, ONNX INT8 216 KB |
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
| Seeds | 5 (0 to 4); the served model is seed 0 |
| Hardware | Laptop CPU (Intel i5-8350U), 4 threads, no GPU |

The **alert threshold** is chosen on the validation split. A **conformal p-value** is computed
against 55,468 normal calibration sessions; the service shows the α = 0.01 threshold alongside
the alert threshold.

## Results (test split, mean of 5 seeds unless marked seed 0)

| Measure | Value |
|---|---|
| PR-AUC, clean | 0.996 |
| F1, clean | 0.973 (LightGBM on counts: 0.991) |
| False-alarm rate, clean | 0.06% (72 of 113,338 normal sessions, seed 0) |
| F1 with 20% of lines reworded, word added or removed, or split | 0.972 to 0.973 |
| F1 with 20% merged messages | 0.581 |
| F1 with 20% brand-new messages | 0.145 |
| Latency, ONNX FP32, one session | 2.77 ms p95 (about 2.7 ms median) |

Full tables and confidence intervals: [`experiments.md`](experiments.md).

## Intended use

- Ranking and flagging HDFS block sessions for an operator to look at, together with the
  lines that explain each alert.
- A research and teaching demonstration of drift-robust log anomaly detection.

## Not intended for

- Other systems without retraining. On BGL, reusing the HDFS model with 1% or 5% of labels is
  worse than training from scratch (E5): what "normal" looks like is system-specific.
- Automatic actions (restarts, blocking) without a person checking the alert.
- Security or intrusion detection. It was trained on failures, not attacks.

## Known limitations

- **New extra messages.** One unfamiliar *or even familiar* extra line in a normal session
  raises false alarms from 0.29% to over 80%, because the model learned HDFS's rigid session
  structure. The drift monitor catches this (100% of windows at 20%), and label-free
  recalibration recovers 75% of the F1 loss (E4).
- **Time shift breaks the conformal guarantee.** Exact on exchangeable data (5.02% at a 5%
  target), but 59% false alarms on the later test period, where sessions are shorter and
  faster (E3).
- **Merged messages** hurt it (0.581 F1). Mean pooling handles them better (0.745 at 20%), at the
  cost of the attention explanations (E8).
- **Monitor blind spots:** merge, reorder and pure timing shifts raise no drift alarm.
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
