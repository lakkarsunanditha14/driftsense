# DriftSense

**Drift-robust, calibrated log anomaly detection.** DriftSense reads each log message by its
*meaning* rather than its exact wording. So when a software update rewords its log messages,
the detector keeps working, where count- and ID-based detectors collapse.

**Live demo:** https://huggingface.co/spaces/nanditha-lakkarsu/driftsense
(a static demo that plays back a recording of the real model; see [Run it](#run-it) for the
live service)

CPU-only, built on a ₹0 budget. Every number below is measured and comes from the files in
[`results/`](results/); the full write-up is [`docs/experiments.md`](docs/experiments.md).
The technical report (10 pages plus references): [`docs/report/DriftSense_report.pdf`](docs/report/DriftSense_report.pdf).
How the parts fit together: [`docs/architecture.md`](docs/architecture.md). What the model is,
and where not to use it: [`docs/model_card.md`](docs/model_card.md).

## The problem

Log anomaly detectors learn from message *templates* such as `Receiving block <*> src: <*>`.
Real systems change those messages over time: a developer rewords one, adds a word, or adds a
new message. A detector that treats each template as an ID sees an unknown ID, and its accuracy
falls apart, even though nothing is actually wrong.

## What DriftSense does

| Part | What it is |
|---|---|
| **Semantic sessions** | Each log line becomes a MiniLM sentence embedding of its template, plus the time gap to the previous line. A small Transformer (1 layer, 64-d, 77k parameters) with attention pooling scores the whole session. |
| **C1: DriftBench** | A seeded benchmark of "software update" changes applied to the test logs: reworded, word added, word removed, split, merged, new message and reordered, at 5–30% of lines. |
| **C2: Conformal alerts** | A conformal p-value for every session, from 55,468 normal calibration sessions. |
| **C3: Drift monitor and adaptation** | Three label-free signals (share of unseen message types, MMD on session meanings, score shift) raise a drift alarm. **Live in the service and dashboard since v1.1**: on the replay it stays quiet on the real logs (0 of 41 checks) and alarms after a simulated rewording update (34 of 41). Label-free recalibration (A1) is evaluated offline. |
| **C4: Explanations** | Attention weights and line occlusion point to the lines behind an alert, and both are tested for faithfulness. |
| **Serving** | ONNX Runtime (about 3 ms per session), a FastAPI service with a WebSocket live stream, and a React dashboard. |

```mermaid
flowchart LR
    A[Raw log lines] --> B[Drain parser<br/>fit on train only]
    B --> C[MiniLM template<br/>embeddings + time gaps]
    C --> D[Transformer<br/>+ attention pooling]
    D --> E[Score, alert,<br/>conformal p-value]
    D --> F[Explanations:<br/>attention, occlusion]
    C --> G[Drift monitor<br/>MMD] --> H[Recalibrate<br/>no labels]
    E --> I[ONNX + FastAPI<br/>REST + WebSocket] --> J[React dashboard]
```

## Results (HDFS, 575,061 sessions, chronological split)

Protocol: 60/10/10/20 chronological split, the parser is fitted on training lines only,
thresholds are chosen on validation, and results are the mean over 5 seeds unless stated.

**Robustness to log changes (E2, E9, E9c; F1 with 20% of lines changed):**

| Change | DriftSense v1.1 (10 seeds) | DriftSense v1.0 | LightGBM | DeepLog | Isolation Forest | PCA |
|---|---|---|---|---|---|---|
| None (clean) | 0.969 | 0.973 | **0.991** | 0.718 | 0.568 | 0.873 |
| Reworded (synonym) | 0.889 | **0.973** | 0.056 | 0.023 | 0.369 | 0.030 |
| Word added | 0.901 | **0.972** | 0.056 | 0.025 | 0.361 | 0.030 |
| Word removed | 0.944 | **0.973** | 0.056 | 0.024 | 0.365 | 0.030 |
| Split into two wordings | 0.933 | **0.973** | 0.056 | 0.024 | 0.360 | 0.030 |
| Merged messages | **0.892** | 0.581 | 0.051 | 0.025 | 0.304 | 0.033 |
| New message | 0.847 | 0.145 | **0.933** | 0.099 | 0.553 | 0.126 |
| Reordered lines | 0.962 | 0.963 | **0.991** | 0.604 | 0.568 | 0.873 |

Every column is a mean over training runs (seeds). v1.1 is rarely the best on a single change, but
it is the only model without a collapse: its lowest mean is 0.847, against 0.145 for v1.0 and 0.051
for LightGBM.

**Training runs of v1.1 differ a lot.** The worst case over these eight rows is 0.778 for an average
run (0.315 to 0.969). Training five and keeping the best on a drift check raises it to about
**0.89** ([Step 0](docs/experiments.md#step-0-how-reliable-is-seed-selection-e9d-e9e)).

**The deployed model is seed 6.** It was picked on validation data only, with word lists the test does
not use ([selection](results/E9c_selection_dev/results.md)). On the test it scores 0.959 on clean logs
and 0.841 in its worst case (merged messages). Until 2026-12-24 the demo served seed 1 (worst case
0.969), picked by a check that shared its word lists with the test. Seed 1 looks better on the test,
but choosing it for that reason would be choosing on test data.

**Several changes at once (E10, 20% each, means over seeds):** for an update that rewords messages
*and* adds new ones, v1.1 keeps F1 0.772 (10 seeds, range 0.342-0.990), against 0.143 for v1.0,
0.055 for LightGBM and 0.024 for DeepLog.

**Do the alerts depend on the change? (E12)** The Drift Impact Score is a **label-free drift impact
proxy**: it undoes the new texts, scores again and compares the two sets of alerts. It does not
measure the F1 that is lost, and a low score does not prove that the alerts are right. On the test
windows it rose and fell with the real F1 loss (Spearman 0.90; drift monitor alarm: 0.27). It
understates new messages that look like known ones, cannot see merged or reordered messages, and
assumes that new messages are harmless. If there are no alerts to compare, the score is 0 and the
dashboard shows it as not rated.

**A weak spot you can see in the demo.** With the simulated *new message* update, the deployed model
still catches all 147 anomalies but ends with 46 false alerts, and the impact score stays at 0 because
the new message is mistaken for a rewording. With real logs or the rewording update there are 0 false
alerts.

**What this shows, honestly:**
- On unchanged logs, **LightGBM is slightly better** (0.991, against 0.973 for v1.0 and 0.969 for
  v1.1). DriftSense's real advantage is robustness, not clean accuracy.
- Under rewording, which is the most common kind of log change, DriftSense v1.0 keeps its
  clean F1 while LightGBM and DeepLog drop below 0.06.
- **A brand-new message was v1.0's weak spot** (0.145): any extra line looked anomalous.
  v1.1 trains with harmless extra lines (E9), which lifts it to 0.847 on average. The price is a lower
  mean under rewording (0.889) and more variation between runs. One of ten new messages still raises
  many false alarms in every run (Step 0). Label-free recalibration (E4, E9b) is a weaker fallback
  (about 0.78 to 0.80 everywhere).
- **Conformal guarantee:** exact on exchangeable data (a 5% target gives 5.02%), but it breaks on
  the later test period (59%), because session timing itself drifts (E3).
  The drift monitor does not notice this: it raised an alarm in only 1.7% of those windows. It is also
  blind to merged and reordered messages.
- **Ablation (E8):** with template IDs instead of meanings, F1 under rewording falls from 0.960
  to 0.387.
- **Speed (E7):** ONNX Runtime scores one session in about 2.7 ms (median) with the same alerts
  as PyTorch (measured on v1.0; v1.1 has the same network).

### Second system: BGL (E5, natural drift)

BGL's later logs really changed: 61% of its test windows contain message types never seen in training.

| Trained on | Model | PR-AUC | F1 |
|---|---|---|---|
| BGL | DriftSense | **0.532 ± 0.042** | 0.365 ± 0.083 |
| BGL | LightGBM | 0.487 ± 0.003 | **0.504 ± 0.022** |
| BGL | Isolation Forest | 0.327 | 0.362 |
| BGL | DeepLog | 0.171 | 0.244 |
| BGL | PCA | 0.075 | 0.192 |
| HDFS only (zero-shot) | DriftSense | 0.045 | 0.132 |

- DriftSense ranks anomalies best, but **LightGBM gives the better alerts (F1)**. DriftSense's alert
  line, chosen on validation, does not carry over to the later period.
- **Zero-shot transfer from HDFS to BGL fails.** Fine-tuning with 1% or 5% of BGL labels is still
  worse than training from scratch. DriftSense is not a general model for any system.
- All models are far below their HDFS level. The strong robustness results above come from
  *simulated* changes on HDFS; under natural drift DriftSense has no F1 advantage.

### How big is a deployment?

The often-quoted 216-452 KB is **only the exported ONNX file**, not what a deployment needs. Measured
file sizes (1 MB = 1024 KB):

| Part | Size |
|---|---|
| ONNX model, FP32 (served) | 452 KB (the INT8 export, not served, is 216 KB) |
| Frozen MiniLM encoder with tokenizer | 87.3 MB |
| Template texts and their embeddings | 71 KB |
| Calibration, drift monitor and fingerprint files | 1.2 MB |
| **Model files needed to run** | **89.0 MB** |
| Optional: cache of known text embeddings | 3.7 MB |
| Demo only: replay log and labels | 7.8 MB |
| Python packages of the `serve` install (Windows, CPU) | 999 MB, of which PyTorch 462 MB |

Not included: Python itself. The Docker image was not measured. MiniLM is only used for message texts
the bundle does not know yet; without it the API still runs, but new texts become "unknown" and the
drift explanation is off.

## Run it

Needs Python 3.11 with [uv](https://docs.astral.sh/uv/), and Node.js 22 or newer for the dashboard.

```powershell
uv sync                                                # install
uv run pytest                                          # 143 tests
uv run uvicorn driftsense.serve.app:app --port 8000    # API: http://localhost:8000/docs
```

```powershell
cd frontend
npm install
npm run dev                                            # dashboard: http://localhost:5173
```

The API needs the model bundle in `models/serving/`, which you build from the data (see below).
`npm run build` makes the API serve the dashboard itself at `/`. The `Dockerfile` packages both
(port 7860), and the CI workflow builds it on every push.

## Reproduce

1. Get **HDFS_v1** (and **BGL** for E5) from [Loghub](https://github.com/logpai/loghub)
   (Zenodo) into `data/raw/`. DVC pointer files record the exact archives.
2. Build the data, train, evaluate:

```powershell
uv run python -m driftsense.data.ingest --input data/raw/HDFS_v1/HDFS.log --output data/interim/hdfs_lines
uv run python -m driftsense.data.split --lines data/interim/hdfs_lines --out data/interim
uv run python -m driftsense.data.parse --lines data/interim/hdfs_lines --split data/interim/hdfs_split.json --out data/interim
uv run python -m driftsense.data.sessions --interim data/interim --labels data/raw/HDFS_v1/preprocessed/anomaly_label.csv --out data/processed
uv run python -m driftsense.data.validate data/processed/hdfs_sessions.parquet
uv run python -m driftsense.features.embeddings
uv run python -m driftsense.evaluate.run_driftsense --config configs/e1_driftsense_full.yaml
```

Each experiment then has its own config: `run_baselines` (E1), `run_e2` (E2), `run_conformal`
(E3), `run_adaptation` (E4), `run_e5` (E5), `run_explain` (E6), `run_efficiency` (E7) and
`run_ablations` (E8), then `run_e2` with `configs/e9_augment.yaml` (E9), `run_recalibration`
(E9b) and `run_selection` (E9c; `configs/e9c_selection_dev.yaml` picks the deployed model), all as `uv run python -m driftsense.evaluate.<name> --config configs/<file>.yaml`.
Serving: `driftsense.serve.bundle`, then `driftsense.serve.replay`, both with
`--config configs/serve.yaml`.

## Repository

```
src/driftsense/   data (ingest, Drain, sessions), features, models, drift, evaluate, explain, export, serve
configs/          one YAML file per experiment
results/          saved results of every experiment
frontend/         React + TypeScript dashboard
docs/             experiments.md (results), architecture.md, model_card.md,
                  CHANGELOG_SCOPE.md (every change of plan and why)
deploy/           Hugging Face Space upload
```

## Licence and data notice

The code in this repository is released under the [MIT licence](LICENSE). The licence covers
the code only, not the log data described below.

Log data comes from **Loghub** (https://github.com/logpai/loghub): HDFS (Xu et al.,
"Detecting Large-Scale System Problems by Mining Console Logs", SOSP 2009) and BGL. Loghub's
datasets are freely available for research or academic work, provided that any use or
distribution refers to the loghub repository and cites the loghub paper:

> Jieming Zhu, Shilin He, Pinjia He, Jinyang Liu, Michael R. Lyu. "Loghub: A Large Collection
> of System Log Datasets for AI-driven Log Analytics." IEEE ISSRE, 2023.

The raw logs are not stored in this repository. This is a non-commercial student research
project.
