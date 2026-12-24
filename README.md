<div align="center">

<img src="frontend/public/favicon.svg" width="72" alt="">

# DriftSense

**Log anomaly detection built to survive software updates.**<br>
It reads what a log message *means*, not its exact wording.

[![CI](https://img.shields.io/github/actions/workflow/status/lakkarsunanditha14/driftsense/ci.yml?branch=main&label=CI)](https://github.com/lakkarsunanditha14/driftsense/actions/workflows/ci.yml)
[![Release](https://img.shields.io/badge/release-v1.1-blue)](https://github.com/lakkarsunanditha14/driftsense/releases)
[![Python 3.11](https://img.shields.io/badge/python-3.11-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![Licence: MIT](https://img.shields.io/badge/licence-MIT-green)](LICENSE)
[![Live demo](https://img.shields.io/badge/live_demo-Hugging_Face-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/spaces/nanditha-lakkarsu/driftsense)

[**Live demo**](https://huggingface.co/spaces/nanditha-lakkarsu/driftsense) ·
[**Technical report**](docs/report/DriftSense_report.pdf) ·
[**Experiments**](docs/experiments.md) ·
[**Architecture**](docs/architecture.md) ·
[**Model card**](docs/model_card.md)

</div>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/worst_case_dark.svg">
    <img src="docs/assets/worst_case_light.svg" width="800" alt="F1 on clean logs and in the worst of seven kinds of log change. DriftSense v1.1 falls from 0.969 to 0.847, LightGBM from 0.991 to 0.051, DeepLog from 0.718 to 0.023.">
  </picture>
</p>

Most log anomaly detectors treat each message as an ID. When a developer rewords a message, the
detector sees an unknown ID and its accuracy collapses, even though nothing is wrong with the system.
DriftSense turns each message into a sentence embedding instead, so a reworded message still looks
familiar.

- **Robust:** v1.1 has no collapse. Its lowest mean F1 over seven kinds of simulated log change is
  0.847, against 0.051 for LightGBM.
- **Watches itself:** a drift monitor raises an alarm when the log text changes and shows which
  messages were reworded. It needs no labels.
- **Explains itself:** each alert points to the log lines behind it, and those explanations are tested.
- **Light:** 77,122 trained parameters and about 3 ms per session on a laptop CPU.
- **Honest:** every number comes from a file in [`results/`](results/), including
  [where it loses](#limitations).

## Contents

[Demo](#demo) · [How it works](#how-it-works) · [Results](#results) · [Limitations](#limitations) ·
[Getting started](#getting-started) · [Reproduce the experiments](#reproduce-the-experiments) ·
[Documentation](#documentation) · [Citation](#citation) · [Licence and data](#licence-and-data)

## Demo

**[Open the live demo](https://huggingface.co/spaces/nanditha-lakkarsu/driftsense)**: nothing to
install. It plays back a recording of the real model; [run it locally](#getting-started) to score your
own logs.

![The live monitor during a simulated software update: the drift alarm is on, and the panel lists three reworded messages next to their original wording.](docs/assets/dashboard.png)

*The live monitor after a simulated update reworded three common messages. The alarm is on, each new
wording is matched to its original, and the alerts did not change.*

## How it works

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/architecture_dark.svg">
    <img src="docs/assets/architecture_light.svg" width="100%" alt="How DriftSense works. Detect: log lines, meaning, session score, alert. Watch for drift: drift monitor, what changed, impact, live dashboard. Results, test F1 on HDFS: worst single change 0.847 against 0.051 for LightGBM, reworded and new messages 0.772 against 0.055, unchanged logs 0.969 against 0.991. Speed: 2.7 ms per session against 6.5 ms with PyTorch.">
  </picture>
</p>

<details>
<summary><b>What each part does</b></summary>

<br>

| Part | What it does |
|---|---|
| **Session model** | A frozen MiniLM encoder reads each message template. A 1-layer Transformer with attention pooling scores the whole session. |
| **DriftBench** | A seeded benchmark that applies seven kinds of harmless "software update" to the test logs, at 5–30% of lines. |
| **Drift monitor** | Three label-free signals: share of unknown messages, change in meaning (MMD) and change in scores (KS). |
| **Drift fingerprint** | Says what changed: reworded or new messages, unusual frequency, unusual order. |
| **Drift Impact Score** | Undoes the new texts, scores again and compares the alerts. It is a label-free proxy, not a measure of lost F1. |
| **Conformal p-values** | Calibrated on 55,468 normal sessions. |
| **Serving** | ONNX Runtime behind a FastAPI service (REST and WebSocket), with a React and TypeScript dashboard. |

</details>

More detail: [`docs/architecture.md`](docs/architecture.md).

## Results

HDFS, 575,061 sessions. The split is chronological (60/10/10/20), the parser sees training lines only,
and thresholds are chosen on validation. Values are test F1, as means over training runs, with 20% of
the logs changed.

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

v1.1 is rarely the best on a single change, but it is the only model without a collapse. On unchanged
logs **LightGBM is slightly better**, and v1.0 is better when messages are only reworded.

| Question | Answer |
|---|---|
| What if an update rewords messages *and* adds new ones? | v1.1 keeps F1 0.772 (range 0.342–0.990), against 0.055 for LightGBM ([E10](docs/experiments.md#e10-compound-and-gradual-drift-improvement-2)) |
| Do the embeddings matter? | Yes. With template IDs instead, F1 under rewording falls from 0.960 to 0.387 ([E8](docs/experiments.md#e8-ablations-3-seeds)) |
| Does the impact score follow the real F1 loss? | Spearman 0.90, against 0.27 for the drift alarm alone ([E12](docs/experiments.md#e12-drift-impact-score-a-label-free-drift-impact-proxy-improvement-3)) |
| How fast is it? | 2.66 ms median per session with ONNX Runtime, against 6.46 ms with PyTorch, with the same alerts ([E7](docs/experiments.md#e7-efficiency-pytorch-vs-onnx-runtime-cpu-4-threads), measured on v1.0) |

<details>
<summary><b>Which model is deployed, and how was it chosen?</b></summary>

<br>

Training runs of v1.1 differ a lot: the worst case is 0.778 for an average run (0.315 to 0.969).
Training five and keeping the best on a drift check raises it to about 0.89.

The deployed model is seed 6. It was picked on validation data only, with word lists the test does not
use ([selection](results/E9c_selection_dev/results.md)). On the test it scores 0.959 on clean logs and
0.841 in its worst case (merged messages). Until 2026-12-24 the demo served seed 1 (worst case 0.969),
picked by a check that shared its word lists with the test. Choosing it for its better test score would
be choosing on test data.

</details>

<details>
<summary><b>A second system with natural drift: BGL</b></summary>

<br>

BGL's later logs really changed: 61% of its test windows contain message types never seen in training.

| Trained on | Model | PR-AUC | F1 |
|---|---|---|---|
| BGL | DriftSense | **0.532 ± 0.042** | 0.365 ± 0.083 |
| BGL | LightGBM | 0.487 ± 0.003 | **0.504 ± 0.022** |
| BGL | Isolation Forest | 0.327 | 0.362 |
| BGL | DeepLog | 0.171 | 0.244 |
| BGL | PCA | 0.075 | 0.192 |
| HDFS only (zero-shot) | DriftSense | 0.045 | 0.132 |

DriftSense ranks anomalies best, but LightGBM gives the better alerts (F1). Using the HDFS model
directly on BGL fails, and fine-tuning it with 1% or 5% of BGL labels is worse than training from
scratch.

</details>

<details>
<summary><b>How big is a deployment?</b></summary>

<br>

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

Not included: Python itself. The Docker image was not measured. More in
[Deployment size](docs/architecture.md#deployment-size).

</details>

## Limitations

- **Clean logs:** LightGBM on message counts is slightly better (0.991 against 0.969).
- **Natural drift:** on BGL, DriftSense has no F1 advantage, and transfer from HDFS to BGL fails. The
  strong robustness results come from *simulated* changes on HDFS.
- **New messages:** in the demo's "new message" update, the model still catches all 147 anomalies but
  ends with 46 false alerts, and the impact score stays at 0.
- **Training runs vary:** under rewording, v1.1 ranges from 0.315 to 0.994 between runs.
- **Conformal guarantee:** exact on exchangeable data (a 5% target gives 5.02%), but it breaks on the
  later test period (59%), and the monitor does not notice that shift.
- **Monitor blind spots:** merged and reordered messages raise no alarm.

DriftSense is a research project, not a ready-made detector for any system. See the
[model card](docs/model_card.md) for the intended use.

## Getting started

You need Python 3.11 with [uv](https://docs.astral.sh/uv/), and Node.js 22 or newer for the dashboard.

```bash
git clone https://github.com/lakkarsunanditha14/driftsense.git
cd driftsense
uv sync
uv run pytest        # 143 tests, no dataset needed
```

The trained model is not stored in git. Build it first
([Reproduce the experiments](#reproduce-the-experiments)), then start the API and the dashboard:

```bash
uv run uvicorn driftsense.serve.app:app --port 8000    # API docs: http://localhost:8000/docs
```

```bash
cd frontend
npm install
npm run dev                                            # dashboard: http://localhost:5173
```

Score a session of log lines (in PowerShell, write `curl.exe`):

```bash
curl http://localhost:8000/score -H "Content-Type: application/json" -d "@src/driftsense/serve/example_session.json"
```

The answer, shortened:

```json
{
  "score": -9.308,
  "alert": false,
  "threshold": -1.591,
  "n_lines": 13,
  "n_new_templates": 0,
  "top_lines": [{ "position": 9, "attention": 0.220 }]
}
```

`npm run build` lets the API serve the dashboard at `/`. The [`Dockerfile`](Dockerfile) packages both
on port 7860.

## Reproduce the experiments

<details>
<summary><b>Build the data and train the model</b></summary>

<br>

1. Get **HDFS_v1** (and **BGL** for E5) from [Loghub](https://github.com/logpai/loghub) into
   `data/raw/`. The DVC pointer files record the exact archives.
2. Prepare the data and train v1.0:

```bash
uv run python -m driftsense.data.ingest --input data/raw/HDFS_v1/HDFS.log --output data/interim/hdfs_lines
uv run python -m driftsense.data.split --lines data/interim/hdfs_lines --out data/interim
uv run python -m driftsense.data.parse --lines data/interim/hdfs_lines --split data/interim/hdfs_split.json --out data/interim
uv run python -m driftsense.data.sessions --interim data/interim --labels data/raw/HDFS_v1/preprocessed/anomaly_label.csv --out data/processed
uv run python -m driftsense.data.validate data/processed/hdfs_sessions.parquet
uv run python -m driftsense.features.embeddings
uv run python -m driftsense.evaluate.run_driftsense --config configs/e1_driftsense_full.yaml
```

3. Train v1.1, pick the model to serve on validation, and build the serving files:

```bash
rm results/E9_augment/partial_seed*.json
rm results/E9_augment_seeds5to9/partial_seed*.json
uv run python -m driftsense.evaluate.run_e2 --config configs/e9_augment.yaml
uv run python -m driftsense.evaluate.run_e2 --config configs/e9d_seeds5to9.yaml
uv run python -m driftsense.evaluate.run_selection --config configs/e9c_selection_dev.yaml
uv run python -m driftsense.serve.bundle --config configs/serve.yaml
uv run python -m driftsense.serve.replay --config configs/serve.yaml
```

The two `rm` lines matter: a run whose saved result (`partial_seed*.json`) already exists is skipped, so
without them no v1.1 model is trained. Git can restore the files. Training takes about 10 minutes per
seed on a laptop CPU.

</details>

<details>
<summary><b>Run a single experiment</b></summary>

<br>

Each experiment has one config file:
`uv run python -m driftsense.evaluate.<name> --config configs/<file>.yaml`

| Experiment | Script | Config |
|---|---|---|
| E1: clean logs | `run_baselines`, `run_deeplog`, `run_driftsense` | `e1_baselines`, `e1_deeplog`, `e1_driftsense_full` |
| E2: DriftBench | `run_e2` | `e2_driftbench` |
| E3: conformal thresholds | `run_conformal` | `e3_conformal` |
| E4: recalibration | `run_adaptation` | `e4_adaptation` |
| E5: BGL and transfer | `run_e5` | `e5_bgl` |
| E6: explanations | `run_explain` | `e6_explain` |
| E7: speed | `run_efficiency` | `e7_efficiency` |
| E8: ablations | `run_ablations` | `e8_ablations` |
| E9: v1.1 | `run_e2`, `run_recalibration`, `run_selection` | `e9_augment`, `e9b_recalibration`, `e9c_selection_dev` |
| E10: compound drift | `run_compound` | `e10_compound` |
| E11: fingerprint | `run_fingerprint` | `e11_fingerprint` |
| E12: impact score | `run_impact` | `e12_impact` |

E10, E11 and E12 run in stages, so they also need `--stage`:

- E10: `dev`, `score`, `monitor`, `report`
- E11: `dev`, `test`
- E12: `dev`, `test`, `real`, `report`

Experiments that keep partial files skip the parts already saved in `results/`.

</details>

## Project structure

```text
driftsense/
├── src/driftsense/    data, features, models, drift, evaluate, explain, export, serve
├── configs/           one YAML file per experiment
├── results/           saved results of every experiment
├── tests/             143 tests
├── frontend/          React + TypeScript dashboard
├── docs/              report, experiments, architecture, model card
└── deploy/            Hugging Face Space upload
```

## Documentation

| Document | What is in it |
|---|---|
| [Technical report (PDF)](docs/report/DriftSense_report.pdf) | The whole project in 11 pages |
| [Experiments](docs/experiments.md) | Every experiment, with error analysis and negative results |
| [Architecture](docs/architecture.md) | How the parts fit together, API and deployment size |
| [Model card](docs/model_card.md) | Intended use, training data and known limits |
| [Scope changelog](docs/CHANGELOG_SCOPE.md) | Every change of plan, and why |
| [Contributing](CONTRIBUTING.md) | How to set up, test and propose a change |

## Citation

If you use DriftSense, please cite this repository (see [`CITATION.cff`](CITATION.cff), or the
**Cite this repository** button on GitHub) and the Loghub paper below.

## Licence and data

The code is released under the [MIT licence](LICENSE). The licence covers the code only, not the logs.

Log data comes from [Loghub](https://github.com/logpai/loghub): HDFS (Xu et al., "Detecting Large-Scale
System Problems by Mining Console Logs", SOSP 2009) and BGL. Loghub's datasets are free for research or
academic work, provided that any use or distribution refers to the loghub repository and cites:

> Jieming Zhu, Shilin He, Pinjia He, Jinyang Liu, Michael R. Lyu. "Loghub: A Large Collection of System
> Log Datasets for AI-driven Log Analytics." IEEE ISSRE, 2023.

The raw logs are not stored in this repository. This is a non-commercial student research project.

The parser is a compact implementation of Drain (He et al., ICWS 2017). Built with
[Sentence Transformers](https://github.com/UKPLab/sentence-transformers),
[ONNX Runtime](https://github.com/microsoft/onnxruntime) and
[FastAPI](https://github.com/fastapi/fastapi).
