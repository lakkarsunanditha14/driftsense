<div align="center">

<h1>
  <a href="https://huggingface.co/spaces/nanditha-lakkarsu/driftsense"><img src="docs/assets/banner.svg" width="100%" alt="DriftSense: Detecting Failures, Not Rewordings, in Evolving System Logs. A reworded normal block scores -7.5 and stays below the alert line. A real failure scores 10.2 and raises an alert."></a>
</h1>

**Built to survive software updates.** It reads what a log message *means*, not its exact wording.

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
  [where it loses](#-limits).

<p align="center">
  <a href="#-demo">Demo</a> ·
  <a href="#-how-it-works">How it works</a> ·
  <a href="#-results">Results</a> ·
  <a href="#-inside-an-alert">Inside an alert</a> ·
  <a href="#-limits">Limits</a> ·
  <a href="#-get-started">Get started</a> ·
  <a href="#-reproduce">Reproduce</a> ·
  <a href="#-learn-more">Learn more</a>
</p>

## 🎬 Demo

**[Open the live demo](https://huggingface.co/spaces/nanditha-lakkarsu/driftsense)**: nothing to
install. It plays back a recording of the real model; [run it locally](#-get-started) to score your
own logs.

![The live monitor during a simulated software update: the drift alarm is on, and the panel lists three reworded messages next to their original wording.](docs/assets/dashboard.png)

*The live monitor after a simulated update reworded three common messages. The alarm is on, each new
wording is matched to its original, and the alerts did not change.*

## 🧠 How it works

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

## 📊 Results

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/heatmap_dark.svg">
    <img src="docs/assets/heatmap_light.svg" width="100%" alt="Heatmap of test F1 with 20% of the logs changed. DriftSense v1.1 stays between 0.847 and 0.969 in every row. LightGBM scores 0.991 on unchanged logs and falls to about 0.05 when messages are reworded. The same numbers are in the table below.">
  </picture>
</p>

v1.1 is rarely the best on a single change, but it is the only model that never collapses. On unchanged
logs **LightGBM is slightly better**, and v1.0 is better when messages are only reworded.

<details>
<summary><b>The same numbers as a table, and how they were measured</b></summary>

<br>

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

</details>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/curves_dark.svg">
    <img src="docs/assets/curves_light.svg" width="100%" alt="Test F1 as the share of changed logs grows from 0 to 30%, for reworded, merged and new messages. LightGBM and DeepLog collapse at 5% when messages are reworded or merged. DriftSense v1.1 falls slowly, but its training runs differ a lot. LightGBM is best for new messages.">
  </picture>
</p>

The shaded band is honest too: some training runs of v1.1 are much weaker than others, so the model to
deploy has to be [chosen with care](docs/experiments.md#step-0-how-reliable-is-seed-selection-e9d-e9e).

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/findings_dark.svg">
    <img src="docs/assets/findings_light.svg" width="100%" alt="Three findings. F1 under rewording is 0.960 with meaning and 0.387 with template IDs. The impact score has a rank correlation of 0.896 with the real F1 loss, the drift alarm 0.267. On BGL, DriftSense has an F1 of 0.365 and LightGBM 0.504.">
  </picture>
</p>

<p align="center">
  <a href="docs/experiments.md">All twelve experiments, with error analysis and negative results →</a>
</p>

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

## 🔍 Inside an alert

![An alert opened in the dashboard: a list of alerts on the left, and on the right the score, the alert line, the p-value and every log line with a bar showing its weight.](docs/assets/explanation.png)

*A real anomaly, opened during the reworded update. The dark bars show which lines the model weighed
most (here line 14). The purple tags mark wording it never saw in training.*

## 🚧 Limits

> [!WARNING]
> DriftSense is a research project, not a ready-made detector for any system. The strong robustness
> results come from *simulated* changes on HDFS.

| ✅ Works well | ❌ Does not work yet |
|---|---|
| Reworded, split and merged messages | **Natural drift:** no F1 advantage on BGL, and moving the HDFS model to BGL fails |
| Updates that reword *and* add messages (F1 0.772, LightGBM 0.055) | **Some new messages:** in the demo's "new message" update it catches all 147 anomalies but ends with 46 false alerts |
| Spotting reworded text without labels | **Merged or reordered messages:** the monitor does not notice them |
| Conformal p-values on data like the calibration data (a 5% target gives 5.02%) | **Time shift:** the same target gives 59% on the later test period, and the monitor does not notice |
| About 3 ms per session on a laptop CPU | **Stable training:** under rewording, v1.1 runs range from 0.315 to 0.994 |

The [model card](docs/model_card.md) describes the intended use.

## 🚀 Get started

<p align="center">
  <img src="https://img.shields.io/badge/Python-24292f?style=for-the-badge&logo=python" alt="Python">
  <img src="https://img.shields.io/badge/PyTorch-24292f?style=for-the-badge&logo=pytorch" alt="PyTorch">
  <img src="https://img.shields.io/badge/ONNX_Runtime-24292f?style=for-the-badge&logo=onnx" alt="ONNX Runtime">
  <img src="https://img.shields.io/badge/FastAPI-24292f?style=for-the-badge&logo=fastapi" alt="FastAPI">
  <img src="https://img.shields.io/badge/React-24292f?style=for-the-badge&logo=react" alt="React">
  <img src="https://img.shields.io/badge/TypeScript-24292f?style=for-the-badge&logo=typescript" alt="TypeScript">
  <img src="https://img.shields.io/badge/Docker-24292f?style=for-the-badge&logo=docker&logoColor=2496ED" alt="Docker">
</p>

**1. Install and test.** You need Python 3.11 with [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/lakkarsunanditha14/driftsense.git
cd driftsense
uv sync
uv run pytest        # 143 tests, no dataset needed
```

> [!NOTE]
> The trained model is not stored in git. [Build it](#-reproduce) before steps 2 to 4, or just open the
> [live demo](https://huggingface.co/spaces/nanditha-lakkarsu/driftsense).

**2. Start the API.** Its documentation appears at http://localhost:8000/docs.

```bash
uv run uvicorn driftsense.serve.app:app --port 8000
```

**3. Open the dashboard.** You need Node.js 22 or newer. It runs at http://localhost:5173.

```bash
cd frontend
npm install
npm run dev
```

**4. Score your own logs.** In PowerShell, write `curl.exe`.

```bash
curl http://localhost:8000/score -H "Content-Type: application/json" -d "@src/driftsense/serve/example_session.json"
```

<details>
<summary><b>Example answer</b></summary>

<br>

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

</details>

> [!TIP]
> `npm run build` lets the API serve the dashboard at `/`. The [`Dockerfile`](Dockerfile) packages both
> on port 7860.

## 🧪 Reproduce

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

<details>
<summary><b>Project structure</b></summary>

<br>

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

</details>

## 📚 Learn more

<table>
  <tr>
    <td width="33%">📄 <b><a href="docs/report/DriftSense_report.pdf">Technical report</a></b><br>The whole project in 11 pages</td>
    <td width="33%">📈 <b><a href="docs/experiments.md">Experiments</a></b><br>Every result, also the negative ones</td>
    <td width="33%">🏗 <b><a href="docs/architecture.md">Architecture</a></b><br>How the parts fit together</td>
  </tr>
  <tr>
    <td width="33%">🪪 <b><a href="docs/model_card.md">Model card</a></b><br>Intended use and known limits</td>
    <td width="33%">🧭 <b><a href="docs/CHANGELOG_SCOPE.md">Scope changelog</a></b><br>Every change of plan, and why</td>
    <td width="33%">🤝 <b><a href="CONTRIBUTING.md">Contributing</a></b><br>Set up, test, propose a change</td>
  </tr>
</table>

If you use DriftSense, please cite it with the **Cite this repository** button
([`CITATION.cff`](CITATION.cff)) and cite the Loghub paper below.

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
