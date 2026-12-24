# DriftSense architecture

DriftSense has two halves:

- **Offline pipeline:** turns raw logs into sessions, trains the models and runs the
  experiments (E1 to E8).
- **Online service:** scores logs as they arrive and shows them in a dashboard.

They share one package, `src/driftsense/`. The service loads a single folder,
`models/serving/`, that the offline side builds.

```mermaid
flowchart TB
    subgraph offline [Offline pipeline]
        raw[HDFS.log<br/>Loghub] --> ingest[data.ingest<br/>lines to Parquet]
        ingest --> split[data.split<br/>chronological 60/10/10/20]
        split --> parse[data.parse<br/>Drain, fit on train only]
        parse --> sess[data.sessions<br/>group by block, time gaps, labels]
        parse --> emb[features.embeddings<br/>MiniLM, cached per template]
        sess --> train[models.driftsense<br/>Transformer training]
        emb --> train
        train --> evals[evaluate.run_*<br/>E1 to E8, results/]
        train --> bundle[serve.bundle<br/>ONNX model, templates, thresholds]
    end
    subgraph online [Online service]
        bundle --> svc[serve.service<br/>parse, embed, score, explain]
        svc --> api[serve.app<br/>FastAPI: REST and WebSocket]
        api --> ui[frontend<br/>React dashboard]
    end
```

## Offline pipeline

| Step | Module | Input | Output |
|---|---|---|---|
| Ingest | `data.ingest` | `data/raw/HDFS_v1/HDFS.log` | one row per line: time, level, component, text, block IDs |
| Split | `data.split` | lines | chronological split by the time of each block's first line |
| Parse | `data.drain` + `data.parse` | training lines only | template per line; unseen lines get the "unknown" ID |
| Sessions | `data.sessions` | parsed lines + labels | 575,061 sessions: template IDs, time gaps, label |
| Validate | `data.validate` | sessions | schema and leakage checks |
| Embed | `features.embeddings` | template texts | 384-d MiniLM vectors, cached on disk by text |
| Train | `models.driftsense` | sessions + vectors | model checkpoint per seed |
| Baselines | `models.baselines`, `models.deeplog` | counts / ID sequences | LightGBM, Isolation Forest, PCA, DeepLog |
| Drift | `drift.driftbench`, `drift.monitor`, `drift.adapt` | test sessions | changed logs, drift alarms, recalibration |
| Explain | `explain.explain` | model + session | attention and occlusion scores per line |
| Export | `export.onnx_model` | checkpoint | ONNX FP32 and INT8 graphs |

Three rules keep the results honest:

1. **Split by time, not at random.** A random split inflates clean F1 by about 3.5 points (E8).
2. **Fit the parser on training lines only.** Otherwise the test logs leak into the templates.
3. **Choose thresholds on validation, never on test.**

Every experiment reads one YAML file in `configs/` and writes `results/<name>/`. Runs are also
logged to a local MLflow database.

## The model

```
session lines -> template rows -> frozen MiniLM vectors (384)
              -> Linear to 64-d + time-gap encoding + position
              -> 1 Transformer layer (4 heads) -> attention pooling -> MLP -> probability
```

The template table is a lookup table *outside* the network. Adding a new or reworded message
only adds a row, so the ONNX graph never needs re-exporting. A unit test checks that ONNX and
PyTorch give the same scores. See the [model card](model_card.md) for training details.

## Online service

**The bundle** (`models/serving/`, built by `serve.bundle`):
- `model.onnx`: the ONNX FP32 model;
- `templates.json`: template texts, which rebuild the Drain parser exactly;
- `vectors.npz`: the MiniLM vector of every template;
- `calibration.json`: the alert threshold (best F1 on validation) and the sorted
  calibration-normal scores for conformal p-values.
- `monitor.json` and `monitor.npz`: the drift monitor's thresholds and its reference sample of
  normal traffic (v1.1).
- `fingerprint.npz`: the drift fingerprint's reference, clean ranges and similarity limit.

**`serve.service`** does the work for each request:

1. Parse each line with the rebuilt Drain parser.
2. If a message is new, embed its text with MiniLM and add it to the table (this is how the
   service "learns" a template online).
3. Score the session with ONNX Runtime, about 3 ms.
4. Return the score, the alert, the conformal p-value and, for each line, its attention
   weight and whether its template is new.

**`serve.app`** (FastAPI) exposes it:

| Endpoint | What it does |
|---|---|
| `GET /health` | status, version and facts about the loaded model |
| `POST /score` | score one session sent as raw log lines |
| `GET /templates` | the known templates, including ones learned while serving |
| `GET /replay` | facts about the built-in replay log |
| `WS /ws/stream?speed=&idle_s=&drift=` | live stream: replays real test logs at a chosen speed; `drift=reword` or `new_message` simulates a software update half-way through |
| `/` | the built React dashboard, when `frontend/dist` exists |

### Live stream

`serve.replay` holds the first 5 minutes of the test split: 3,009 blocks, 57,176 lines and
147 anomalies. It plays them back as if they were arriving now.

1. `SessionTracker` groups lines by block ID.
2. When a block has been quiet for `idle_s` seconds of log time (default 60), it is scored
   and gets a **provisional** verdict.
3. At the end, every block gets its **final** verdict.

Final verdicts equal the offline scores (largest difference 5.5e-5). In the full replay,
147 of 147 anomalies are caught with 0 final false alarms.

### Dashboard

The dashboard is React 19 + TypeScript, built with Vite. It has five views:

| View | What it shows |
|---|---|
| Live monitor | streaming score chart, the drift monitor panel and the flagged-session feed, with the lines behind each alert |
| Score logs | paste or pick log lines and score them |
| Drift lab | E2 curves for every model and change type |
| Benchmarks | E1, E5, E7 and E8 results |
| Model | how the model works |

The Drift lab and Benchmarks data comes from `results/` through `serve.dashboard_data`.

## Deployment

| Target | How | Why |
|---|---|---|
| Local | `uvicorn driftsense.serve.app:app` + `npm run dev` | development |
| Docker | multi-stage `Dockerfile`: build the dashboard with Node, install the `serve` dependency group with uv (CPU-only torch), then copy the bundle; port 7860 | the full live service in one image |
| GitHub Actions | `.github/workflows/ci.yml`: ruff, pytest, dashboard lint and build, Docker build | every push |
| Hugging Face Space | static site: the dashboard built in demo mode plays a recording of the real model (`serve.record_demo`) | Docker Spaces need a paid plan; a static Space is free |

### Deployment size

Measured from the files on 2026-12-24 (1 MB = 1024 KB = 1,048,576 bytes). The 216-452 KB quoted for
DriftSense is only the first row.

| Part | Files | Bytes | Size |
|---|---|---|---|
| ONNX model | `model.onnx` (FP32, served) | 462,863 | 452 KB |
| MiniLM encoder | `model.safetensors` | 90,868,376 | 86.7 MB |
| MiniLM tokenizer and config | 10 small files | 710,039 | 0.7 MB |
| Templates and embeddings | `templates.json`, `vectors.npz` | 72,747 | 71 KB |
| Calibration | `calibration.json` | 604,069 | 590 KB |
| Drift monitor | `monitor.json`, `monitor.npz` | 553,603 | 541 KB |
| Drift fingerprint | `fingerprint.npz` | 95,521 | 93 KB |
| **Needed to run** | | **93,367,218** | **89.0 MB** |
| Optional | `minilm_cache.npz` (embeddings of texts seen in the experiments) | 3,915,934 | 3.7 MB |
| Demo only | `replay.log`, `replay_labels.json` | 8,167,061 | 7.8 MB |
| Python packages | 63 packages of the `serve` install, Windows, CPU | 1,047,568,773 | 999 MB |

- The largest packages are PyTorch (462 MB), Polars (161 MB), SciPy (105 MB), Transformers (53 MB) and
  ONNX Runtime (48 MB). Linux packages differ in size.
- Not measured: Python itself and the Docker image (it was not built on this laptop).
- The INT8 export (221,353 bytes, 216 KB) was measured in E7 for v1.0 and is not served.

The demo recording is the real model's output on the replay log, not made-up data. In the
static demo, only scoring of new, custom lines needs the live service.

## Drift monitor in the live service (v1.1)

- `serve.bundle` fits the monitor with the P6.3 recipe on validation (reference = first 40%,
  thresholds from clean windows of the next 30%) and saves `monitor.json` and `monitor.npz`.
- During the replay, every 300 scored verdicts form one window. The stream sends a `drift`
  event with the three signals, their limits and whether an alarm fired.
- Verdicts can be provisional (a block still open), so a block may count more than once. On
  the real replay this raises no alarm (0 of 41 checks).
- The dashboard shows a status line, one mark per check and the latest signal values.
- `serve.explain` adds two fields to every `drift` event. `changes` is the drift fingerprint (E11)
  of the last 300 verdicts. `impact` is the Drift Impact Score (E12), a label-free drift impact
  proxy, over the last 1,500 verdicts, the window size it was tested on. It says how much the alerts
  depend on the new texts, not how much F1 is lost. With fewer than 10 alerts (or none, where the score
  is defined as 0) the dashboard shows no rating.
- The dashboard shows them on an alarm, or as soon as new texts appear. Both need MiniLM; without
  it the service runs as before and leaves the fields out.

| Replay (v1.1, seed 6) | Drift alarms | Anomalies caught | False alerts |
|---|---|---|---|
| Real logs | 0 / 41 | 147 / 147 | 0 |
| Rewording update half-way | 34 / 41, from the third check after the update | 147 / 147 | 0 |
| New message half-way (20% of blocks) | 18 / 41, on and off | 147 / 147 | 46 |

These are the numbers of the deployed model, seed 6. Seed 1, served until 2026-12-24, gave the same
table except for 2 false alerts in the last row. The impact score stays at 0 in all three replays
(at most 0.8). For the new message that is misleading: the fingerprint takes it for a rewording of
"Verification succeeded", so the 46 false alerts are not seen.

## What is offline only

**Recalibration** (A1, E4) is still offline: the service shows the alarm and advises it, but
does not change its own alert line.

## Tests and quality

- 143 pytest tests: parsing, sessions, the model, conformal, DriftBench, the monitor, ONNX
  parity, the API, the stream and the demo recording.
- ruff for lint and format, and pre-commit hooks.
- `docs/CHANGELOG_SCOPE.md` records every change of plan and why.
