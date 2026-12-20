---
title: DriftSense
emoji: 📈
colorFrom: blue
colorTo: gray
sdk: static
app_file: index.html
pinned: false
short_description: Drift-robust, calibrated log anomaly detection demo
---

# DriftSense

Demo of DriftSense, a log anomaly detector that reads each log message by its meaning,
so it keeps working when a software update rewords its log messages.

This free Space is static (no Python server), so it plays back a **recording of the real
model**: every verdict, score and explanation was produced by the trained model running
the live replay on a laptop. To score your own logs, run DriftSense locally (API on
port 8000 with `uv run uvicorn driftsense.serve.app:app`, or the Dockerfile).

- **Live monitor:** plays back the real model scoring 57,176 HDFS log lines block by
  block as they arrived (147 of 147 anomalies caught, 0 false alarms in the final verdicts).
- **Score logs:** two real example sessions with the model's answers: score, alert,
  conformal p-value and the lines the model weighed most.
- **Drift lab** and **Benchmarks:** the saved experiment results, including the ones
  DriftSense loses.

The full service (REST API with `/score`, `/health` and a `/ws/stream` WebSocket) runs on
CPU with an ONNX model at about 3 ms per session.

## Data and licence notice

The replayed logs are a slice of the HDFS dataset (Xu et al., "Detecting Large-Scale
System Problems by Mining Console Logs", SOSP 2009), obtained from **Loghub**:
https://github.com/logpai/loghub

Loghub's terms: the datasets are freely available for research or academic work, subject
to the condition that any usage or distribution refers to the loghub repository URL
(https://github.com/logpai/loghub) and cites the loghub paper. "The above license notice
shall be included in all copies of the datasets." (Loghub licence notice, Zenodo record
8196385.)

> Jieming Zhu, Shilin He, Pinjia He, Jinyang Liu, Michael R. Lyu. "Loghub: A Large
> Collection of System Log Datasets for AI-driven Log Analytics." IEEE International
> Symposium on Software Reliability Engineering (ISSRE), 2023.

This Space is a non-commercial student research project.
