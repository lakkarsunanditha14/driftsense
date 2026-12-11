# DriftSense: Research Notes (Phase 1)

Plain-English summaries of the papers DriftSense builds on. Read this instead of the full papers.
Each paper ends with a **"Say this in an interview"** line.

---

## 1. DeepLog (Du et al., ACM CCS 2017)

**Problem:** finding failures hidden in huge system logs automatically.

**How it works:**
1. **Parse:** every log line becomes a **log key**, its template ID (e.g. `E5` = "Receiving block * src: * dest: *").
2. **Learn normal behaviour:** an **LSTM** is trained *only on normal logs*. It looks at the last *h* keys (e.g. 10) and predicts a probability for **what the next key should be**.
3. **Detect:** if the key that actually appears is **not among the top-g most likely predictions**, the line is flagged as an anomaly.
4. **Extras:**
   - a second model checks parameter values, such as unusual timings
   - it can update itself when an engineer marks a false alarm

**Datasets:** HDFS (Hadoop) and OpenStack logs.

**Weakness, and DriftSense's reason to exist:**
- DeepLog only knows a **fixed list of keys** seen during training.
- After a software update, a message that is reworded or new gets an **unknown key**, which leads to false alarms or missed failures until the model is retrained.
- Keys are just numbers: `E5` and `E6` look completely unrelated even if their messages are almost identical.

**Say this in an interview:** "DeepLog models normal log-key sequences with an LSTM and flags unexpected next keys, but its closed vocabulary of template IDs makes it fragile when log statements change."

---

## 2. LogRobust (Zhang et al., ESEC/FSE 2019, Microsoft)

**Problem:** real logs are **unstable**. Developers change log messages, and parsers make mistakes.

**How it works:**
- Instead of template IDs, each template's **words** are turned into a **semantic vector** (word embeddings + TF-IDF weighting), so similar messages get similar vectors.
- An **attention-based Bi-LSTM** classifies each session as normal or anomalous. This is **supervised**: it needs labels.
- Tested by **injecting synthetic changes** into HDFS logs, and on real Microsoft service logs.

**Weakness:**
- It relies on correct parsing.
- It has no calibrated alert threshold.
- It doesn't detect *when* drift happens or adapt cheaply afterwards.

**Say this in an interview:** "LogRobust showed that semantic template vectors make detectors robust to log changes. DriftSense builds on that idea and adds a drift benchmark, calibrated thresholds and adaptation."

---

## 3. "Log-based Anomaly Detection with Deep Learning: How Far Are We?" (Le & Zhang, ICSE 2022)

**What they did:** re-tested 5 popular deep models (including DeepLog and LogRobust) on 4 public datasets under **realistic conditions**.

**Key findings:**
- **Chronological vs random split:** results drop when you train on the past and test on the future, as happens in real life. Random splits **leak future information** and inflate scores.
- **Data noise** (wrong labels, parsing errors) hurts the models a lot.
- Many models perform **worse than their original papers claimed**.

**Why it matters for us:** it is the reason DriftSense uses a **chronological split**, **leakage checks** and **strong simple baselines**.

**Say this in an interview:** "I followed the ICSE'22 lesson: chronological splits only, because random splits inflate log-anomaly results."

---

## 4. "Try with Simpler" (arXiv 2308.12612)

**Point:** a carefully improved **PCA** can match complex deep models on log anomaly detection, and is far faster.

**Why it matters for us:** we **must** include PCA and other simple baselines, and only claim a deep model is better if the numbers prove it.

**Say this in an interview:** "Simple baselines are strong in this field, so every DriftSense model is compared against PCA, Isolation Forest and LightGBM."

---

## 5. Loghub (He et al., arXiv 2008.06448) and Loghub-2.0 (ISSTA 2024)

**What it is:** the standard free collection of real system logs.
- **HDFS_v1:** about 11.2M lines; anomaly labels per block.
- **BGL:** about 4.75M lines; labels per line.

Loghub-2.0 adds better template annotations for evaluating log parsers.

**Why it matters for us:** this is our data source. We cite it in the README and the report.

---

## 6. Conformal prediction (Angelopoulos & Bates, arXiv 2107.07511)

**Idea in one line:** take a model's scores on a held-out set of **normal** sessions and set the alert threshold at a chosen percentile. Then the **false-alarm rate is mathematically guaranteed to be at most α** (e.g. 1%), as long as future data looks like the calibration data.

**Why it matters for us:**
- This is contribution **C2**, calibrated alerts.
- When logs drift, the guarantee breaks. We **measure** that, then fix it with recalibration (contribution **C3**).

**Say this in an interview:** "Conformal calibration turns raw anomaly scores into alerts with a guaranteed false-alarm rate, under exchangeability. Drift breaks that assumption, so DriftSense monitors drift and recalibrates."

---

## How DriftSense goes further (our 4 contributions)

| Gap in prior work | DriftSense contribution |
|---|---|
| No standard way to measure robustness to log changes | **C1 DriftBench:** controlled template mutations at 0–30%, applied to every model |
| Arbitrary alert thresholds | **C2 Conformal alerting:** a guaranteed false-alarm rate |
| No detection of drift or cheap recovery | **C3 Drift monitor + adaptation:** detect drift, recover in CPU-minutes |
| Explanations rarely tested | **C4 Faithfulness-tested line explanations** |

> **Honesty rule:** we say "to our knowledge" and cite these papers. We never claim nobody has done this.
