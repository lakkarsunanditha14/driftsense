# DriftSense: experiment results and error analysis (HDFS)

All numbers below were measured. They come from the result files linked in each section, which
were produced by the scripts in `src/driftsense/evaluate/`.

**Protocol.**
- **Split:** chronological, 60% train, 10% validation, 10% calibration, 20% test (575,061 sessions).
- **Parsing:** the parser is fitted on training lines only.
- **Thresholds:** chosen on validation, never on test.
- **Seeds and intervals:** 5 seeds unless stated, with 95% intervals (bootstrap or across seeds).

## E1: clean, in-distribution benchmark
Files: [results/E1_baselines](../results/E1_baselines/results.md), [E1_deeplog](../results/E1_deeplog/results.md), [E1_full](../results/E1_full/results.md)

| Model | Test PR-AUC | Test F1 |
|---|---|---|
| LightGBM (supervised, counts) | 0.9997 | 0.991 |
| **DriftSense Transformer (ours, 77k params)** | **0.996** | **0.973** |
| PCA (semi-supervised) | 0.931 | 0.873 |
| Isolation Forest (unsupervised) | 0.737 | 0.568 |
| DeepLog LSTM | 0.607 | 0.718 |

On clean HDFS the count-based LightGBM is the best model. DriftSense is second, and well ahead
of DeepLog.

## E2: robustness under DriftBench drift (headline, C1)
Files: [results/E2_driftbench](../results/E2_driftbench/results.md), with the figure `fig_degradation.png`

F1 at r = 20% of log lines changed (5 seeds):

| Model | Clean | Reworded (insert, delete, synonym, split) | merge | unseen | order |
|---|---|---|---|---|---|
| **DriftSense** | 0.973 | **0.972–0.973** | 0.581 | 0.145 | 0.963 |
| LightGBM | 0.991 | 0.056 | 0.051 | **0.933** | 0.991 |
| DeepLog | 0.718 | 0.023–0.025 | 0.025 | 0.099 | 0.604 |
| PCA | 0.873 | 0.030 | 0.033 | 0.126 | 0.873 |
| Isolation Forest | 0.568 | 0.360–0.369 | 0.304 | 0.553 | 0.568 |

**Success target 1, the rewording drifts: met.** DriftSense's F1 change is about 0.000 with a
95% CI of about ±0.004. LightGBM changes by −0.93 and DeepLog by −0.69, so the intervals do not
overlap.

**Merge and unseen: not met.** The error analysis below explains why.

## E3: conformal thresholds (C2)
File: [results/E3_conformal](../results/E3_conformal/results.md)

**The method is exact on exchangeable data.** When calibrating on one half of the calibration
normals and testing on the other half, a 5% target gives a 5.02% false-alarm rate.

**On the real, later test period the guarantee breaks:** a 5% target gives 59% false alarms. The
test-period sessions are shorter (15 vs 19 lines) and faster (990 s vs 4,005 s), so time alone
causes drift. **Success target 2 is not met on HDFS.**

## C3: drift monitor
File: [results/P6_monitor](../results/P6_monitor/results.md)

| Situation | Windows with an alarm |
|---|---|
| Clean validation windows | 0% |
| insert, delete, synonym or split at ≥5% | 100% |
| unseen at 10% | 76% |
| unseen at 20% | 100% |
| merge and order | 0% (blind spot: no new text appears) |
| Real test-period timing shift | 2% (blind spot) |

## E4: adaptation after drift (C3)
File: [results/E4_adaptation](../results/E4_adaptation/results.md)

| Drift | A0: nothing | A1: recalibrate, 0 labels, about 1 s | A2: head fine-tune, 50 labels | A3: full retrain, 23k labels, 8–15 min |
|---|---|---|---|---|
| unseen @0.3 | 0.089 | **0.764** (recovers 75% of the loss) | 0.757 | 0.995 |
| merge @0.3 | 0.300 | **0.815** (recovers 75%) | 0.811 | 0.983 |

**Success target 3 (recover ≥50% of the loss): met by A1, with no labels.**

**Head fine-tuning (A2) never beats A1.** With only a few labelled anomalies it over-fits.

**Recalibrating without drift costs F1** (0.99 → 0.82). So recalibration must only run after the
monitor raises an alarm.

## E1 on BGL and E5: second system, and transfer from HDFS
File: [results/E5_bgl](../results/E5_bgl/results.md)

**Data.** BGL, the BlueGene/L supercomputer logs:
- 4,747,963 lines, grouped into 27,670 windows of 60 seconds, with 294 templates.
- The split is chronological, as for HDFS.
- 61% of test windows contain message types never seen in training. This is real, natural
  drift.
- There are 3 seeds, and the models use the HDFS-tuned settings (no BGL tuning).

| Labels | Model | Test PR-AUC | Test F1 |
|---|---|---|---|
| 100% | **DriftSense** | **0.532 ± 0.042** | 0.365 ± 0.083 |
| 100% | LightGBM | 0.487 ± 0.003 | **0.504 ± 0.022** |
| 100% | Isolation Forest | 0.327 | 0.362 |
| 100% | DeepLog | 0.171 | 0.244 |
| 100% | PCA | 0.075 | 0.192 |
| 0% | HDFS DriftSense, zero-shot | 0.045 | 0.132 |
| 1% (166 windows) | HDFS DriftSense + head fine-tune | 0.123 | 0.231 |
| 1% | DriftSense from scratch | 0.175 | 0.231 |
| 1% | LightGBM from scratch | **0.212** | **0.282** |
| 5% (830 windows) | HDFS DriftSense + head fine-tune | 0.122 | 0.252 |
| 5% | DriftSense from scratch | 0.244 | 0.336 |
| 5% | LightGBM from scratch | **0.394** | **0.361** |

**Results.**
- **DriftSense ranks anomalies best on BGL** (highest PR-AUC). However, its F1 is lower and
  varies between seeds.
- The validation-chosen threshold transfers poorly. Validation has a 2.3% anomaly rate and test
  has 7%, the same time-shift problem as in E3.
- **Every model is far below its HDFS level.** BGL with a chronological split is much harder.
- **Transfer from HDFS does not help.** With 1% or 5% of labels, the HDFS model with a
  fine-tuned head is worse than training from scratch, and LightGBM on the same few labels is
  best.
- The semantic embeddings give robustness to rewording *within* a system, but what normal
  behaviour looks like is system-specific. **The E5 transfer goal is not met.**

## E6: explanation faithfulness (C4)
File: [results/E6_explain](../results/E6_explain/results.md)

Test: remove the top-k lines that a method blames, and measure how far the score drops compared
with removing k random lines (500 correctly flagged anomalies).

| k | Occlusion | Attention | Random |
|---|---|---|---|
| 1 | **+6.8** | +5.5 | 0 |
| 2 | +0.6 | **+6.4** | 0 |

**Both methods are faithful.**
- **Occlusion** is best at finding the single most important line.
- **Attention** is better for groups of lines: when the same error repeats, removing one copy
  barely changes the score.

## E7: efficiency (PyTorch vs ONNX Runtime, CPU, 4 threads)
File: [results/E7_efficiency](../results/E7_efficiency/results.md)

| Engine | Size | Test F1 | Latency per session, median / p95 | Batch throughput |
|---|---|---|---|---|
| PyTorch FP32 | 378 KB | 0.9736 | 6.46 / 8.52 ms | 11.3k sessions/s |
| ONNX FP32 | 452 KB | 0.9736 (identical alerts) | **2.66 / 4.35 ms** | 9.0k sessions/s |
| ONNX INT8 | **216 KB** | 0.9742 (2 of 115k alerts differ) | 2.50 / 3.98 ms | 9.4k sessions/s |

Measured on v1.0, seed 0; the served v1.1 model has the same network and the same file sizes. (Corrected on
2026-12-24: earlier versions of this table showed latencies that did not match the result file.)

The sizes are the model file only, not a deployment: see
[Deployment size](architecture.md#deployment-size).

**ONNX FP32 reproduces PyTorch exactly.** The largest score difference is 1e-5.

**ONNX is 2.4× faster per single session** (median), which is what one API call costs. Counting the
network alone, it is 3.7× faster.

**Success target 4 (p95 under 50 ms with INT8): met, at 3.98 ms.**

Two honest caveats:
- **INT8 halves the model size but is hardly faster than FP32** (2.50 against 2.66 ms). The model is
  tiny (77k parameters), so quantising and de-quantising cost almost as much as they save.
- **For large batches, PyTorch is faster:** 11.3k sessions per second against 9.0k.
- **Serving choice:** ONNX FP32 for low-latency, one-session-at-a-time API calls.

**The template table stays outside the ONNX graph.** New or reworded templates are added as
table rows without re-exporting the model, and a unit test checks that the scores stay identical
to PyTorch.

## E8: ablations (3 seeds)
File: [results/E8_ablations](../results/E8_ablations/results.md)

| Variant | Clean F1 | synonym @0.2 | merge @0.2 |
|---|---|---|---|
| Full DriftSense | 0.959 | **0.960** | 0.331 |
| Template IDs instead of MiniLM vectors | 0.984 | **0.387 ± 0.34** | 0.167 |
| No time-gap encoding | 0.969 | 0.968 | 0.363 |
| Mean pooling instead of attention | 0.948 | 0.947 | **0.745** |
| Focal loss | 0.947 | 0.948 | 0.404 |
| Random split (leakage check) | **0.994** | – | – |

**The semantic embeddings cause the rewording robustness.** Without them, F1 under rewording falls
from 0.96 to 0.39, even though clean F1 is higher.

**Time gaps do not help on HDFS.**

**Attention pooling trades merge robustness for explainability.**

**A random split inflates clean F1 by about 3.5 points.**

## v1.1, E9: benign-line augmentation (fix for `unseen`)
Files: [results/E9_augment](../results/E9_augment/results.md); config `configs/e9_driftsense_augment.yaml`

**Idea.** The error analysis (P7.3) showed that *any* extra line looks anomalous to v1.0, even a
known normal one. So during training, each session gets, with probability 0.1, one extra line
copied from a message that appears in normal sessions (anomaly rate ≤ 10%), at a random
position. Labels are unchanged. The rate and the "known messages only" choice were picked on a
validation quick check (10% of training data), not on test.

F1 at r = 20% (5 seeds, mean; PR-AUC in brackets):

| Model | Clean | insert | delete | synonym | split | merge | unseen | order |
|---|---|---|---|---|---|---|---|---|
| v1.0 DriftSense | 0.973 (0.996) | 0.972 | 0.973 | 0.973 (0.996) | 0.973 | 0.581 (0.911) | 0.145 (0.777) | 0.963 |
| v1.1 augmented | 0.977 (0.999) | 0.843 | 0.926 | 0.819 (0.997) | 0.906 | **0.866** (0.976) | **0.860** (0.989) | 0.967 |

- **`unseen` is fixed on average:** 0.145 → 0.860, and merge improves too (0.581 → 0.866), at no
  clean cost.
- **But rewording got worse on average** (synonym 0.973 → 0.819), with a large spread across
  seeds (std 0.29). Seeds 1 and 4 stay at 0.98–0.99 on every drift; seeds 0, 2 and 3 raise false
  alarms (seed 3: synonym precision 0.19).
- Recall stays at about 0.99 and PR-AUC at 0.997 everywhere, so the ranking is intact. The fragile
  seeds put their **threshold** in the wrong place once logs change.

## v1.1, E9b: label-free recalibration of the E9 models (negative result)
File: [results/E9b_recalibration](../results/E9b_recalibration/results.md)

E4 protocol: the first 20% of the drifted test period is unlabelled "recent traffic"; F1 is
measured on the remaining 80%. Three thresholds: A0 = validation threshold, A1 = conformal at
α = 0.01 on the recent scores, A1-shift = validation threshold moved by the change in median
score (new, designed after seeing E9).

| v1.1, F1 at r = 20% | Clean | synonym | insert | unseen | merge |
|---|---|---|---|---|---|
| A0 | 0.981 | 0.814 | 0.840 | 0.852 | 0.876 |
| A1 | 0.809 | 0.802 | 0.791 | 0.780 | 0.804 |
| A1-shift | 0.982 | 0.820 | 0.857 | 0.860 | 0.857 |

- **A1-shift barely helps:** under rewording the median score does not move; only a minority of
  normal sessions jump over the line.
- **A1 flattens every case to about 0.80.** It is a useful emergency fallback for v1.0 under
  `unseen` (0.129 → 0.776), but it costs 0.17 F1 wherever the model was already right.

## v1.1, E9c: drift-aware model selection on validation
File: [results/E9c_selection](../results/E9c_selection/results.md)

**Rule.** Apply DriftBench to the **validation** split (mutation seed 1; the test uses seed 0).
Threshold on one half, F1 on the other half, clean and under all 7 operators at 20%. Keep the
seed with the highest **worst-case** F1. No test data is used.

- Validation flags the same fragile seeds as the test did: v1.1 seed 3 synonym 0.323, seed 0
  insert 0.600.
- The rule picks **v1.1 seed 1** and, for v1.0, seed 4.

Test F1 at r = 20% of the chosen models:

| | Clean | insert | delete | synonym | split | merge | unseen | order | **Worst** |
|---|---|---|---|---|---|---|---|---|---|
| v1.0, chosen seed 4 | 0.992 | 0.987 | 0.992 | 0.991 | 0.992 | 0.959 | 0.156 | 0.987 | 0.156 |
| **v1.1, chosen seed 1** | **0.994** | **0.994** | 0.990 | **0.994** | **0.993** | **0.969** | **0.988** | 0.985 | **0.969** |
| LightGBM (5-seed mean) | 0.991 | 0.056 | 0.056 | 0.056 | 0.056 | 0.051 | 0.933 | 0.991 | 0.051 |

- Every v1.0 seed scores about 0.30 on validation `unseen`, so v1.0's weakness cannot be fixed by
  choosing a seed. The training change was needed.
- **v1.1 seed 1 was the served model until 2026-12-24** (now seed 6, see Step 0). It scores ≥ 0.969 on every drift in this table, and it
  beats LightGBM on `unseen` (0.988 vs 0.933).
- **Caveats.** This is one selected model, not a 5-seed mean; the mean is in the E9 table. The
  rule was written down after the per-seed test results of E9 had been seen (logged in
  `docs/CHANGELOG_SCOPE.md`). It uses validation data only, and it is the obvious rule.
- **Correction (Step 0, below).** The validation check used the same word lists as the test, so
  0.969 is an optimistic estimate of what this selection method delivers.

## Step 0: how reliable is seed selection? (E9d, E9e)
Files: [E9_augment_seeds5to9](../results/E9_augment_seeds5to9/results.md),
[E9c_selection_dev](../results/E9c_selection_dev/results.md),
[E9c_selection_final10](../results/E9c_selection_final10/results.md),
[E9e_seed_variability](../results/E9e_seed_variability/results.md),
[new_messages](../results/E9e_seed_variability/new_messages.md)

**Problem.** E9c chose a seed with DriftBench on validation, but with the same synonyms, inserted
words and new messages as the test. Only the random seed differed. That is a leak: the choice was
tuned on the perturbations it was then scored on.

**Fix.** DriftBench now has a second, disjoint set of word lists (`vocab="dev"`) for selection.
The test lists are unchanged. Five more v1.1 seeds were trained (5-9), and every group of 5 out
of the 10 seeds was compared (test F1 at 20% drift; worst case = lowest of clean + 7 operators):

| What you keep after training 5 seeds | Clean | Worst case, mean | 5th percentile | Mean regret |
|---|---|---|---|---|
| One random seed | 0.969 | 0.778 | 0.428 | 0.174 |
| **Seed picked with the dev lists (no leak)** | 0.972 | **0.894** | 0.841 | 0.058 |
| Seed picked with the test's lists (E9c, leaky) | 0.986 | 0.952 | 0.897 | 0.000 |
| All 5, scores averaged | 0.963 | 0.890 | 0.776 | - |

- **The leak was real.** With the test's lists, validation predicts the test ranking almost
  perfectly (Spearman 0.99); with separate lists it is 0.68 (p = 0.03, 10 seeds). Over all 10
  seeds the clean rule picks **seed 6** (worst case 0.841), not seed 1 (0.969).
- **Selection still helps**: 0.894 against 0.778 for a random seed. The honest estimate for
  "train 5, keep one" is about **0.89**, not 0.969.
- **Averaging seeds is not better** than picking one: a similar mean, a worse low end, and 5
  times the scoring cost.
- **New messages are not fully solved.** One extra new line in normal validation sessions causes
  few false alarms for 9 of the 10 test and dev messages (0-15% on average), but "Disk usage
  report written for volume" raises alarms in 40-100% of sessions for every seed (68% for
  seed 1, 40% for the served seed 6). This one message drives the dev `unseen` scores.
- **Limits.** The 252 groups overlap, so the percentiles show spread, not confidence intervals.
  Ten seeds, one dataset.
- **Served model.** Since 2026-12-24 the service runs seed 6, the leak-free pick: `run_selection` with
  `configs/e9c_selection_dev.yaml` was run again and gave exactly the saved result. Test F1 of seed 6:
  clean 0.959, worst case 0.841. Seed 1 scores higher on the test (0.969), but keeping it for that
  reason would be selecting on the test.

## E11: drift fingerprint, what changed? (improvement 1)
Files: [test](../results/E11_fingerprint/test.md), [dev](../results/E11_fingerprint/dev.md),
[first version](../results/E11_fingerprint/dev_first_version.md). Code: `drift/fingerprint.py`

The drift monitor says *that* something changed. The fingerprint says *what*: a known message was
reworded (and which words), a new message appeared, a message is logged more or less often, or
messages come in a new order. It adds no model and uses no labels: MiniLM similarity for texts,
clean ranges for frequency, and steps that good traffic almost never takes for order.

**Protocol.** Designed and tuned on validation with the `dev` word lists, then run once on 100
windows of 300 test sessions with the `final` lists. "Exact" = a window reports the injected
type(s) and nothing else.

| Injected change | Exact, validation | Exact, **test** |
|---|---|---|
| Nothing (clean) | 0.95 | **0.94** |
| Reworded (insert, delete, synonym, split; 5-20%) | 0.93-0.95 | **0.94** |
| Merged messages (5-20%) | 1.00 | **1.00** |
| Order (5-20%) | 1.00 | **0.99** |
| New message (5-20%) | 0.93-0.95 | **0.00-0.03** |
| Frequency, 10% / 20% / 50% / 100% | 0.00 / 0.96 / 0.96 / 0.96 | **0.01 / 0.36 / 0.84 / 0.96** |

- **Works:** rewording is always reported and traced to the right original message, and merges and
  order changes, which the drift monitor cannot see (P6.3), are found from 5% on.
- **Fails: some new messages are called rewordings.** 3 of the 5 test messages ("Checksum
  verified for block", "Block report processed for", "Scanner started verification of") are
  closer to a known HDFS message than the limit of 0.618, so almost every `unseen` window also
  reports a rewording, and often a false order change. The five `dev` messages and BGL's
  templates are all far from HDFS, so validation did not show this. A new message about a
  familiar topic is hard to tell from a rewording by its text alone.
- **Small frequency changes are missed.** Below 20% they are inside normal variation. At 50% the
  message named first is one of the changed ones in only 48% of windows.
- **MiniLM is not better than word overlap here** (mean exact on test 0.826 vs 0.834 at 5%, 0.821
  vs 0.816 at 20%). DriftBench edits few words, so shared words are enough.
- **Ablations (test):** without counting reworded lines as their original, exact falls from 0.821
  to 0.387 at 20%; without setting changed messages aside, frequency changes fall from 0.720 to
  0.577. Both steps are needed.
- **Real later period:** 6 of 100 un-mutated test windows report a change (mostly order). There is
  no ground truth, so these may be false alarms or real changes.
- **Disclosure.** The first version compared overall Jensen-Shannon divergences and reported an
  order change in 42% of clean validation windows. It was replaced, and `merge` was defined as
  "frequency + sequence", after looking at validation and before the test run. Nothing was changed
  after the test run.

## E10: compound and gradual drift (improvement 2)
File: [results/E10_compound](../results/E10_compound/results.md). Config: `configs/e10_compound.yaml`

Real updates change several things at once and are often rolled out step by step. DriftBench 1.2
adds `mutate_compound` (several operators on the same sessions) and `rate_schedule` (step, ramp,
spike). All scenarios were fixed in the config before any result, and the test split was run once.
Clean F1 matches E2 and E9 exactly.

**Compound drift** (test F1, mean over seeds, each operator at 20%):

| Scenario | v1.0 (n=5) | **v1.1 (n=10)** | v1.1 range | LightGBM | DeepLog |
|---|---|---|---|---|---|
| Clean | 0.973 | 0.969 | 0.944-0.996 | **0.991** | 0.718 |
| Release: reworded + new messages | 0.143 | **0.772** | 0.342-0.990 | 0.055 | 0.024 |
| New + merged messages | 0.128 | **0.768** | 0.522-0.967 | 0.050 | 0.026 |
| Reworded + reordered | **0.964** | 0.879 | 0.352-0.987 | 0.056 | 0.023 |
| Three kinds of rewording | **0.974** | 0.887 | 0.316-0.993 | 0.033 | 0.026 |
| All seven operators | 0.131 | **0.664** | 0.241-0.960 | 0.030 | 0.027 |

- **v1.1 is the only model that stays useful when an update both rewords and adds messages.**
  LightGBM handles new messages alone (0.933 in E2), but any rewording in the mix breaks it.
- **v1.0 is still better when messages are only reworded or reordered.** v1.1 pays for its
  robustness to new lines with a few fragile training runs.
- **Compound drift hurts v1.1 more than its worst single change.** The product of the single
  relative losses predicts its compound F1 within 0.024 on average; the lowest single F1 is off by
  0.056. So for v1.1 the losses add up. v1.0 and DeepLog simply follow their worst operator.

**Gradual drift** (release scenario rising from 0 to 30% over the last 8 tenths of the test
period): v1.1 slides slowly from 0.95 to 0.74, v1.0 is at 0.36 already at a 4% rate, and LightGBM
falls from 1.00 to 0.16 at 4%. After a rolled-back update (spike) every model returns to its clean
F1, as expected: no model learns online.

**How soon is it noticed?** (seed 1, the model served at that time, one check per 300 sessions)
- Rewording and release drift are noticed at the next check, even at a 4% rate, by both methods.
- Slowly added new messages take the drift monitor 11,796 sessions (rate 7.5%); the fingerprint
  names a new message after 396 sessions (rate 4%). It may also call some of them rewordings (E11).
- In the two clean tenths before the drift, the monitor raised an alarm in 3.9% of windows (1.6%
  over the whole clean test period).

**Does checking compounds improve seed selection?** Hardly: the expected worst case over all 13
test cases is 0.777 with compounds in the validation check and 0.772 without (random seed: 0.660).
Both pick seed 6 (worst case 0.639). It is not worth the extra step.

**Limits.** The drift is still simulated, each operator has one mutation seed, and the wide v1.1
range shows that the training seed matters as much as the scenario. The served seed 6 has a
worst case of 0.639 here, seed 1 of 0.960; seed 1 was chosen with the test's word lists (Step 0).

## E12: Drift Impact Score, a label-free drift impact proxy (improvement 3)
File: [results/E12_impact](../results/E12_impact/results.md). Code: `drift/impact.py`

The drift monitor raises the same alarm for a harmless rewording and for a change that floods the
operator with false alerts. The impact score (0-100, no labels) asks the model itself: score the
sessions as logged, **undo the new texts** (reworded lines get their original text back, new
messages are left out, using the E11 fingerprint), score again, and compare the two sets of
alerts. Score = 100 x (1 - F1 between them). There is nothing to train or fit.

**How to read it.** It is a proxy: it says how much the alerts depend on the new texts. It does not
measure lost F1 and cannot guarantee anything about it, because without labels nobody knows which
alerts are right. The table below shows how well it followed the real loss on *this* test. If neither
pass raises an alert, F1 is 0/0 and the score is defined as 0; the service then shows no rating
(fewer than 10 alerts), because "no alert changed" is not the same as "no harm".

**Protocol.** Designed on validation with the `dev` word lists and even seeds. Tested once with the
`final` lists on **odd seeds**: 7 models, 25 scenarios, 12,600 windows of 1,500 sessions. The real
F1 loss is measured on the same sessions with and without the drift.

| Label-free estimate | Spearman with real loss | AUROC (loss > 0.10) | Mean error |
|---|---|---|---|
| **Impact score** | **0.896** | **0.976** | **0.080** |
| Weighted sum of six signals (original plan) | 0.717 | 0.976 | 0.108 |
| The same without undo-and-compare | 0.316 | 0.716 | 0.185 |
| Drift monitor alarm | 0.267 | 0.616 | - |
| Unknown-line rate | 0.119 | 0.571 | - |
| Always 0 | - | 0.500 | 0.167 |

- **It separates harmless from harmful drift.** Rewording at 20% raises the monitor's alarm in 100%
  of windows; the score is 0.052 where the real loss is 0.051. On clean traffic it is always 0.
- **For v1.1 it is close to the real loss** (mean error 0.003-0.036 over five seeds).
- **It underestimates the damage of new messages.** For v1.0 the real mean loss is 0.35 and the
  score says 0.10. Cause: the fingerprint takes 3 of the 5 test messages for rewordings (E11), so
  they are replaced instead of left out, and the extra line stays. The order of the windows is
  still right (Spearman 0.84 and 0.92), but the number is too low.
- **Blind to merges and order changes,** as designed: merge at 20% loses 0.108 and scores 0.
- **BGL, real new messages (68% of test lines):** the score does **not** tell damage from benefit
  there. Leaving the new messages out raises F1 for one seed of three and lowers it for two, because
  many of them announce real failures. The score follows the size of the F1 change (Spearman 0.62,
  30 parts) better than its loss (0.39). On such a system, read it as "how much do the new messages
  drive the verdicts", not as "F1 lost".
- **Disclosure.** The plan was a weighted sum of monitor and score signals. On validation the single
  undo-and-compare signal was better than the fitted sum, so it became the score, before the test
  run. Undoing is easier here than in real life, because DriftBench rewords only a few words.
  Windows share sessions, so they are not independent and no confidence interval is given.

### E11 and E12 in the live service
The replay of 57,176 real test lines, served model (v1.1, seed 6), 41 checks per run.

| Simulated update | Alarms | What the panel reports | Impact score |
|---|---|---|---|
| none | 0 of 41 | nothing (4 checks hold a false `frequency` entry, not shown without an alarm) | 0 |
| three messages reworded | 34 of 41 | all three, each with its correct original | 0 |
| new message in 20% of blocks | 18 of 41 | **wrong type:** a rewording of "Verification succeeded" | 0 (**misleading**: 46 false alerts) |

- The score is right for rewording (0, at most 0.8 in between): all 147 anomalies are caught with 0
  false alerts.
- **For the new message it is wrong.** The run ends with 147 correct and 46 false alerts, but the score
  stays at 0. The E11 weakness is the cause: the new line is replaced by a known one instead of left
  out, so the extra line stays and the false alerts stay with it. The panel says that the score relies
  on the match being right and does not measure lost accuracy.
- With seed 1, served until 2026-12-24, the same replay ended with 2 false alerts.
- E12 tested the score on seven other models (odd seeds), not on seed 6.
- Live blocks can still be incomplete, so `frequency` and `sequence` entries are less reliable here.

## P7.3: error analysis
File: [results/P7_error_analysis](../results/P7_error_analysis/results.md)

1. **DriftSense on clean data barely errs.** It misses 18 of 1,680 anomalies and raises 72 false
   alarms among 113,338 normal sessions. Most false alarms are long (about 21-line) normal write
   flows. Several misses contain repeated "Receiving empty packet" lines, which also appear in
   normal traffic.
2. **Why `unseen` breaks DriftSense: structure, not meaning.**
   - Inserting one **known, normal** line ("Verification succeeded") into normal sessions raises
     false alarms from 0.29% to 83%. An unknown line raises them to 84%, almost the same.
   - Even a new message that is semantically close to a normal one ("Checksum verified", cosine
     0.79 to "Verification succeeded") gets an 84% false-alarm rate.
   - So the model has learned HDFS's rigid session structure, and any extra line looks
     anomalous.
   - Rewording keeps the structure, which is why DriftSense survives it.
   - **Fix options:** recalibrate after the monitor alarms (A1, recovers 75%), or train with
     benign line insertions. v1.1 does the second (E9, E9c).
3. **Why `merge` hurts.**
   - The worst replacements swap structurally different steps, for example
     `NameSystem.delete` ↔ `NameSystem.addStoredBlock`, which breaks the expected flow.
   - Some merges map a normal message onto an *error* message (`PacketResponder … for block` →
     `PacketResponder … Exception`). Those are not truly benign, so part of the merge "damage" is a
     limitation of DriftBench's word-overlap rule.
   - Mean pooling (E8) handles merge much better than attention.
4. **Why LightGBM survives `unseen` but collapses under rewording.**
   - Its `tmpl_unknown` feature has **0 gain**: training data had no unknown lines, so the trees
     never use that feature. An extra unknown line is therefore invisible to it.
   - A reworded line, however, also *removes* a known template count that the trees depend on.
5. **Why DeepLog misses truncated sessions.** Recall is 0% on the 463 anomalies with ≤2 lines and
   100% on longer ones. Next-event prediction cannot notice that the rest of a session is missing.

## Honest summary
- **Strength:** DriftSense keeps clean-level accuracy under message rewording, the most common
  form of log drift, while count- and ID-based models collapse.
- **v1.0 weaknesses:** extra or merged lines, and pure time shifts.
- **v1.1:** benign-line augmentation plus validation-based seed selection greatly reduces the
  extra and merged line weaknesses. The expected worst case at 20% drift after training five seeds is
  about 0.89 (Step 0); the served seed 6 scores 0.841. Training runs vary more, so several must be trained and checked.
- **Second system:** on BGL DriftSense has the best PR-AUC (0.532) but LightGBM the better F1 (0.504 vs
  0.365), and zero-shot transfer from HDFS fails (PR-AUC 0.045, F1 0.132).
- **Still open:** some brand-new messages still cause false alarms (Step 0), pure time shifts (handled operationally with the monitor plus label-free
  recalibration), and the conformal guarantee, which holds only without drift.
