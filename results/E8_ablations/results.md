# E8 ablations (DriftSense, HDFS; mean +/- std over seeds)

Each row switches off one part of the full model. Drift columns: test F1 under DriftBench at 20% of log lines (chronological split only).

| Variant | Seeds | Clean F1 | Clean PR-AUC | synonym@0.2 | merge@0.2 | unseen@0.2 |
|---|---|---|---|---|---|---|
| full | 3 | 0.959 +/- 0.017 | 0.995 +/- 0.006 | 0.960 +/- 0.016 | 0.331 +/- 0.103 | 0.142 +/- 0.002 |
| no_semantic | 3 | 0.984 +/- 0.013 | 0.999 +/- 0.000 | 0.387 +/- 0.340 | 0.167 +/- 0.089 | 0.499 +/- 0.427 |
| no_time_gaps | 3 | 0.969 +/- 0.036 | 0.995 +/- 0.006 | 0.968 +/- 0.037 | 0.363 +/- 0.167 | 0.152 +/- 0.009 |
| mean_pool | 3 | 0.948 +/- 0.013 | 0.994 +/- 0.005 | 0.947 +/- 0.012 | 0.745 +/- 0.111 | 0.145 +/- 0.002 |
| focal_loss | 3 | 0.947 +/- 0.049 | 0.998 +/- 0.002 | 0.948 +/- 0.044 | 0.404 +/- 0.372 | 0.154 +/- 0.018 |
| random_split | 3 | 0.994 +/- 0.001 | 0.999 +/- 0.000 | - | - | - |
