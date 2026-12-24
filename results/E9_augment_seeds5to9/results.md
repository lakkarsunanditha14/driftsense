# E2 DriftBench degradation (HDFS test split, rate = 20% of log lines)

F1 at the clean-validation threshold, mean over seeds. In brackets: change vs clean F1 with its 95% CI over seeds (closer to 0 = more robust).

| Model | Clean | insert | delete | synonym | split | merge | unseen | order |
|---|---|---|---|---|---|---|---|---|
| driftsense_aug (n=5) | 0.961 | 0.958 (-0.003 [-0.007, +0.001]) | 0.961 (+0.000 [-0.001, +0.001]) | 0.959 (-0.002 [-0.005, -0.000]) | 0.959 (-0.002 [-0.005, +0.000]) | 0.917 (-0.044 [-0.098, +0.010]) | 0.834 (-0.127 [-0.325, +0.071]) | 0.957 (-0.004 [-0.011, +0.003]) |

# E2 DriftBench degradation (HDFS test split, rate = 30% of log lines)

F1 at the clean-validation threshold, mean over seeds. In brackets: change vs clean F1 with its 95% CI over seeds (closer to 0 = more robust).

| Model | Clean | insert | delete | synonym | split | merge | unseen | order |
|---|---|---|---|---|---|---|---|---|
| driftsense_aug (n=5) | 0.961 | 0.958 (-0.003 [-0.009, +0.002]) | 0.962 (+0.001 [-0.001, +0.003]) | 0.958 (-0.003 [-0.007, -0.000]) | 0.958 (-0.003 [-0.005, -0.001]) | 0.872 (-0.089 [-0.234, +0.055]) | 0.794 (-0.167 [-0.404, +0.070]) | 0.957 (-0.004 [-0.012, +0.004]) |
