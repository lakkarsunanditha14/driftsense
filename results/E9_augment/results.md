# E2 DriftBench degradation (HDFS test split, rate = 20% of log lines)

F1 at the clean-validation threshold, mean over seeds. In brackets: change vs clean F1 with its 95% CI over seeds (closer to 0 = more robust).

| Model | Clean | insert | delete | synonym | split | merge | unseen | order |
|---|---|---|---|---|---|---|---|---|
| driftsense_aug (n=5) | 0.977 | 0.843 (-0.134 [-0.343, +0.075]) | 0.926 (-0.051 [-0.188, +0.086]) | 0.819 (-0.158 [-0.522, +0.207]) | 0.906 (-0.070 [-0.177, +0.036]) | 0.866 (-0.110 [-0.362, +0.141]) | 0.860 (-0.117 [-0.259, +0.026]) | 0.967 (-0.009 [-0.015, -0.004]) |

# E2 DriftBench degradation (HDFS test split, rate = 30% of log lines)

F1 at the clean-validation threshold, mean over seeds. In brackets: change vs clean F1 with its 95% CI over seeds (closer to 0 = more robust).

| Model | Clean | insert | delete | synonym | split | merge | unseen | order |
|---|---|---|---|---|---|---|---|---|
| driftsense_aug (n=5) | 0.977 | 0.801 (-0.176 [-0.444, +0.092]) | 0.909 (-0.068 [-0.250, +0.115]) | 0.790 (-0.187 [-0.590, +0.217]) | 0.874 (-0.103 [-0.249, +0.043]) | 0.829 (-0.148 [-0.464, +0.169]) | 0.822 (-0.155 [-0.341, +0.032]) | 0.968 (-0.009 [-0.016, -0.003]) |
