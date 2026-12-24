# E9e seed variability (v1.1, HDFS test split, DriftBench at 20%, 10 seeds)

Every group of 5 seeds (252 groups; they overlap, so this is a spread, not a confidence interval). Worst case = lowest F1 of clean + 7 operators.

| Strategy | Clean F1 | Worst case, mean | 5th percentile | Lowest | Mean regret |
|---|---|---|---|---|---|
| one random seed | 0.969 | 0.778 | 0.428 | 0.315 | 0.174 |
| pick on validation, dev word lists | 0.972 | 0.894 | 0.841 | 0.780 | 0.058 |
| pick on validation, test's word lists | 0.986 | 0.952 | 0.897 | 0.841 | 0.000 |
| average 5 seeds | 0.963 | 0.890 | 0.776 | 0.516 | - |

Validation vs test worst case, Spearman over seeds:

- dev word lists: rho = 0.68 (p = 0.029); picks seed 6 of 10, regret 0.128
- final word lists: rho = 0.99 (p = 9.3e-08); picks seed 1 of 10, regret 0.000

| Test F1 | clean | insert | delete | synonym | split | merge | unseen | order | worst case |
|---|---|---|---|---|---|---|---|---|---|
| seed 0 | 0.948 | 0.697 | 0.700 | 0.905 | 0.774 | 0.936 | 0.672 | 0.931 | 0.672 |
| seed 1 | 0.994 | 0.994 | 0.990 | 0.994 | 0.993 | 0.969 | 0.988 | 0.985 | 0.969 |
| seed 2 | 0.956 | 0.917 | 0.956 | 0.893 | 0.936 | 0.943 | 0.780 | 0.949 | 0.780 |
| seed 3 | 0.996 | 0.624 | 0.996 | 0.315 | 0.842 | 0.523 | 0.879 | 0.990 | 0.315 |
| seed 4 | 0.990 | 0.982 | 0.989 | 0.989 | 0.987 | 0.962 | 0.981 | 0.982 | 0.962 |
| seed 5 | 0.944 | 0.943 | 0.944 | 0.940 | 0.942 | 0.933 | 0.866 | 0.937 | 0.866 |
| seed 6 | 0.959 | 0.957 | 0.959 | 0.957 | 0.956 | 0.841 | 0.927 | 0.960 | 0.841 |
| seed 7 | 0.962 | 0.961 | 0.962 | 0.962 | 0.962 | 0.948 | 0.912 | 0.965 | 0.912 |
| seed 8 | 0.963 | 0.962 | 0.965 | 0.962 | 0.962 | 0.923 | 0.897 | 0.958 | 0.897 |
| seed 9 | 0.977 | 0.968 | 0.976 | 0.972 | 0.972 | 0.941 | 0.566 | 0.966 | 0.566 |
| average of all | 0.954 | 0.953 | 0.955 | 0.950 | 0.950 | 0.939 | 0.859 | 0.953 | 0.859 |
