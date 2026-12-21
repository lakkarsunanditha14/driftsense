# E9c drift-aware model selection (validation only)

Validation split in half (shuffle seed 1): threshold on half A, F1 on half B, clean and under DriftBench at 20% (mutation seed 1; the test uses seed 0). Rule: keep the seed with the highest worst-case F1.

## driftsense: validation F1

| Seed | clean | insert | delete | synonym | split | merge | unseen | order | worst case |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.997 | 0.997 | 0.994 | 0.997 | 0.997 | 0.549 | 0.310 | 0.995 | 0.310 |
| 1 | 0.997 | 0.996 | 0.991 | 0.989 | 0.995 | 0.329 | 0.299 | 0.970 | 0.299 |
| 2 | 0.996 | 0.996 | 0.996 | 0.996 | 0.996 | 0.285 | 0.303 | 0.995 | 0.285 |
| 3 | 0.995 | 0.995 | 0.986 | 0.995 | 0.995 | 0.882 | 0.300 | 0.985 | 0.300 |
| 4 (chosen) | 0.995 | 0.994 | 0.985 | 0.995 | 0.994 | 0.926 | 0.313 | 0.982 | 0.313 |

Test F1 at 20% (from results/E2_driftbench):

| | clean | insert | delete | synonym | split | merge | unseen | order | worst case |
|---|---|---|---|---|---|---|---|---|---|
| chosen seed 4 | 0.992 | 0.987 | 0.992 | 0.991 | 0.992 | 0.959 | 0.156 | 0.987 | 0.156 |
| mean of all seeds | 0.973 | 0.972 | 0.973 | 0.973 | 0.973 | 0.581 | 0.145 | 0.963 | 0.145 |

## driftsense_aug: validation F1

| Seed | clean | insert | delete | synonym | split | merge | unseen | order | worst case |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.986 | 0.600 | 0.985 | 0.962 | 0.972 | 0.944 | 0.713 | 0.966 | 0.600 |
| 1 (chosen) | 0.994 | 0.994 | 0.993 | 0.994 | 0.993 | 0.959 | 0.989 | 0.980 | 0.959 |
| 2 | 0.991 | 0.986 | 0.991 | 0.976 | 0.983 | 0.952 | 0.895 | 0.985 | 0.895 |
| 3 | 0.996 | 0.992 | 0.397 | 0.323 | 0.485 | 0.329 | 0.891 | 0.981 | 0.323 |
| 4 | 0.990 | 0.988 | 0.990 | 0.990 | 0.989 | 0.956 | 0.978 | 0.975 | 0.956 |

Test F1 at 20% (from results/E9_augment):

| | clean | insert | delete | synonym | split | merge | unseen | order | worst case |
|---|---|---|---|---|---|---|---|---|---|
| chosen seed 1 | 0.994 | 0.994 | 0.990 | 0.994 | 0.993 | 0.969 | 0.988 | 0.985 | 0.969 |
| mean of all seeds | 0.977 | 0.843 | 0.926 | 0.819 | 0.906 | 0.866 | 0.860 | 0.967 | 0.819 |
