# E9c drift-aware model selection (validation only)

Validation split in half (shuffle seed 1): threshold on half A, F1 on half B, clean and under DriftBench at 20% (mutation seed 1; the test uses seed 0; word lists: 'dev', the test uses 'final'). Rule: keep the seed with the highest worst-case F1.

## driftsense_aug: validation F1

| Seed | clean | insert | delete | synonym | split | merge | unseen | order | worst case |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.986 | 0.973 | 0.985 | 0.986 | 0.987 | 0.944 | 0.607 | 0.966 | 0.607 |
| 1 | 0.994 | 0.994 | 0.993 | 0.994 | 0.994 | 0.959 | 0.720 | 0.980 | 0.720 |
| 2 | 0.991 | 0.990 | 0.991 | 0.991 | 0.990 | 0.952 | 0.629 | 0.985 | 0.629 |
| 3 | 0.996 | 0.989 | 0.397 | 0.993 | 0.993 | 0.329 | 0.674 | 0.981 | 0.329 |
| 4 | 0.990 | 0.989 | 0.990 | 0.988 | 0.990 | 0.956 | 0.700 | 0.975 | 0.700 |
| 5 | 0.990 | 0.988 | 0.990 | 0.990 | 0.989 | 0.962 | 0.651 | 0.961 | 0.651 |
| 6 (chosen) | 0.992 | 0.992 | 0.993 | 0.992 | 0.992 | 0.908 | 0.796 | 0.983 | 0.796 |
| 7 | 0.996 | 0.996 | 0.996 | 0.996 | 0.996 | 0.970 | 0.627 | 0.992 | 0.627 |
| 8 | 0.997 | 0.996 | 0.997 | 0.997 | 0.997 | 0.951 | 0.624 | 0.996 | 0.624 |
| 9 | 0.990 | 0.989 | 0.988 | 0.989 | 0.989 | 0.948 | 0.622 | 0.984 | 0.622 |

Test F1 at 20% (from ['results/E9_augment', 'results/E9_augment_seeds5to9']):

| | clean | insert | delete | synonym | split | merge | unseen | order | worst case |
|---|---|---|---|---|---|---|---|---|---|
| chosen seed 6 | 0.959 | 0.957 | 0.959 | 0.957 | 0.956 | 0.841 | 0.927 | 0.960 | 0.841 |
| mean of all seeds | 0.969 | 0.901 | 0.944 | 0.889 | 0.933 | 0.892 | 0.847 | 0.962 | 0.847 |
