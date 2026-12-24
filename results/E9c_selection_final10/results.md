# E9c drift-aware model selection (validation only)

Validation split in half (shuffle seed 1): threshold on half A, F1 on half B, clean and under DriftBench at 20% (mutation seed 1; the test uses seed 0; word lists: 'final', the test uses 'final'). Rule: keep the seed with the highest worst-case F1.

## driftsense_aug: validation F1

| Seed | clean | insert | delete | synonym | split | merge | unseen | order | worst case |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.986 | 0.600 | 0.985 | 0.962 | 0.972 | 0.944 | 0.713 | 0.966 | 0.600 |
| 1 (chosen) | 0.994 | 0.994 | 0.993 | 0.994 | 0.993 | 0.959 | 0.989 | 0.980 | 0.959 |
| 2 | 0.991 | 0.986 | 0.991 | 0.976 | 0.983 | 0.952 | 0.895 | 0.985 | 0.895 |
| 3 | 0.996 | 0.992 | 0.397 | 0.323 | 0.485 | 0.329 | 0.891 | 0.981 | 0.323 |
| 4 | 0.990 | 0.988 | 0.990 | 0.990 | 0.989 | 0.956 | 0.978 | 0.975 | 0.956 |
| 5 | 0.990 | 0.988 | 0.990 | 0.988 | 0.989 | 0.962 | 0.909 | 0.961 | 0.909 |
| 6 | 0.992 | 0.993 | 0.993 | 0.991 | 0.992 | 0.908 | 0.959 | 0.983 | 0.908 |
| 7 | 0.996 | 0.996 | 0.996 | 0.997 | 0.997 | 0.970 | 0.947 | 0.992 | 0.947 |
| 8 | 0.997 | 0.996 | 0.997 | 0.997 | 0.996 | 0.951 | 0.921 | 0.996 | 0.921 |
| 9 | 0.990 | 0.987 | 0.988 | 0.986 | 0.987 | 0.948 | 0.771 | 0.984 | 0.771 |

Test F1 at 20% (from ['results/E9_augment', 'results/E9_augment_seeds5to9']):

| | clean | insert | delete | synonym | split | merge | unseen | order | worst case |
|---|---|---|---|---|---|---|---|---|---|
| chosen seed 1 | 0.994 | 0.994 | 0.990 | 0.994 | 0.993 | 0.969 | 0.988 | 0.985 | 0.969 |
| mean of all seeds | 0.969 | 0.901 | 0.944 | 0.889 | 0.933 | 0.892 | 0.847 | 0.962 | 0.847 |
