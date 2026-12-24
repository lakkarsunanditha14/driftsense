<!-- First version (one Jensen-Shannon divergence each for frequency and sequence). Replaced after this validation run; never run on the test split. -->
# E11 drift fingerprint, dev stage (DEV word lists)

## Reworded or new? (text level, share decided correctly)

| Similarity | Limit | 1 edit | 2 edits | 3 edits | Original found (1/2/3 edits) | New: DriftBench | New: BGL |
|---|---|---|---|---|---|---|---|
| minilm | 0.618 | 1.000 | 1.000 | 1.000 | 0.968 / 0.905 / 0.866 | 1.00 | 1.000 |
| word_overlap | 0.292 | 1.000 | 1.000 | 0.986 | 0.949 / 0.938 / 0.912 | 1.00 | 1.000 |

## What each window reports (57 windows; full method)

Limits: frequency 0.0192, sequence 0.0230 (Jensen-Shannon). Exact = the window reports the true type and nothing else.

| Injected | Rate | True type | reworded | new_message | frequency | sequence | **Exact** |
|---|---|---|---|---|---|---|---|
| clean | 0.0 | nothing | 0.00 | 0.00 | 0.02 | 0.42 | **0.58** |
| insert | 0.05 | reworded | 1.00 | 0.00 | 0.02 | 0.42 | **0.58** |
| insert | 0.1 | reworded | 1.00 | 0.00 | 0.02 | 0.42 | **0.58** |
| insert | 0.2 | reworded | 1.00 | 0.00 | 0.02 | 0.42 | **0.58** |
| delete | 0.05 | reworded | 1.00 | 0.00 | 0.02 | 0.42 | **0.58** |
| delete | 0.1 | reworded | 1.00 | 0.00 | 0.02 | 0.42 | **0.58** |
| delete | 0.2 | reworded | 1.00 | 0.00 | 0.02 | 0.42 | **0.58** |
| synonym | 0.05 | reworded | 1.00 | 0.00 | 0.02 | 0.42 | **0.58** |
| synonym | 0.1 | reworded | 1.00 | 0.00 | 0.02 | 0.42 | **0.58** |
| synonym | 0.2 | reworded | 1.00 | 0.00 | 0.02 | 0.42 | **0.58** |
| split | 0.05 | reworded | 1.00 | 0.00 | 0.02 | 0.42 | **0.58** |
| split | 0.1 | reworded | 1.00 | 0.00 | 0.02 | 0.42 | **0.58** |
| split | 0.2 | reworded | 1.00 | 0.00 | 0.02 | 0.42 | **0.58** |
| merge | 0.05 | frequency | 0.00 | 0.00 | 0.95 | 1.00 | **0.00** |
| merge | 0.1 | frequency | 0.00 | 0.00 | 1.00 | 1.00 | **0.00** |
| merge | 0.2 | frequency | 0.00 | 0.00 | 1.00 | 1.00 | **0.00** |
| unseen | 0.05 | new_message | 0.00 | 0.98 | 0.02 | 0.42 | **0.56** |
| unseen | 0.1 | new_message | 0.00 | 1.00 | 0.02 | 0.42 | **0.58** |
| unseen | 0.2 | new_message | 0.00 | 1.00 | 0.02 | 0.42 | **0.58** |
| order | 0.05 | sequence | 0.00 | 0.00 | 0.02 | 1.00 | **0.98** |
| order | 0.1 | sequence | 0.00 | 0.00 | 0.02 | 1.00 | **0.98** |
| order | 0.2 | sequence | 0.00 | 0.00 | 0.02 | 1.00 | **0.98** |
| frequency | 0.05 | frequency | 0.00 | 0.00 | 0.02 | 0.44 | **0.00** |
| frequency | 0.1 | frequency | 0.00 | 0.00 | 0.02 | 0.51 | **0.00** |
| frequency | 0.2 | frequency | 0.00 | 0.00 | 0.32 | 0.98 | **0.00** |

## Ablations (mean exact share)

| Variant | Clean | rate 0.05 | rate 0.1 | rate 0.2 | Reworded -> original |
|---|---|---|---|---|---|
| full | 0.579 | 0.482 | 0.485 | 0.485 | 1.000 |
| word overlap instead of MiniLM | 0.579 | 0.482 | 0.485 | 0.485 | 0.996 |
| no mapping back | 0.579 | 0.452 | 0.254 | 0.195 | 1.000 |
| no setting aside | 0.579 | 0.482 | 0.485 | 0.485 | 1.000 |
