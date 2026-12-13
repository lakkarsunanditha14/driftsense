# P6.3 drift monitor (HDFS validation windows of 1000 sessions; reference = first 40% of validation)

Alarm rate = share of windows that raised a drift alarm (higher is better under drift, lower is better on clean data).

| Scenario | Rate | Alarm rate | unknown_rate fired | mmd fired | score_ks fired |
|---|---|---|---|---|---|
| clean validation | - | 0.00 | 0.00 | 0.00 | 0.00 |
| insert | 0.05 | 1.00 | 1.00 | 0.00 | 0.00 |
| insert | 0.1 | 1.00 | 1.00 | 0.00 | 0.00 |
| insert | 0.2 | 1.00 | 1.00 | 0.00 | 0.00 |
| delete | 0.05 | 1.00 | 1.00 | 0.00 | 0.00 |
| delete | 0.1 | 1.00 | 1.00 | 0.00 | 0.00 |
| delete | 0.2 | 1.00 | 1.00 | 0.00 | 0.00 |
| synonym | 0.05 | 1.00 | 1.00 | 0.00 | 0.00 |
| synonym | 0.1 | 1.00 | 1.00 | 0.00 | 0.00 |
| synonym | 0.2 | 1.00 | 1.00 | 1.00 | 0.00 |
| split | 0.05 | 1.00 | 1.00 | 0.00 | 0.00 |
| split | 0.1 | 1.00 | 1.00 | 0.00 | 0.00 |
| split | 0.2 | 1.00 | 1.00 | 0.00 | 0.00 |
| merge | 0.05 | 0.00 | 0.00 | 0.00 | 0.00 |
| merge | 0.1 | 0.00 | 0.00 | 0.00 | 0.00 |
| merge | 0.2 | 0.00 | 0.00 | 0.00 | 0.00 |
| unseen | 0.05 | 0.00 | 0.00 | 0.00 | 0.00 |
| unseen | 0.1 | 0.76 | 0.76 | 0.00 | 0.00 |
| unseen | 0.2 | 1.00 | 1.00 | 0.00 | 0.00 |
| order | 0.05 | 0.00 | 0.00 | 0.00 | 0.00 |
| order | 0.1 | 0.00 | 0.00 | 0.00 | 0.00 |
| order | 0.2 | 0.00 | 0.00 | 0.00 | 0.00 |
| real test period (no mutation) | - | 0.02 | 0.00 | 0.00 | 0.02 |
