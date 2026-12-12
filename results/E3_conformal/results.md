# E3 conformal calibration (HDFS, clean test split, DriftSense seed 0)

Calibrated on 55,468 normal sessions of the calibration split; checked on 113,338 normal test sessions.

| Target alpha | Measured false-alarm rate | Gap (pp) | Recall | Precision | F1 |
|---|---|---|---|---|---|
| 0.001 | 0.0249 | +2.39 | 0.9988 | 0.3727 | 0.5429 |
| 0.005 | 0.0350 | +3.00 | 0.9988 | 0.2971 | 0.4580 |
| 0.010 | 0.0676 | +5.76 | 0.9988 | 0.1798 | 0.3047 |
| 0.020 | 0.1115 | +9.15 | 1.0000 | 0.1174 | 0.2101 |
| 0.050 | 0.5934 | +54.34 | 1.0000 | 0.0244 | 0.0476 |
| best-F1 (val), no promise | 0.0006 | - | 0.9893 | 0.9585 | 0.9736 |

Method check (calibrate on a random half of the calibration normals, test on the other half, i.e. exchangeable data): measured false-alarm rate 0.001 -> 0.0012, 0.005 -> 0.0052, 0.010 -> 0.0103, 0.020 -> 0.0206, 0.050 -> 0.0502.

Normal sessions, calibration vs test period: mean length 19.0 vs 15.4 lines, mean duration 4005 s vs 990 s.
