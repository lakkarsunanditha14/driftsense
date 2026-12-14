# E6 explanation faithfulness (500 correctly flagged HDFS test anomalies, >= 6 lines)

Remove the k lines an explanation ranks highest; a faithful explanation lowers the anomaly score (logit) much more than removing k random lines.

| k | Method | Mean score drop | Gap vs random | Alerts switched off |
|---|---|---|---|---|
| 1 | occlusion | 11.96 | +6.76 | 54.0% |
| 1 | attention | 10.66 | +5.46 | 48.6% |
| 1 | random | 5.20 | - | 24.1% |
| 2 | occlusion | 5.01 | +0.62 | 34.8% |
| 2 | attention | 10.78 | +6.40 | 55.8% |
| 2 | random | 4.38 | - | 24.1% |
| 3 | occlusion | 7.60 | +0.48 | 49.2% |
| 3 | attention | 11.78 | +4.66 | 65.8% |
| 3 | random | 7.12 | - | 47.4% |

Cost for 500 sessions: attention 0.1 s, occlusion 1.1 s.

## Example explanation (occlusion, top 3 lines)

- line 19: `Unexpected error trying to delete block <BLK>. BlockInfo not found in volumeMap.` (score drops by 25.01 if removed)
- line 3: `BLOCK* NameSystem.allocateBlock: <PATH> <BLK>` (score drops by 3.92 if removed)
- line 4: `PacketResponder <NUM> for block <BLK> <*>` (score drops by 3.90 if removed)
