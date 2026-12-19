# P7.3 error analysis (HDFS test split; DriftSense seed 0 unless stated)

## 1. DriftSense errors on clean data

Missed 18 of 1680 anomalies; 72 false alarms out of 113,338 normal sessions.

Most common missed anomalies (template flow):
- 2 x `Receiving block <BLK> src: / -> BLOCK* NameSystem.allocateBl -> Receiving block <BLK> src: / -> Receiving block <BLK> src: / -> Receiving empty packet for b -> Receiving empty packet for b -> Receiving empty packet for b`
- 1 x `BLOCK* ask <IP> to replicate -> Receiving block <BLK> src: / -> PacketResponder <NUM> for bl -> Received block <BLK> of size -> <IP> Served block <BLK> to / -> Receiving block <BLK> src: / -> PacketResponder <NUM> for bl`
- 1 x `Receiving block <BLK> src: / -> Receiving block <BLK> src: / -> Receiving block <BLK> src: / -> BLOCK* NameSystem.allocateBl -> PacketResponder <NUM> for bl -> Received block <BLK> of size -> PacketResponder <NUM> for bl`

Most common false alarms:
- 11 x `Receiving block <BLK> src: / -> Receiving block <BLK> src: / -> Receiving block <BLK> src: / -> BLOCK* NameSystem.allocateBl -> PacketResponder <NUM> for bl -> Received block <BLK> of size -> PacketResponder <NUM> for bl`
- 7 x `Receiving block <BLK> src: / -> Receiving block <BLK> src: / -> Receiving block <BLK> src: / -> BLOCK* NameSystem.allocateBl -> PacketResponder <NUM> for bl -> Received block <BLK> of size -> PacketResponder <NUM> for bl`
- 4 x `Receiving block <BLK> src: / -> BLOCK* NameSystem.allocateBl -> Receiving block <BLK> src: / -> Receiving block <BLK> src: / -> PacketResponder <NUM> for bl -> Received block <BLK> of size -> PacketResponder <NUM> for bl`

## 2. DriftSense under `unseen` (20% of sessions get one new message)

| Inserted message | Normal sessions hit | False-alarm rate | Nearest known template (cosine) |
|---|---|---|---|
| `Checksum verified for block <BLK>` | 4,518 | 83.6% | `Verification succeeded for <BLK>` (0.79) |
| `Heartbeat sent to namenode <IP>` | 4,635 | 85.7% | `BLOCK* ask <IP> to replicate <BLK> to datanod` (0.34) |
| `Block report processed for <BLK> in <NUM> ms` | 4,558 | 85.9% | `Received block <BLK> of size <NUM> from /<IP>` (0.72) |
| `Cache refreshed for volume <PATH>` | 4,589 | 93.5% | `Unexpected error trying to delete block <BLK>` (0.24) |
| `Scanner started verification of <BLK>` | 4,510 | 84.1% | `Verification succeeded for <BLK>` (0.76) |

## 3. Insertion test: one extra line in every normal session

No insertion: false-alarm rate 0.29%.

| Inserted line | False-alarm rate |
|---|---|
| known normal: Verification succeeded | 82.6% |
| known normal: Served block | 77.4% |
| unknown line | 84.4% |

## 4. DriftSense under `merge` (20%): replacements causing false alarms

| New false alarms / sessions changed | Original message | Logged as |
|---|---|---|
| 3,657 / 22,156 | `BLOCK* NameSystem.delete: <BLK> is added to i` | `BLOCK* NameSystem.addStoredBlock: blockMap up` |
| 2,497 / 55,631 | `BLOCK* NameSystem.addStoredBlock: blockMap up` | `BLOCK* NameSystem.delete: <BLK> is added to i` |
| 2,055 / 55,507 | `PacketResponder <NUM> for block <BLK> <*>` | `PacketResponder <BLK> <NUM> Exception <*>` |
| 1,957 / 55,840 | `Receiving block <BLK> src: /<IP> dest: /<IP>` | `Received block <BLK> src: /<IP> dest: /<IP> o` |
| 1,851 / 55,750 | `Received block <BLK> of size <NUM> from /<IP>` | `Received block <BLK> src: /<IP> dest: /<IP> o` |
| 1,840 / 22,144 | `Deleting block <BLK> file <PATH><BLK>` | `BLOCK* NameSystem.allocateBlock: <PATH> <BLK>` |

## 5. LightGBM and the UNKNOWN column

Gain of the `tmpl_unknown` feature: 0.0 (total gain 813093). Training data contains no unknown lines, so the trees never split on it: an extra unknown line is ignored (robust to `unseen`), but a reworded line also REMOVES a known count the trees rely on (collapse under rewording).

## 6. DeepLog recall by session length

| Length | Anomalies | Recall |
|---|---|---|
| 3-4 lines | 570 | 100.0% |
| <= 2 lines | 463 | 0.0% |
| >= 5 lines | 647 | 100.0% |
