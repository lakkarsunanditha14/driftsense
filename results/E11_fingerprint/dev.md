# E11 drift fingerprint, dev stage (DEV word lists)

## Reworded or new? (text level, share decided correctly)

| Similarity | Limit | 1 edit | 2 edits | 3 edits | Original found (1/2/3 edits) | New: DriftBench | New: BGL |
|---|---|---|---|---|---|---|---|
| minilm | 0.618 | 1.000 | 1.000 | 1.000 | 0.968 / 0.905 / 0.866 | 1.00 | 1.000 |
| word_overlap | 0.292 | 1.000 | 1.000 | 0.986 | 0.949 / 0.938 / 0.912 | 1.00 | 1.000 |

## What each window reports (57 windows; full method)

Limit for rare steps: 0.0042. Exact = the window reports the true type(s) and nothing else.

| Injected | Rate | True type | reworded | new_message | frequency | sequence | **Exact** |
|---|---|---|---|---|---|---|---|
| clean | 0.0 | nothing | 0.00 | 0.00 | 0.00 | 0.05 | **0.95** |
| insert | 0.05 | reworded | 1.00 | 0.00 | 0.00 | 0.05 | **0.95** |
| insert | 0.1 | reworded | 1.00 | 0.00 | 0.00 | 0.05 | **0.95** |
| insert | 0.2 | reworded | 1.00 | 0.00 | 0.00 | 0.05 | **0.95** |
| delete | 0.05 | reworded | 1.00 | 0.00 | 0.00 | 0.05 | **0.95** |
| delete | 0.1 | reworded | 1.00 | 0.00 | 0.00 | 0.05 | **0.95** |
| delete | 0.2 | reworded | 1.00 | 0.00 | 0.00 | 0.05 | **0.95** |
| synonym | 0.05 | reworded | 1.00 | 0.00 | 0.00 | 0.05 | **0.95** |
| synonym | 0.1 | reworded | 1.00 | 0.00 | 0.00 | 0.05 | **0.95** |
| synonym | 0.2 | reworded | 1.00 | 0.00 | 0.00 | 0.05 | **0.95** |
| split | 0.05 | reworded | 1.00 | 0.00 | 0.00 | 0.05 | **0.95** |
| split | 0.1 | reworded | 1.00 | 0.00 | 0.00 | 0.05 | **0.95** |
| split | 0.2 | reworded | 1.00 | 0.00 | 0.00 | 0.07 | **0.93** |
| merge | 0.05 | frequency + sequence | 0.00 | 0.00 | 1.00 | 1.00 | **1.00** |
| merge | 0.1 | frequency + sequence | 0.00 | 0.00 | 1.00 | 1.00 | **1.00** |
| merge | 0.2 | frequency + sequence | 0.00 | 0.00 | 1.00 | 1.00 | **1.00** |
| unseen | 0.05 | new_message | 0.00 | 0.98 | 0.00 | 0.05 | **0.93** |
| unseen | 0.1 | new_message | 0.00 | 1.00 | 0.00 | 0.05 | **0.95** |
| unseen | 0.2 | new_message | 0.00 | 1.00 | 0.00 | 0.05 | **0.95** |
| order | 0.05 | sequence | 0.00 | 0.00 | 0.00 | 1.00 | **1.00** |
| order | 0.1 | sequence | 0.00 | 0.00 | 0.00 | 1.00 | **1.00** |
| order | 0.2 | sequence | 0.00 | 0.00 | 0.00 | 1.00 | **1.00** |
| frequency | 0.1 | frequency | 0.00 | 0.00 | 0.00 | 0.07 | **0.00** |
| frequency | 0.2 | frequency | 0.00 | 0.00 | 1.00 | 0.04 | **0.96** |
| frequency | 0.5 | frequency | 0.00 | 0.00 | 1.00 | 0.04 | **0.96** |
| frequency | 1.0 | frequency | 0.00 | 0.00 | 1.00 | 0.04 | **0.96** |

Frequency changes that are reported: the first message named is one of the two changed ones in -, 100%, 100%, 100% of windows (rates 0.1, 0.2, 0.5, 1.0).

## Ablations (mean exact share over the seven original operators)

| Variant | Clean | rate 0.05 | rate 0.1 | rate 0.2 | Frequency changes, rate >= 0.2 | Reworded -> original |
|---|---|---|---|---|---|---|
| full | 0.947 | 0.960 | 0.962 | 0.960 | 0.965 | 1.000 |
| word overlap instead of MiniLM | 0.947 | 0.952 | 0.947 | 0.932 | 0.965 | 0.996 |
| no mapping back | 0.947 | 0.907 | 0.807 | 0.531 | 0.965 | 1.000 |
| no setting aside | 0.947 | 0.960 | 0.962 | 0.960 | 0.830 | 1.000 |

## Example reports (first window that reports something)

**clean** (rate 0.0)

- Order changed: "Received block &lt;BLK> of size &lt;NUM> from /&lt;IP>" then "Receiving empty packet for block &lt;BLK>" (0.0% -> 0.2% of steps)
- Order changed: "BLOCK* NameSystem.allocateBlock: &lt;PATH> &lt;BLK>" then "Receiving empty packet for block &lt;BLK>" (0.0% -> 0.1% of steps)
- Order changed: "Received block &lt;BLK> of size &lt;NUM> from /&lt;IP>" then "Verification succeeded for &lt;BLK>" (0.0% -> 0.1% of steps)

**insert** (rate 0.2)

- Reworded (195 lines): "Receiving block &lt;BLK> src: /&lt;IP> dest: /&lt;IP>" [+backup]
- Reworded (194 lines): "BLOCK* NameSystem.addStoredBlock: blockMap updated: &lt;IP> is added to &lt;BLK> size &lt;NUM>" [+internal]
- Reworded (189 lines): "PacketResponder &lt;NUM> for block &lt;BLK> &lt;*>" [+extra]

**delete** (rate 0.2)

- Reworded (195 lines): "BLOCK* NameSystem.delete: &lt;BLK> is added to invalidSet of &lt;IP>" [-to]
- Reworded (191 lines): "Received block &lt;BLK> of size &lt;NUM> from /&lt;IP>" [-size]
- Reworded (180 lines): "BLOCK* NameSystem.addStoredBlock: blockMap updated: &lt;IP> is added to &lt;BLK> size &lt;NUM>" [-size]

**synonym** (rate 0.2)

- Reworded (195 lines): "BLOCK* NameSystem.delete: &lt;BLK> is added to invalidSet of &lt;IP>" [added -> appended]
- Reworded (189 lines): "Received block &lt;BLK> of size &lt;NUM> from /&lt;IP>" [block -> segment]
- Reworded (186 lines): "Deleting block &lt;BLK> file &lt;PATH>&lt;BLK>" [Deleting -> Erasing]

**split** (rate 0.2)

- Reworded (101 lines): "Received block &lt;BLK> of size &lt;NUM> from /&lt;IP>" [Received -> Obtained]
- Reworded (100 lines): "Deleting block &lt;BLK> file &lt;PATH>&lt;BLK>" [+backup]
- Reworded (94 lines): "PacketResponder &lt;NUM> for block &lt;BLK> &lt;*>" [+active]

**merge** (rate 0.2)

- Logged more often: "Received block &lt;BLK> src: /&lt;IP> dest: /&lt;IP> of size &lt;NUM>" (0.1% -> 6.2% of lines)
- Logged more often: "PacketResponder &lt;BLK> &lt;NUM> Exception &lt;*>" (0.0% -> 3.5% of lines)
- Order changed: "BLOCK* NameSystem.delete: &lt;BLK> is added to invalidSet of &lt;IP>" then "BLOCK* NameSystem.addStoredBlock: blockMap updated: &lt;IP> is added to &lt;BLK> size &lt;NUM>" (0.0% -> 6.5% of steps)

**unseen** (rate 0.2)

- New message (19 lines): "Snapshot created for directory &lt;PATH>"
- New message (16 lines): "Lease renewed for client &lt;IP> on &lt;PATH>"
- New message (13 lines): "Disk usage report written for volume &lt;PATH>"

**order** (rate 0.2)

- Order changed: "BLOCK* NameSystem.addStoredBlock: blockMap updated: &lt;IP> is added to &lt;BLK> size &lt;NUM>" then "Received block &lt;BLK> of size &lt;NUM> from /&lt;IP>" (0.0% -> 2.4% of steps)
- Order changed: "BLOCK* NameSystem.delete: &lt;BLK> is added to invalidSet of &lt;IP>" then "BLOCK* NameSystem.addStoredBlock: blockMap updated: &lt;IP> is added to &lt;BLK> size &lt;NUM>" (0.0% -> 1.7% of steps)
- Order changed: "PacketResponder &lt;NUM> for block &lt;BLK> &lt;*>" then "Receiving block &lt;BLK> src: /&lt;IP> dest: /&lt;IP>" (0.0% -> 0.7% of steps)

**frequency** (rate 0.2)

- Logged less often: "Received block &lt;BLK> of size &lt;NUM> from /&lt;IP>" (15.6% -> 12.6% of lines)

