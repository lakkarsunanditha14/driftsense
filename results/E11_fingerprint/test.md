# E11 drift fingerprint, test stage (FINAL word lists)

## Reworded or new? (text level, share decided correctly)

| Similarity | Limit | 1 edit | 2 edits | 3 edits | Original found (1/2/3 edits) | New: DriftBench | New: BGL |
|---|---|---|---|---|---|---|---|
| minilm | 0.618 | 1.000 | 1.000 | 0.995 | 0.977 / 0.907 / 0.876 | 0.40 | 1.000 |
| word_overlap | 0.292 | 1.000 | 0.991 | 0.995 | 0.950 / 0.930 / 0.917 | 0.60 | 0.986 |

## What each window reports (100 windows; full method)

Limit for rare steps: 0.0042. Exact = the window reports the true type(s) and nothing else.

| Injected | Rate | True type | reworded | new_message | frequency | sequence | **Exact** |
|---|---|---|---|---|---|---|---|
| clean | 0.0 | nothing | 0.00 | 0.00 | 0.01 | 0.05 | **0.94** |
| insert | 0.05 | reworded | 1.00 | 0.00 | 0.01 | 0.05 | **0.94** |
| insert | 0.1 | reworded | 1.00 | 0.00 | 0.01 | 0.05 | **0.94** |
| insert | 0.2 | reworded | 1.00 | 0.00 | 0.01 | 0.05 | **0.94** |
| delete | 0.05 | reworded | 1.00 | 0.00 | 0.01 | 0.05 | **0.94** |
| delete | 0.1 | reworded | 1.00 | 0.00 | 0.01 | 0.05 | **0.94** |
| delete | 0.2 | reworded | 1.00 | 0.00 | 0.01 | 0.05 | **0.94** |
| synonym | 0.05 | reworded | 1.00 | 0.00 | 0.01 | 0.05 | **0.94** |
| synonym | 0.1 | reworded | 1.00 | 0.00 | 0.03 | 0.05 | **0.94** |
| synonym | 0.2 | reworded | 1.00 | 0.00 | 0.03 | 0.05 | **0.94** |
| split | 0.05 | reworded | 1.00 | 0.00 | 0.01 | 0.05 | **0.94** |
| split | 0.1 | reworded | 1.00 | 0.00 | 0.01 | 0.05 | **0.94** |
| split | 0.2 | reworded | 1.00 | 0.00 | 0.01 | 0.05 | **0.94** |
| merge | 0.05 | frequency + sequence | 0.00 | 0.00 | 1.00 | 1.00 | **1.00** |
| merge | 0.1 | frequency + sequence | 0.00 | 0.00 | 1.00 | 1.00 | **1.00** |
| merge | 0.2 | frequency + sequence | 0.00 | 0.00 | 1.00 | 1.00 | **1.00** |
| unseen | 0.05 | new_message | 0.93 | 0.85 | 0.01 | 0.61 | **0.03** |
| unseen | 0.1 | new_message | 1.00 | 0.99 | 0.01 | 0.97 | **0.00** |
| unseen | 0.2 | new_message | 1.00 | 1.00 | 0.05 | 0.96 | **0.00** |
| order | 0.05 | sequence | 0.00 | 0.00 | 0.01 | 1.00 | **0.99** |
| order | 0.1 | sequence | 0.00 | 0.00 | 0.01 | 1.00 | **0.99** |
| order | 0.2 | sequence | 0.00 | 0.00 | 0.01 | 1.00 | **0.99** |
| frequency | 0.1 | frequency | 0.00 | 0.00 | 0.01 | 0.05 | **0.01** |
| frequency | 0.2 | frequency | 0.00 | 0.00 | 0.38 | 0.05 | **0.36** |
| frequency | 0.5 | frequency | 0.00 | 0.00 | 1.00 | 0.16 | **0.84** |
| frequency | 1.0 | frequency | 0.00 | 0.00 | 1.00 | 0.04 | **0.96** |

Frequency changes that are reported: the first message named is one of the two changed ones in 0%, 100%, 48%, 100% of windows (rates 0.1, 0.2, 0.5, 1.0).

## Ablations (mean exact share over the seven original operators)

| Variant | Clean | rate 0.05 | rate 0.1 | rate 0.2 | Frequency changes, rate >= 0.2 | Reworded -> original |
|---|---|---|---|---|---|---|
| full | 0.940 | 0.826 | 0.821 | 0.821 | 0.720 | 0.914 |
| word overlap instead of MiniLM | 0.940 | 0.834 | 0.819 | 0.816 | 0.720 | 0.937 |
| no mapping back | 0.940 | 0.777 | 0.556 | 0.387 | 0.720 | 0.914 |
| no setting aside | 0.940 | 0.826 | 0.821 | 0.821 | 0.577 | 0.914 |

## Example reports (first window that reports something)

**clean** (rate 0.0)

- Order changed: "BLOCK* NameSystem.addStoredBlock: blockMap updated: &lt;IP> is added to &lt;BLK> size &lt;NUM>" then "BLOCK* NameSystem.allocateBlock: &lt;PATH> &lt;BLK>" (0.0% -> 0.5% of steps)
- Order changed: "Received block &lt;BLK> src: /&lt;IP> dest: /&lt;IP> of size &lt;NUM>" then "Receiving block &lt;BLK> src: /&lt;IP> dest: /&lt;IP>" (0.0% -> 0.2% of steps)
- Order changed: "Receiving block &lt;BLK> src: /&lt;IP> dest: /&lt;IP>" then "&lt;IP> Served block &lt;BLK> to /&lt;IP>" (0.0% -> 0.2% of steps)

**insert** (rate 0.2)

- Reworded (200 lines): "BLOCK* NameSystem.delete: &lt;BLK> is added to invalidSet of &lt;IP>" [+async]
- Reworded (189 lines): "Receiving block &lt;BLK> src: /&lt;IP> dest: /&lt;IP>" [+new]
- Reworded (185 lines): "Deleting block &lt;BLK> file &lt;PATH>&lt;BLK>" [+pending]

**delete** (rate 0.2)

- Reworded (196 lines): "BLOCK* NameSystem.addStoredBlock: blockMap updated: &lt;IP> is added to &lt;BLK> size &lt;NUM>" [-is]
- Reworded (191 lines): "Received block &lt;BLK> of size &lt;NUM> from /&lt;IP>" [-of]
- Reworded (185 lines): "Deleting block &lt;BLK> file &lt;PATH>&lt;BLK>" [-file]

**synonym** (rate 0.2)

- Reworded (197 lines): "Received block &lt;BLK> of size &lt;NUM> from /&lt;IP>" [block -> chunk]
- Reworded (193 lines): "BLOCK* NameSystem.delete: &lt;BLK> is added to invalidSet of &lt;IP>" [added -> inserted]
- Reworded (186 lines): "Receiving block &lt;BLK> src: /&lt;IP> dest: /&lt;IP>" [block -> chunk]

**split** (rate 0.2)

- Reworded (111 lines): "Received block &lt;BLK> of size &lt;NUM> from /&lt;IP>" [size -> length]
- Reworded (105 lines): "BLOCK* NameSystem.addStoredBlock: blockMap updated: &lt;IP> is added to &lt;BLK> size &lt;NUM>" [size -> length]
- Reworded (100 lines): "BLOCK* NameSystem.delete: &lt;BLK> is added to invalidSet of &lt;IP>" [added -> inserted]

**merge** (rate 0.2)

- Logged more often: "Received block &lt;BLK> src: /&lt;IP> dest: /&lt;IP> of size &lt;NUM>" (0.1% -> 6.6% of lines)
- Logged more often: "PacketResponder &lt;BLK> &lt;NUM> Exception &lt;*>" (0.0% -> 3.9% of lines)
- Logged less often: "Receiving block &lt;BLK> src: /&lt;IP> dest: /&lt;IP>" (15.8% -> 13.8% of lines)

**unseen** (rate 0.2)

- Reworded (15 lines): "Verification succeeded for &lt;BLK>" [Verification succeeded -> Checksum verified, +block]
- Reworded (15 lines): "Received block &lt;BLK> of size &lt;NUM> from /&lt;IP>" [Received block -> Block report processed for, of size -> in, from /&lt;IP> -> ms]
- Reworded (8 lines): "Verification succeeded for &lt;BLK>" [Verification succeeded for -> Scanner started verification of]

**order** (rate 0.2)

- Order changed: "BLOCK* NameSystem.addStoredBlock: blockMap updated: &lt;IP> is added to &lt;BLK> size &lt;NUM>" then "Received block &lt;BLK> of size &lt;NUM> from /&lt;IP>" (0.0% -> 2.4% of steps)
- Order changed: "BLOCK* NameSystem.delete: &lt;BLK> is added to invalidSet of &lt;IP>" then "BLOCK* NameSystem.addStoredBlock: blockMap updated: &lt;IP> is added to &lt;BLK> size &lt;NUM>" (0.0% -> 1.2% of steps)
- Order changed: "PacketResponder &lt;NUM> for block &lt;BLK> &lt;*>" then "Receiving block &lt;BLK> src: /&lt;IP> dest: /&lt;IP>" (0.0% -> 1.2% of steps)

**frequency** (rate 0.2)

- Logged less often: "BLOCK* NameSystem.addStoredBlock: blockMap updated: &lt;IP> is added to &lt;BLK> size &lt;NUM>" (15.8% -> 12.5% of lines)

