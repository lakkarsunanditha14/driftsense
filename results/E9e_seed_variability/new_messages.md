# False alarms after ONE new line (1000 normal validation sessions)

Share of sessions that raise an alert, v1.1 seeds 0-9. Word list `final` is used by the test, `dev` is not.

| Word list | New message | s0 | s1 | s2 | s3 | s4 | s5 | s6 | s7 | s8 | s9 | mean |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| final | Checksum verified for block &lt;BLK&gt; | 0.02 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| final | Heartbeat sent to namenode &lt;IP&gt; | 0.04 | 0.00 | 0.01 | 0.04 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.01 |
| final | Block report processed for &lt;BLK&gt; in &lt;NUM&gt; ms | 0.24 | 0.00 | 0.04 | 0.04 | 0.00 | 0.00 | 0.00 | 0.00 | 0.06 | 0.07 | 0.05 |
| final | Cache refreshed for volume &lt;PATH&gt; | 0.39 | 0.00 | 0.15 | 0.13 | 0.01 | 0.14 | 0.06 | 0.07 | 0.10 | 0.43 | 0.15 |
| final | Scanner started verification of &lt;BLK&gt; | 0.02 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| dev | Lease renewed for client &lt;IP&gt; on &lt;PATH&gt; | 0.01 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| dev | Disk usage report written for volume &lt;PATH&gt; | 0.96 | 0.68 | 1.00 | 0.76 | 0.70 | 0.88 | 0.40 | 1.00 | 0.99 | 1.00 | 0.84 |
| dev | Metrics flushed after &lt;NUM&gt; ms | 0.05 | 0.00 | 0.01 | 0.01 | 0.00 | 0.00 | 0.00 | 0.00 | 0.03 | 0.00 | 0.01 |
| dev | Balancer moved &lt;NUM&gt; bytes to node &lt;IP&gt; | 0.02 | 0.00 | 0.00 | 0.02 | 0.00 | 0.00 | 0.00 | 0.00 | 0.02 | 0.00 | 0.01 |
| dev | Snapshot created for directory &lt;PATH&gt; | 0.02 | 0.00 | 0.00 | 0.01 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
