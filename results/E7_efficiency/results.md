# E7 efficiency (HDFS test split, CPU, 4 threads)

Latency: 1000 random test sessions scored one at a time (session row -> score). Throughput: all test sessions in batches of 1024.

| Engine | Size | PR-AUC | F1 | Alerts differing from PyTorch | Latency p50 / p95 (ms) | Model-only p50 / p95 (ms) | Sessions/s | Lines/s | Peak extra RAM |
|---|---|---|---|---|---|---|---|---|---|
| pytorch_fp32 | 378 KB | 0.9976 | 0.9736 | 0 | 6.46 / 8.52 | 3.87 / 5.23 | 11,271 | 173,111 | 179 MB |
| onnx_fp32 | 452 KB | 0.9976 | 0.9736 | 0 | 2.66 / 4.35 | 1.06 / 1.86 | 9,039 | 138,826 | 257 MB |
| onnx_int8 | 216 KB | 0.9976 | 0.9742 | 2 | 2.50 / 3.98 | 0.99 / 2.32 | 9,448 | 145,109 | 173 MB |

Speed-up of onnx_int8 vs PyTorch: 2.1x at p95 latency, 0.8x in throughput. Max |score difference| ONNX FP32 vs PyTorch: 1.38e-05; INT8 vs PyTorch: 1.67 (logit units).
