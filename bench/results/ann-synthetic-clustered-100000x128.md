# HNSW sweep: synthetic-clustered-100000x128

100000 base vectors x 128 dims, 1000 queries, metric l2, k=10. Ground truth: flat index (exact). M=16, ef_construction=200, build 30.5s (sequential). CPU: 12th Gen Intel(R) Core(TM) i5-1240P, Docker Desktop / WSL2 virtual machine on Windows. commit 0816e56cb11c.

| ef | recall@1 | recall@k | QPS 1t | QPS mt | p50 us | p99 us | dist/query |
|---|---|---|---|---|---|---|---|
| 10 | 0.9720 | 0.8366 | 23161 | 86313 (16t) | 40 | 117 | 311 |
| 16 | 0.9870 | 0.8976 | 17333 | 60410 (16t) | 55 | 108 | 397 |
| 32 | 0.9970 | 0.9659 | 10312 | 35253 (16t) | 92 | 178 | 575 |
| 64 | 1.0000 | 0.9948 | 6119 | 27438 (16t) | 157 | 256 | 789 |
| 128 | 1.0000 | 0.9992 | 3870 | 23984 (16t) | 247 | 414 | 973 |
| 256 | 1.0000 | 0.9997 | 2596 | 15302 (16t) | 375 | 579 | 1078 |
| 512 | 1.0000 | 0.9999 | 1761 | 10672 (16t) | 558 | 819 | 1128 |
