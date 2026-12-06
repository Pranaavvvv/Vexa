# Concurrent writes and searches

50000 points x 64 dims preloaded and sealed, then 100 upsert batches of 1000 new points from one writer while 2 reader threads search (k=10, ef=64) without pause. Segments seal at 20000 rows; backpressure at 3x that. Fsync policy `Never`, so the numbers show sealing stalls, not fsync cost. CPU: 12th Gen Intel(R) Core(TM) i5-1240P. commit 21d29e757aae.

| sealing | points/s written | write p50 us | write p99 us | write max us | searches | search p50 us | search p99 us | search p99.9 us | segments at end |
|---|---|---|---|---|---|---|---|---|---|
| background | 4245 | 4596 | 6593446 | 16483615 | 8188 | 5652 | 10035 | 15852 | 6 |
| inline | 1033 | 1743 | 24561844 | 55398367 | 383210 | 394 | 1658 | 2630 | 2 |
