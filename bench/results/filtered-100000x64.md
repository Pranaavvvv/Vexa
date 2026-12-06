# Filtered search

100000 points x 64 dims (synthetic clustered), 2 sealed segments (loaded and sealed in 23.2s), 300 queries per filter, k=10, ef=64, one thread pinned. Field `b` has a numeric index, `u` holds the same values unindexed; buckets are hashed, so the filter is independent of the clusters. Recall is against exact filtered search. CPU: 12th Gen Intel(R) Core(TM) i5-1240P. commit 3da7af31765a.

| filter | indexed | selectivity | recall@10 | QPS 1t | p50 us | p99 us | dist/query | plans (per segment) | fallbacks |
|---|---|---|---|---|---|---|---|---|---|
| (none) | no | 1.000 | 0.9983 | 5125 | 183 | 397 | 1055 | hnsw:600 | 0 |
| b < 1.0 | yes | 0.001 | 1.0000 | 44813 | 21 | 49 | 112 | brute_force:600 | 0 |
| u < 1.0 | no | 0.001 | 1.0000 | 29 | 33145 | 55706 | 112 | brute_force:600 | 0 |
| b < 10.0 | yes | 0.010 | 1.0000 | 19189 | 49 | 98 | 1016 | brute_force:600 | 0 |
| u < 10.0 | no | 0.010 | 1.0000 | 30 | 32948 | 47088 | 1016 | brute_force:600 | 0 |
| b < 100.0 | yes | 0.100 | 1.0000 | 1854 | 518 | 859 | 9999 | brute_force:600 | 0 |
| u < 100.0 | no | 0.100 | 1.0000 | 46 | 21053 | 33538 | 24596 | filtered_hnsw:600 | 0 |
| b < 500.0 | yes | 0.500 | 1.0000 | 1793 | 550 | 672 | 1298 | filtered_hnsw:600 | 0 |
| u < 500.0 | no | 0.500 | 1.0000 | 901 | 1098 | 1423 | 1300 | filtered_hnsw:600 | 0 |
| b < 1000.0 | yes | 1.000 | 0.9983 | 2268 | 428 | 687 | 1055 | filtered_hnsw:600 | 0 |
| u < 1000.0 | no | 1.000 | 0.9983 | 1541 | 622 | 940 | 1055 | filtered_hnsw:600 | 0 |
