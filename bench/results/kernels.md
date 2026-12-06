# Distance kernels

CPU: 12th Gen Intel(R) Core(TM) i5-1240P (1 logical), Debian GNU/Linux 12 (bookworm), Docker Desktop / WSL2 virtual machine on Windows. rustc: rustc 1.100.1 (20ddd0171 2026-11-25). commit: a9e4f065acaf. Profile: release. Pools: hot = 32 rows (L1/L2 resident), cold = 16 MiB (exceeds L2). 
                 Median of 31 interleaved passes; ns/call is per distance evaluation.

| op | dim | pool | kernels | ns/call | vs scalar |
|---|---|---|---|---|---|
| dot | 96 | hot | scalar | 148.7 | 1.00x |
| dot | 96 | hot | autovec | 37.3 | 3.99x |
| dot | 96 | hot | avx2-fma | 31.4 | 4.74x |
| l2_sq | 96 | hot | scalar | 161.1 | 1.00x |
| l2_sq | 96 | hot | autovec | 43.4 | 3.71x |
| l2_sq | 96 | hot | avx2-fma | 28.3 | 5.69x |
| dot | 96 | cold | scalar | 163.2 | 1.00x |
| dot | 96 | cold | autovec | 90.9 | 1.80x |
| dot | 96 | cold | avx2-fma | 70.2 | 2.33x |
| l2_sq | 96 | cold | scalar | 159.9 | 1.00x |
| l2_sq | 96 | cold | autovec | 74.1 | 2.16x |
| l2_sq | 96 | cold | avx2-fma | 59.5 | 2.69x |
| dot | 128 | hot | scalar | 229.4 | 1.00x |
| dot | 128 | hot | autovec | 49.0 | 4.68x |
| dot | 128 | hot | avx2-fma | 34.6 | 6.63x |
| l2_sq | 128 | hot | scalar | 173.1 | 1.00x |
| l2_sq | 128 | hot | autovec | 41.2 | 4.20x |
| l2_sq | 128 | hot | avx2-fma | 21.8 | 7.95x |
| dot | 128 | cold | scalar | 170.9 | 1.00x |
| dot | 128 | cold | autovec | 77.9 | 2.19x |
| dot | 128 | cold | avx2-fma | 63.9 | 2.68x |
| l2_sq | 128 | cold | scalar | 198.4 | 1.00x |
| l2_sq | 128 | cold | autovec | 86.2 | 2.30x |
| l2_sq | 128 | cold | avx2-fma | 74.1 | 2.68x |
| dot | 384 | hot | scalar | 538.7 | 1.00x |
| dot | 384 | hot | autovec | 86.5 | 6.23x |
| dot | 384 | hot | avx2-fma | 54.9 | 9.81x |
| l2_sq | 384 | hot | scalar | 534.2 | 1.00x |
| l2_sq | 384 | hot | autovec | 87.6 | 6.09x |
| l2_sq | 384 | hot | avx2-fma | 54.1 | 9.87x |
| dot | 384 | cold | scalar | 473.0 | 1.00x |
| dot | 384 | cold | autovec | 209.9 | 2.25x |
| dot | 384 | cold | avx2-fma | 171.2 | 2.76x |
| l2_sq | 384 | cold | scalar | 545.2 | 1.00x |
| l2_sq | 384 | cold | autovec | 237.5 | 2.30x |
| l2_sq | 384 | cold | avx2-fma | 190.7 | 2.86x |
| dot | 768 | hot | scalar | 931.6 | 1.00x |
| dot | 768 | hot | autovec | 139.4 | 6.68x |
| dot | 768 | hot | avx2-fma | 85.8 | 10.86x |
| l2_sq | 768 | hot | scalar | 920.0 | 1.00x |
| l2_sq | 768 | hot | autovec | 148.8 | 6.18x |
| l2_sq | 768 | hot | avx2-fma | 84.4 | 10.89x |
| dot | 768 | cold | scalar | 1145.0 | 1.00x |
| dot | 768 | cold | autovec | 459.9 | 2.49x |
| dot | 768 | cold | avx2-fma | 380.6 | 3.01x |
| l2_sq | 768 | cold | scalar | 1177.3 | 1.00x |
| l2_sq | 768 | cold | autovec | 505.1 | 2.33x |
| l2_sq | 768 | cold | avx2-fma | 401.4 | 2.93x |
| dot | 1536 | hot | scalar | 2002.8 | 1.00x |
| dot | 1536 | hot | autovec | 285.2 | 7.02x |
| dot | 1536 | hot | avx2-fma | 164.0 | 12.22x |
| l2_sq | 1536 | hot | scalar | 1805.7 | 1.00x |
| l2_sq | 1536 | hot | autovec | 279.5 | 6.46x |
| l2_sq | 1536 | hot | avx2-fma | 153.8 | 11.74x |
| dot | 1536 | cold | scalar | 1972.7 | 1.00x |
| dot | 1536 | cold | autovec | 712.1 | 2.77x |
| dot | 1536 | cold | avx2-fma | 556.1 | 3.55x |
| l2_sq | 1536 | cold | scalar | 2375.6 | 1.00x |
| l2_sq | 1536 | cold | autovec | 813.4 | 2.92x |
| l2_sq | 1536 | cold | avx2-fma | 728.0 | 3.26x |
