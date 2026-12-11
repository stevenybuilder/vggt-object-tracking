# VGGT on the MuJoCo 4.1 sweep: per-frame errors (frames 1..N-1), from scores_per_frame.jsonl

| source | input mode | target coverage | scans | frames | rotation median (deg) | rotation p90 (deg) | position median (mm) | position p90 (mm) | ADD median (mm) | ADD p90 (mm) |
|---|---|---|---|---|---|---|---|---|---|---|
| camera only (VGGT) | raw | all | 150 | 1842 | 90.02 | 171.31 | 0.38 | 0.82 | 39.02 | 72.64 |
| camera only (VGGT) | raw | 0 % | 12 | 84 | 119.98 | 179.97 | 0.19 | 0.56 | 49.00 | 74.18 |
| camera only (VGGT) | raw | 15 % | 42 | 534 | 89.08 | 168.67 | 0.37 | 0.80 | 37.11 | 72.36 |
| camera only (VGGT) | raw | 30 % | 66 | 702 | 90.00 | 171.35 | 0.38 | 0.78 | 38.87 | 72.64 |
| camera only (VGGT) | raw | 45 % | 18 | 438 | 90.41 | 169.51 | 0.43 | 0.98 | 40.52 | 72.62 |
| camera only (VGGT) | raw | 60 % | 12 | 84 | 120.03 | 179.88 | 0.54 | 1.23 | 49.00 | 74.20 |
| camera only (VGGT) | object | all | 150 | 1842 | 4.03 | 23.47 | 3.75 | 14.89 | 4.88 | 23.72 |
| camera only (VGGT) | object | 0 % | 12 | 84 | 2.99 | 6.04 | 3.46 | 7.68 | 4.05 | 10.85 |
| camera only (VGGT) | object | 15 % | 42 | 534 | 2.97 | 31.80 | 2.77 | 40.60 | 3.73 | 44.22 |
| camera only (VGGT) | object | 30 % | 66 | 702 | 3.86 | 9.98 | 3.43 | 10.11 | 4.42 | 11.62 |
| camera only (VGGT) | object | 45 % | 18 | 438 | 6.20 | 33.84 | 5.05 | 16.14 | 8.56 | 28.79 |
| camera only (VGGT) | object | 60 % | 12 | 84 | 12.11 | 39.69 | 11.67 | 64.92 | 20.73 | 64.42 |
| camera only (VGGT) | object_hand | all | 150 | 1842 | 4.31 | 10.13 | 4.80 | 11.31 | 5.85 | 12.54 |
| camera only (VGGT) | object_hand | 0 % | 12 | 84 | 2.99 | 6.04 | 3.46 | 7.68 | 4.05 | 10.85 |
| camera only (VGGT) | object_hand | 15 % | 42 | 534 | 3.63 | 10.83 | 6.34 | 12.48 | 6.90 | 13.54 |
| camera only (VGGT) | object_hand | 30 % | 66 | 702 | 4.25 | 8.51 | 4.42 | 11.75 | 5.47 | 11.86 |
| camera only (VGGT) | object_hand | 45 % | 18 | 438 | 4.95 | 10.03 | 4.53 | 8.87 | 5.51 | 10.72 |
| camera only (VGGT) | object_hand | 60 % | 12 | 84 | 8.94 | 18.69 | 6.15 | 11.83 | 10.30 | 14.13 |
| camera only (VGGT) | object_crop | all | 150 | 1842 | 5.66 | 20.31 | 8.76 | 57.84 | 10.07 | 59.71 |
| camera only (VGGT) | object_crop | 0 % | 12 | 84 | 3.51 | 11.11 | 4.62 | 15.80 | 5.84 | 16.95 |
| camera only (VGGT) | object_crop | 15 % | 42 | 534 | 4.78 | 15.36 | 6.64 | 19.54 | 8.16 | 22.87 |
| camera only (VGGT) | object_crop | 30 % | 66 | 702 | 5.73 | 13.67 | 8.77 | 38.51 | 10.07 | 38.47 |
| camera only (VGGT) | object_crop | 45 % | 18 | 438 | 7.03 | 79.12 | 13.16 | 371.48 | 14.46 | 375.13 |
| camera only (VGGT) | object_crop | 60 % | 12 | 84 | 9.53 | 88.89 | 18.63 | 319.97 | 22.74 | 322.46 |
| gyro only, object gyro | object | all | 150 | 1842 | 1.49 | 4.20 | - | - | - | - |
| gyro only, object gyro | object | 0 % | 12 | 84 | 1.81 | 3.77 | - | - | - | - |
| gyro only, object gyro | object | 15 % | 42 | 534 | 0.99 | 3.96 | - | - | - | - |
| gyro only, object gyro | object | 30 % | 66 | 702 | 1.51 | 4.36 | - | - | - | - |
| gyro only, object gyro | object | 45 % | 18 | 438 | 1.50 | 3.78 | - | - | - | - |
| gyro only, object gyro | object | 60 % | 12 | 84 | 3.27 | 8.36 | - | - | - | - |
| gyro only, object gyro | object_crop | all | 150 | 1842 | 1.18 | 4.33 | - | - | - | - |
| gyro only, object gyro | object_crop | 0 % | 12 | 84 | 0.76 | 1.79 | - | - | - | - |
| gyro only, object gyro | object_crop | 15 % | 42 | 534 | 0.89 | 3.14 | - | - | - | - |
| gyro only, object gyro | object_crop | 30 % | 66 | 702 | 1.73 | 5.48 | - | - | - | - |
| gyro only, object gyro | object_crop | 45 % | 18 | 438 | 1.04 | 3.48 | - | - | - | - |
| gyro only, object gyro | object_crop | 60 % | 12 | 84 | 1.75 | 59.98 | - | - | - | - |
| fused, object gyro | object | all | 150 | 1842 | 1.86 | 6.47 | - | - | - | - |
| fused, object gyro | object | 0 % | 12 | 84 | 1.65 | 3.16 | - | - | - | - |
| fused, object gyro | object | 15 % | 42 | 534 | 1.27 | 4.72 | - | - | - | - |
| fused, object gyro | object | 30 % | 66 | 702 | 1.63 | 4.80 | - | - | - | - |
| fused, object gyro | object | 45 % | 18 | 438 | 3.28 | 9.08 | - | - | - | - |
| fused, object gyro | object | 60 % | 12 | 84 | 2.48 | 6.15 | - | - | - | - |
| fused, object gyro | object_crop | all | 150 | 1842 | 2.25 | 8.33 | - | - | - | - |
| fused, object gyro | object_crop | 0 % | 12 | 84 | 0.85 | 2.04 | - | - | - | - |
| fused, object gyro | object_crop | 15 % | 42 | 534 | 3.04 | 8.80 | - | - | - | - |
| fused, object gyro | object_crop | 30 % | 66 | 702 | 2.31 | 8.07 | - | - | - | - |
| fused, object gyro | object_crop | 45 % | 18 | 438 | 2.34 | 8.18 | - | - | - | - |
| fused, object gyro | object_crop | 60 % | 12 | 84 | 2.10 | 59.97 | - | - | - | - |
| gyro only, forearm gyro | object | all | 150 | 1842 | 3.66 | 13.75 | - | - | - | - |
| gyro only, forearm gyro | object | 0 % | 12 | 84 | 1.98 | 5.93 | - | - | - | - |
| gyro only, forearm gyro | object | 15 % | 42 | 534 | 2.43 | 30.53 | - | - | - | - |
| gyro only, forearm gyro | object | 30 % | 66 | 702 | 3.19 | 8.82 | - | - | - | - |
| gyro only, forearm gyro | object | 45 % | 18 | 438 | 5.89 | 19.45 | - | - | - | - |
| gyro only, forearm gyro | object | 60 % | 12 | 84 | 9.59 | 39.07 | - | - | - | - |
| gyro only, forearm gyro | object_crop | all | 150 | 1842 | 4.85 | 16.22 | - | - | - | - |
| gyro only, forearm gyro | object_crop | 0 % | 12 | 84 | 2.11 | 8.23 | - | - | - | - |
| gyro only, forearm gyro | object_crop | 15 % | 42 | 534 | 3.99 | 14.57 | - | - | - | - |
| gyro only, forearm gyro | object_crop | 30 % | 66 | 702 | 5.17 | 12.30 | - | - | - | - |
| gyro only, forearm gyro | object_crop | 45 % | 18 | 438 | 5.93 | 33.24 | - | - | - | - |
| gyro only, forearm gyro | object_crop | 60 % | 12 | 84 | 7.77 | 29.11 | - | - | - | - |
| fused, forearm gyro | object | all | 150 | 1842 | 3.02 | 14.36 | - | - | - | - |
| fused, forearm gyro | object | 0 % | 12 | 84 | 2.31 | 5.23 | - | - | - | - |
| fused, forearm gyro | object | 15 % | 42 | 534 | 2.03 | 31.36 | - | - | - | - |
| fused, forearm gyro | object | 30 % | 66 | 702 | 2.79 | 8.60 | - | - | - | - |
| fused, forearm gyro | object | 45 % | 18 | 438 | 5.43 | 26.21 | - | - | - | - |
| fused, forearm gyro | object | 60 % | 12 | 84 | 10.01 | 36.05 | - | - | - | - |
| fused, forearm gyro | object_crop | all | 150 | 1842 | 5.00 | 15.87 | - | - | - | - |
| fused, forearm gyro | object_crop | 0 % | 12 | 84 | 2.90 | 9.60 | - | - | - | - |
| fused, forearm gyro | object_crop | 15 % | 42 | 534 | 4.95 | 13.83 | - | - | - | - |
| fused, forearm gyro | object_crop | 30 % | 66 | 702 | 4.79 | 11.84 | - | - | - | - |
| fused, forearm gyro | object_crop | 45 % | 18 | 438 | 5.98 | 29.10 | - | - | - | - |
| fused, forearm gyro | object_crop | 60 % | 12 | 84 | 8.76 | 44.59 | - | - | - | - |
