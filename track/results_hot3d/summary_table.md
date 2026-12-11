# VGGT on HOT3D (real video) with SIMULATED gyros (from motion capture, relative to the camera): per-frame errors, frames 1..N-1, from scores_per_frame.jsonl

| source | input mode | hidden share (per frame) | tracks | frames | rotation median (deg) | rotation p90 (deg) | frames > 30 deg | position median (mm) | position p90 (mm) | ADD median (mm) | ADD p90 (mm) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| camera only (VGGT) | raw | all | 83 | 4067 | 36.22 | 112.73 | 55.9 % | 118.60 | 328.51 | 129.06 | 333.28 |
| camera only (VGGT) | raw | 0-5 % | 79 | 2197 | 33.01 | 103.35 | 52.5 % | 113.68 | 312.13 | 118.68 | 315.94 |
| camera only (VGGT) | raw | 5-20 % | 78 | 1280 | 40.06 | 109.78 | 62.5 % | 129.74 | 328.24 | 142.21 | 332.65 |
| camera only (VGGT) | raw | 20-40 % | 50 | 467 | 31.79 | 110.70 | 51.4 % | 90.17 | 371.20 | 97.78 | 383.46 |
| camera only (VGGT) | raw | 40-60 % | 20 | 73 | 104.75 | 158.33 | 72.6 % | 166.04 | 324.23 | 200.92 | 331.03 |
| camera only (VGGT) | raw | 60+ % | 11 | 50 | 57.67 | 127.75 | 54.0 % | 188.77 | 450.81 | 205.88 | 418.11 |
| camera only (VGGT) | object | all | 83 | 4067 | 29.55 | 134.38 | 49.7 % | 150.52 | 419.40 | 160.62 | 419.42 |
| camera only (VGGT) | object | 0-5 % | 79 | 2197 | 25.71 | 134.57 | 46.1 % | 148.38 | 393.17 | 155.56 | 394.03 |
| camera only (VGGT) | object | 5-20 % | 78 | 1280 | 31.87 | 133.90 | 52.0 % | 142.57 | 436.18 | 157.50 | 435.67 |
| camera only (VGGT) | object | 20-40 % | 50 | 467 | 35.91 | 138.24 | 56.3 % | 182.65 | 496.52 | 185.68 | 497.27 |
| camera only (VGGT) | object | 40-60 % | 20 | 73 | 73.54 | 155.21 | 74.0 % | 261.07 | 584.62 | 262.10 | 583.05 |
| camera only (VGGT) | object | 60+ % | 11 | 50 | 42.08 | 113.84 | 52.0 % | 103.42 | 674.93 | 113.50 | 674.65 |
| camera only (VGGT) | object_crop | all | 83 | 4067 | 27.11 | 124.60 | 47.3 % | 199.66 | 472.13 | 204.20 | 474.00 |
| camera only (VGGT) | object_crop | 0-5 % | 79 | 2197 | 22.66 | 117.34 | 42.9 % | 172.80 | 466.33 | 174.53 | 465.45 |
| camera only (VGGT) | object_crop | 5-20 % | 78 | 1280 | 29.48 | 129.89 | 49.1 % | 244.67 | 491.27 | 248.18 | 494.27 |
| camera only (VGGT) | object_crop | 20-40 % | 50 | 467 | 35.20 | 112.99 | 56.7 % | 194.06 | 476.68 | 198.74 | 479.15 |
| camera only (VGGT) | object_crop | 40-60 % | 20 | 73 | 60.75 | 146.45 | 63.0 % | 296.97 | 430.40 | 301.12 | 429.77 |
| camera only (VGGT) | object_crop | 60+ % | 11 | 50 | 84.47 | 127.93 | 80.0 % | 240.06 | 637.56 | 240.80 | 662.18 |
| gyro only, object gyro | object | all | 83 | 4067 | 18.13 | 94.47 | 33.1 % | - | - | - | - |
| gyro only, object gyro | object | 0-5 % | 79 | 2197 | 15.26 | 95.02 | 30.8 % | - | - | - | - |
| gyro only, object gyro | object | 5-20 % | 78 | 1280 | 21.47 | 89.08 | 37.0 % | - | - | - | - |
| gyro only, object gyro | object | 20-40 % | 50 | 467 | 20.10 | 87.84 | 31.5 % | - | - | - | - |
| gyro only, object gyro | object | 40-60 % | 20 | 73 | 26.00 | 113.94 | 45.2 % | - | - | - | - |
| gyro only, object gyro | object | 60+ % | 11 | 50 | 18.17 | 124.44 | 36.0 % | - | - | - | - |
| gyro only, object gyro | object_crop | all | 83 | 4067 | 14.01 | 72.96 | 28.4 % | - | - | - | - |
| gyro only, object gyro | object_crop | 0-5 % | 79 | 2197 | 12.64 | 70.99 | 28.6 % | - | - | - | - |
| gyro only, object gyro | object_crop | 5-20 % | 78 | 1280 | 16.02 | 77.31 | 28.3 % | - | - | - | - |
| gyro only, object gyro | object_crop | 20-40 % | 50 | 467 | 12.82 | 63.13 | 23.1 % | - | - | - | - |
| gyro only, object gyro | object_crop | 40-60 % | 20 | 73 | 32.13 | 135.41 | 52.1 % | - | - | - | - |
| gyro only, object gyro | object_crop | 60+ % | 11 | 50 | 21.11 | 53.90 | 36.0 % | - | - | - | - |
| gyro only, object gyro, TRUE mount from gt (reference, no camera) | object | all | 83 | 4067 | 2.59 | 10.49 | 0.0 % | - | - | - | - |
| gyro only, object gyro, TRUE mount from gt (reference, no camera) | object | 0-5 % | 79 | 2197 | 2.52 | 10.24 | 0.0 % | - | - | - | - |
| gyro only, object gyro, TRUE mount from gt (reference, no camera) | object | 5-20 % | 78 | 1280 | 2.47 | 11.45 | 0.0 % | - | - | - | - |
| gyro only, object gyro, TRUE mount from gt (reference, no camera) | object | 20-40 % | 50 | 467 | 3.71 | 10.42 | 0.0 % | - | - | - | - |
| gyro only, object gyro, TRUE mount from gt (reference, no camera) | object | 40-60 % | 20 | 73 | 2.08 | 9.79 | 0.0 % | - | - | - | - |
| gyro only, object gyro, TRUE mount from gt (reference, no camera) | object | 60+ % | 11 | 50 | 2.52 | 7.92 | 0.0 % | - | - | - | - |
| fused, object gyro | object | all | 83 | 4067 | 19.73 | 90.60 | 36.8 % | - | - | - | - |
| fused, object gyro | object | 0-5 % | 79 | 2197 | 17.72 | 96.84 | 34.3 % | - | - | - | - |
| fused, object gyro | object | 5-20 % | 78 | 1280 | 21.51 | 82.71 | 38.8 % | - | - | - | - |
| fused, object gyro | object | 20-40 % | 50 | 467 | 25.42 | 66.10 | 40.0 % | - | - | - | - |
| fused, object gyro | object | 40-60 % | 20 | 73 | 29.57 | 90.49 | 49.3 % | - | - | - | - |
| fused, object gyro | object | 60+ % | 11 | 50 | 16.33 | 121.41 | 46.0 % | - | - | - | - |
| fused, object gyro | object_crop | all | 83 | 4067 | 15.74 | 72.64 | 31.1 % | - | - | - | - |
| fused, object gyro | object_crop | 0-5 % | 79 | 2197 | 15.65 | 65.98 | 32.9 % | - | - | - | - |
| fused, object gyro | object_crop | 5-20 % | 78 | 1280 | 15.91 | 85.46 | 30.2 % | - | - | - | - |
| fused, object gyro | object_crop | 20-40 % | 50 | 467 | 17.07 | 69.07 | 26.3 % | - | - | - | - |
| fused, object gyro | object_crop | 40-60 % | 20 | 73 | 17.82 | 111.19 | 32.9 % | - | - | - | - |
| fused, object gyro | object_crop | 60+ % | 11 | 50 | 11.65 | 40.68 | 16.0 % | - | - | - | - |
| gyro only, wrist gyro | object | all | 59 | 2891 | 43.89 | 119.85 | 64.4 % | - | - | - | - |
| gyro only, wrist gyro | object | 0-5 % | 55 | 1471 | 42.00 | 119.00 | 64.5 % | - | - | - | - |
| gyro only, wrist gyro | object | 5-20 % | 56 | 968 | 44.38 | 117.39 | 60.0 % | - | - | - | - |
| gyro only, wrist gyro | object | 20-40 % | 35 | 348 | 48.74 | 125.01 | 73.3 % | - | - | - | - |
| gyro only, wrist gyro | object | 40-60 % | 14 | 57 | 93.89 | 137.16 | 82.5 % | - | - | - | - |
| gyro only, wrist gyro | object | 60+ % | 9 | 47 | 78.90 | 113.26 | 61.7 % | - | - | - | - |
| gyro only, wrist gyro | object_crop | all | 59 | 2891 | 34.60 | 119.47 | 56.2 % | - | - | - | - |
| gyro only, wrist gyro | object_crop | 0-5 % | 55 | 1471 | 34.18 | 115.21 | 56.9 % | - | - | - | - |
| gyro only, wrist gyro | object_crop | 5-20 % | 56 | 968 | 35.80 | 121.74 | 54.4 % | - | - | - | - |
| gyro only, wrist gyro | object_crop | 20-40 % | 35 | 348 | 38.20 | 116.61 | 63.5 % | - | - | - | - |
| gyro only, wrist gyro | object_crop | 40-60 % | 14 | 57 | 27.31 | 143.60 | 43.9 % | - | - | - | - |
| gyro only, wrist gyro | object_crop | 60+ % | 9 | 47 | 23.46 | 81.72 | 29.8 % | - | - | - | - |
| fused, wrist gyro | object | all | 59 | 2891 | 30.62 | 127.24 | 51.0 % | - | - | - | - |
| fused, wrist gyro | object | 0-5 % | 55 | 1471 | 28.51 | 124.12 | 47.9 % | - | - | - | - |
| fused, wrist gyro | object | 5-20 % | 56 | 968 | 30.92 | 125.62 | 51.2 % | - | - | - | - |
| fused, wrist gyro | object | 20-40 % | 35 | 348 | 35.40 | 128.76 | 60.3 % | - | - | - | - |
| fused, wrist gyro | object | 40-60 % | 14 | 57 | 89.70 | 150.12 | 63.2 % | - | - | - | - |
| fused, wrist gyro | object | 60+ % | 9 | 47 | 45.84 | 113.16 | 55.3 % | - | - | - | - |
| fused, wrist gyro | object_crop | all | 59 | 2891 | 28.91 | 128.57 | 49.0 % | - | - | - | - |
| fused, wrist gyro | object_crop | 0-5 % | 55 | 1471 | 27.40 | 116.57 | 47.0 % | - | - | - | - |
| fused, wrist gyro | object_crop | 5-20 % | 56 | 968 | 30.47 | 138.85 | 50.8 % | - | - | - | - |
| fused, wrist gyro | object_crop | 20-40 % | 35 | 348 | 35.64 | 105.20 | 57.5 % | - | - | - | - |
| fused, wrist gyro | object_crop | 40-60 % | 14 | 57 | 18.95 | 138.37 | 40.4 % | - | - | - | - |
| fused, wrist gyro | object_crop | 60+ % | 9 | 47 | 15.90 | 68.46 | 23.4 % | - | - | - | - |
