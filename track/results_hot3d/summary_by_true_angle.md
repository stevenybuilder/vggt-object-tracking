# Errors by the true rotation since frame 0 (relative to the camera), frames 1..N-1

| source | input mode | true rotation since frame 0 | tracks | frames | rotation median (deg) | rotation p90 (deg) | frames > 30 deg |
|---|---|---|---|---|---|---|---|
| camera only (VGGT) | raw | 0-15 deg | 78 | 901 | 1.52 | 22.70 | 7.5 % |
| camera only (VGGT) | raw | 15-45 deg | 82 | 1584 | 26.36 | 60.42 | 43.1 % |
| camera only (VGGT) | raw | 45-90 deg | 70 | 1052 | 70.50 | 102.09 | 94.5 % |
| camera only (VGGT) | raw | 90-180 deg | 31 | 530 | 120.63 | 164.50 | 100.0 % |
| camera only (VGGT) | object | 0-15 deg | 78 | 901 | 7.34 | 34.48 | 12.2 % |
| camera only (VGGT) | object | 15-45 deg | 82 | 1584 | 21.77 | 68.47 | 36.8 % |
| camera only (VGGT) | object | 45-90 deg | 70 | 1052 | 55.49 | 145.22 | 79.0 % |
| camera only (VGGT) | object | 90-180 deg | 31 | 530 | 125.07 | 168.20 | 93.8 % |
| camera only (VGGT) | object_crop | 0-15 deg | 78 | 901 | 6.28 | 40.31 | 14.7 % |
| camera only (VGGT) | object_crop | 15-45 deg | 82 | 1584 | 20.43 | 76.91 | 37.7 % |
| camera only (VGGT) | object_crop | 45-90 deg | 70 | 1052 | 41.95 | 126.10 | 66.1 % |
| camera only (VGGT) | object_crop | 90-180 deg | 31 | 530 | 118.27 | 168.39 | 94.2 % |
| gyro only, object gyro | object | 0-15 deg | 78 | 901 | 4.75 | 18.77 | 1.1 % |
| gyro only, object gyro | object | 15-45 deg | 82 | 1584 | 16.79 | 42.49 | 21.5 % |
| gyro only, object gyro | object | 45-90 deg | 70 | 1052 | 42.36 | 109.85 | 55.2 % |
| gyro only, object gyro | object | 90-180 deg | 31 | 530 | 71.67 | 164.97 | 78.5 % |
| gyro only, object gyro | object_crop | 0-15 deg | 78 | 901 | 3.94 | 11.25 | 0.0 % |
| gyro only, object gyro | object_crop | 15-45 deg | 82 | 1584 | 11.79 | 34.58 | 14.6 % |
| gyro only, object gyro | object_crop | 45-90 deg | 70 | 1052 | 26.06 | 86.37 | 47.0 % |
| gyro only, object gyro | object_crop | 90-180 deg | 31 | 530 | 70.36 | 152.04 | 80.9 % |
| gyro only, object gyro, TRUE mount from gt (reference, no camera) | object | 0-15 deg | 78 | 901 | 1.83 | 6.72 | 0.0 % |
| gyro only, object gyro, TRUE mount from gt (reference, no camera) | object | 15-45 deg | 82 | 1584 | 2.68 | 11.44 | 0.0 % |
| gyro only, object gyro, TRUE mount from gt (reference, no camera) | object | 45-90 deg | 70 | 1052 | 3.23 | 10.94 | 0.0 % |
| gyro only, object gyro, TRUE mount from gt (reference, no camera) | object | 90-180 deg | 31 | 530 | 2.33 | 10.95 | 0.0 % |
| fused, object gyro | object | 0-15 deg | 78 | 901 | 5.69 | 23.39 | 6.5 % |
| fused, object gyro | object | 15-45 deg | 82 | 1584 | 16.52 | 43.51 | 24.1 % |
| fused, object gyro | object | 45-90 deg | 70 | 1052 | 38.56 | 105.81 | 59.0 % |
| fused, object gyro | object | 90-180 deg | 31 | 530 | 68.33 | 158.53 | 82.1 % |
| fused, object gyro | object_crop | 0-15 deg | 78 | 901 | 4.01 | 13.39 | 4.1 % |
| fused, object gyro | object_crop | 15-45 deg | 82 | 1584 | 13.27 | 39.27 | 18.5 % |
| fused, object gyro | object_crop | 45-90 deg | 70 | 1052 | 27.46 | 84.50 | 47.2 % |
| fused, object gyro | object_crop | 90-180 deg | 31 | 530 | 67.07 | 134.12 | 82.3 % |
| gyro only, wrist gyro | object | 0-15 deg | 56 | 553 | 15.90 | 56.60 | 27.1 % |
| gyro only, wrist gyro | object | 15-45 deg | 58 | 1146 | 31.41 | 66.80 | 52.8 % |
| gyro only, wrist gyro | object | 45-90 deg | 52 | 823 | 71.45 | 113.49 | 89.6 % |
| gyro only, wrist gyro | object | 90-180 deg | 22 | 369 | 129.46 | 164.38 | 100.0 % |
| gyro only, wrist gyro | object_crop | 0-15 deg | 56 | 553 | 15.12 | 47.33 | 23.9 % |
| gyro only, wrist gyro | object_crop | 15-45 deg | 58 | 1146 | 26.18 | 58.63 | 43.9 % |
| gyro only, wrist gyro | object_crop | 45-90 deg | 52 | 823 | 52.91 | 108.31 | 75.3 % |
| gyro only, wrist gyro | object_crop | 90-180 deg | 22 | 369 | 131.23 | 163.70 | 100.0 % |
| fused, wrist gyro | object | 0-15 deg | 56 | 553 | 8.47 | 36.34 | 13.0 % |
| fused, wrist gyro | object | 15-45 deg | 58 | 1146 | 21.90 | 51.65 | 34.6 % |
| fused, wrist gyro | object | 45-90 deg | 52 | 823 | 50.17 | 117.09 | 78.0 % |
| fused, wrist gyro | object | 90-180 deg | 22 | 369 | 133.74 | 167.78 | 98.4 % |
| fused, wrist gyro | object_crop | 0-15 deg | 56 | 553 | 8.41 | 41.46 | 17.9 % |
| fused, wrist gyro | object_crop | 15-45 deg | 58 | 1146 | 21.41 | 59.13 | 36.5 % |
| fused, wrist gyro | object_crop | 45-90 deg | 52 | 823 | 40.70 | 114.64 | 65.1 % |
| fused, wrist gyro | object_crop | 90-180 deg | 22 | 369 | 138.17 | 170.24 | 98.9 % |
