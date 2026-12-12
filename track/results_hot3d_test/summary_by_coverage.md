# E0: rotation error by how much of the object is hidden

Stock VGGT-1B (no training), bf16, 50 frames, on the frozen HOT3D test split (split.json). 73 tracks from 14 recordings. Frames 1-49 of each track (frame 0 is the anchor). Brackets: 95 % interval from resampling whole recordings (2000 resamples). Method: see _scripts/score_test.py docstring. Hidden share = 1 - visibilities_modeled (hands, other objects and the fisheye vignette; not arms).

## Binned per frame by hidden share

| input mode | hidden share | tracks | frames | recordings | VGGT median (deg) | VGGT > 30 deg (%) | no-rotation median (deg) | no-rotation > 30 deg (%) | ratio of medians |
|---|---|---|---|---|---|---|---|---|---|
| raw frames | 0-10 % | 71 | 2625 | 14 | 65.1 [52.1, 80.4] | 70.9 [64.8, 77.2] | 62.4 [50.4, 76.2] | 73.0 [67.4, 78.9] | 1.04 [0.96, 1.15] |
| raw frames | 10-30 % | 62 | 665 | 14 | 49.0 [45.2, 62.3] | 67.8 [60.1, 76.0] | 49.3 [40.4, 61.2] | 69.0 [59.4, 79.6] | 0.99 [0.89, 1.18] |
| raw frames | 30-50 % | 29 | 246 | 12 | 44.8 [15.6, 102.6] | 58.1 [36.3, 75.0] | 39.5 [20.9, 101.2] | 61.4 [37.9, 79.1] | 1.13 [0.67, 1.25] |
| raw frames | > 50 % | 7 | 41 | 4 | 72.6 [64.1, 145.9] | 87.8 [70.6, 100.0] | 66.4 [46.4, 152.8] | 85.4 [70.0, 100.0] | 1.09 [0.95, 1.41] |
| object only (white fill) | 0-10 % | 71 | 2625 | 14 | 45.7 [38.3, 57.9] | 62.3 [56.9, 68.4] | 62.4 [50.7, 75.7] | 73.0 [67.6, 78.6] | 0.73 [0.66, 0.84] |
| object only (white fill) | 10-30 % | 62 | 665 | 14 | 37.3 [27.2, 65.4] | 56.5 [46.9, 71.1] | 49.3 [40.4, 60.2] | 69.0 [59.7, 79.0] | 0.76 [0.62, 1.21] |
| object only (white fill) | 30-50 % | 29 | 246 | 12 | 31.4 [11.9, 84.6] | 50.4 [33.8, 78.0] | 39.5 [24.2, 101.2] | 61.4 [39.2, 79.1] | 0.79 [0.47, 1.33] |
| object only (white fill) | > 50 % | 7 | 41 | 4 | 99.7 [79.4, 122.0] | 95.1 [88.2, 100.0] | 66.4 [46.4, 152.8] | 85.4 [70.0, 100.0] | 1.50 [0.55, 2.24] |
| object, re-aimed crop | 0-10 % | 71 | 2625 | 14 | 35.0 [25.7, 56.3] | 54.5 [44.8, 64.0] | 62.4 [50.5, 76.4] | 73.0 [67.3, 78.7] | 0.56 [0.42, 0.84] |
| object, re-aimed crop | 10-30 % | 62 | 665 | 14 | 31.2 [20.4, 54.3] | 50.8 [40.3, 66.9] | 49.3 [40.4, 61.2] | 69.0 [59.5, 79.7] | 0.63 [0.46, 1.05] |
| object, re-aimed crop | 30-50 % | 29 | 246 | 12 | 18.6 [11.9, 47.8] | 34.6 [19.5, 59.9] | 39.5 [23.2, 101.6] | 61.4 [37.3, 80.2] | 0.47 [0.34, 0.89] |
| object, re-aimed crop | > 50 % | 7 | 41 | 4 | 86.1 [70.7, 129.8] | 100.0 [100.0, 100.0] | 66.4 [46.4, 152.8] | 85.4 [70.0, 100.0] | 1.30 [0.70, 1.82] |
