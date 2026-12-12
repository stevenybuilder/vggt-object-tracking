# E0: rotation error by how much of the object is hidden

Stock VGGT-1B (no training), bf16, 50 frames, on the frozen HOT3D test split (split.json). 102 tracks from 18 recordings. Frames 1-49 of each track (frame 0 is the anchor). Brackets: 95 % interval from resampling whole recordings (2000 resamples). Method: see _scripts/score_test.py docstring. Hidden share = 1 - visibilities_modeled (hands, other objects and the fisheye vignette; not arms).

## Binned per frame by hidden share

| input mode | hidden share | tracks | frames | recordings | VGGT median (deg) | VGGT > 30 deg (%) | no-rotation median (deg) | no-rotation > 30 deg (%) | ratio of medians |
|---|---|---|---|---|---|---|---|---|---|
| raw frames | 0-10 % | 100 | 3704 | 18 | 57.3 [46.3, 72.4] | 68.0 [60.3, 75.4] | 56.4 [45.9, 69.0] | 70.1 [63.9, 76.6] | 1.01 [0.94, 1.12] |
| raw frames | 10-30 % | 81 | 920 | 18 | 48.9 [37.8, 61.3] | 65.1 [55.2, 74.7] | 46.2 [35.6, 59.0] | 65.8 [55.2, 76.4] | 1.06 [0.94, 1.19] |
| raw frames | 30-50 % | 39 | 328 | 16 | 47.0 [26.4, 91.1] | 58.2 [41.3, 74.1] | 39.9 [25.9, 89.9] | 60.7 [42.3, 76.6] | 1.18 [0.85, 1.25] |
| raw frames | > 50 % | 9 | 46 | 6 | 72.1 [38.2, 141.4] | 84.8 [67.4, 100.0] | 65.8 [36.8, 143.5] | 82.6 [63.3, 95.6] | 1.10 [0.98, 1.41] |
| object only (white fill) | 0-10 % | 100 | 3704 | 18 | 40.7 [32.9, 50.2] | 58.4 [52.2, 64.9] | 56.4 [45.9, 69.5] | 70.1 [63.8, 76.6] | 0.72 [0.65, 0.81] |
| object only (white fill) | 10-30 % | 81 | 920 | 18 | 34.9 [25.7, 59.0] | 54.3 [44.8, 66.9] | 46.2 [35.7, 58.7] | 65.8 [55.2, 76.0] | 0.76 [0.63, 1.07] |
| object only (white fill) | 30-50 % | 39 | 328 | 16 | 32.2 [16.2, 81.2] | 52.1 [38.1, 72.3] | 39.9 [25.9, 88.3] | 60.7 [43.2, 75.6] | 0.81 [0.57, 1.30] |
| object only (white fill) | > 50 % | 9 | 46 | 6 | 91.4 [73.0, 116.4] | 89.1 [73.5, 98.0] | 65.8 [42.6, 143.5] | 82.6 [65.0, 95.7] | 1.39 [0.57, 2.26] |
| object, re-aimed crop | 0-10 % | 100 | 3704 | 18 | 34.2 [23.9, 52.7] | 53.4 [44.0, 62.9] | 56.4 [45.8, 69.5] | 70.1 [63.5, 76.3] | 0.61 [0.47, 0.84] |
| object, re-aimed crop | 10-30 % | 81 | 920 | 18 | 30.2 [19.2, 49.7] | 50.2 [40.2, 63.3] | 46.2 [35.8, 56.5] | 65.8 [55.4, 75.5] | 0.65 [0.48, 0.92] |
| object, re-aimed crop | 30-50 % | 39 | 328 | 16 | 23.5 [15.6, 42.8] | 42.7 [26.0, 63.3] | 39.9 [25.9, 89.9] | 60.7 [42.8, 76.6] | 0.59 [0.41, 1.15] |
| object, re-aimed crop | > 50 % | 9 | 46 | 6 | 84.2 [70.4, 123.5] | 95.7 [79.3, 100.0] | 65.8 [39.7, 143.5] | 82.6 [62.5, 95.3] | 1.28 [0.70, 1.99] |
