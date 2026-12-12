# E0: rotation error by true turn since frame 0

Stock VGGT-1B (no training), bf16, 50 frames, on the frozen HOT3D test split (split.json). 102 tracks from 18 recordings. Frames 1-49 of each track (frame 0 is the anchor). Brackets: 95 % interval from resampling whole recordings (2000 resamples). Method: see _scripts/score_test.py docstring.

## Binned per frame by the true rotation since frame 0 (camera frame)

| input mode | true turn | tracks | frames | recordings | VGGT median (deg) | VGGT > 30 deg (%) | no-rotation median (deg) | no-rotation > 30 deg (%) | ratio of medians |
|---|---|---|---|---|---|---|---|---|---|
| raw frames | < 15 deg | 89 | 815 | 18 | 4.3 [2.2, 6.2] | 1.1 [0.1, 2.7] | 6.7 [5.2, 8.2] | 0.0 [0.0, 0.0] | 0.64 [0.37, 0.83] |
| raw frames | 15-45 deg | 101 | 1389 | 18 | 26.6 [21.6, 30.2] | 42.3 [33.3, 50.7] | 29.2 [26.9, 31.2] | 46.3 [38.6, 54.1] | 0.91 [0.77, 1.01] |
| raw frames | 45-90 deg | 99 | 1248 | 18 | 66.3 [60.1, 72.6] | 96.5 [92.1, 99.1] | 63.0 [59.4, 66.4] | 100.0 [100.0, 100.0] | 1.05 [0.97, 1.15] |
| raw frames | > 90 deg | 71 | 1546 | 18 | 133.3 [122.7, 141.7] | 100.0 [100.0, 100.0] | 129.1 [117.8, 141.1] | 100.0 [100.0, 100.0] | 1.03 [0.99, 1.08] |
| object only (white fill) | < 15 deg | 89 | 815 | 18 | 5.9 [4.1, 7.8] | 1.7 [0.4, 3.6] | 6.7 [5.2, 8.2] | 0.0 [0.0, 0.0] | 0.88 [0.76, 1.00] |
| object only (white fill) | 15-45 deg | 101 | 1389 | 18 | 19.8 [16.7, 23.0] | 32.5 [26.1, 39.6] | 29.2 [26.9, 31.2] | 46.3 [38.7, 53.8] | 0.68 [0.59, 0.79] |
| object only (white fill) | 45-90 deg | 99 | 1248 | 18 | 55.0 [43.1, 68.7] | 75.6 [69.1, 82.4] | 63.0 [59.3, 66.4] | 100.0 [100.0, 100.0] | 0.87 [0.72, 1.07] |
| object only (white fill) | > 90 deg | 71 | 1546 | 18 | 104.7 [90.7, 117.6] | 94.8 [91.9, 97.2] | 129.1 [118.7, 141.1] | 100.0 [100.0, 100.0] | 0.81 [0.73, 0.89] |
| object, re-aimed crop | < 15 deg | 89 | 815 | 18 | 4.2 [3.1, 5.3] | 4.0 [1.1, 7.2] | 6.7 [5.1, 8.2] | 0.0 [0.0, 0.0] | 0.63 [0.50, 0.78] |
| object, re-aimed crop | 15-45 deg | 101 | 1389 | 18 | 16.3 [12.2, 20.1] | 27.0 [18.2, 36.9] | 29.2 [27.0, 31.2] | 46.3 [38.6, 53.9] | 0.56 [0.43, 0.70] |
| object, re-aimed crop | 45-90 deg | 99 | 1248 | 18 | 46.6 [33.0, 62.5] | 66.8 [54.1, 77.4] | 63.0 [59.3, 66.4] | 100.0 [100.0, 100.0] | 0.74 [0.55, 0.98] |
| object, re-aimed crop | > 90 deg | 71 | 1546 | 18 | 105.6 [89.5, 116.6] | 89.5 [84.0, 94.3] | 129.1 [118.8, 140.8] | 100.0 [100.0, 100.0] | 0.82 [0.69, 0.93] |
