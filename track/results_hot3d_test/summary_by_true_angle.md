# E0: rotation error by true turn since frame 0

Stock VGGT-1B (no training), bf16, 50 frames, on the frozen HOT3D test split (split.json). 73 tracks from 14 recordings. Frames 1-49 of each track (frame 0 is the anchor). Brackets: 95 % interval from resampling whole recordings (2000 resamples). Method: see _scripts/score_test.py docstring.

## Binned per frame by the true rotation since frame 0 (camera frame)

| input mode | true turn | tracks | frames | recordings | VGGT median (deg) | VGGT > 30 deg (%) | no-rotation median (deg) | no-rotation > 30 deg (%) | ratio of medians |
|---|---|---|---|---|---|---|---|---|---|
| raw frames | < 15 deg | 63 | 546 | 14 | 4.3 [1.3, 5.9] | 1.5 [0.0, 3.8] | 6.4 [5.7, 7.2] | 0.0 [0.0, 0.0] | 0.67 [0.21, 0.87] |
| raw frames | 15-45 deg | 72 | 931 | 14 | 28.6 [22.2, 30.8] | 45.6 [36.6, 53.4] | 29.9 [27.5, 32.0] | 49.5 [39.7, 58.1] | 0.96 [0.79, 1.01] |
| raw frames | 45-90 deg | 70 | 910 | 14 | 66.1 [59.4, 74.8] | 95.5 [89.6, 99.1] | 62.2 [58.8, 64.9] | 100.0 [100.0, 100.0] | 1.06 [0.97, 1.19] |
| raw frames | > 90 deg | 54 | 1190 | 14 | 135.1 [127.9, 145.8] | 100.0 [100.0, 100.0] | 130.9 [121.5, 143.0] | 100.0 [100.0, 100.0] | 1.03 [1.00, 1.07] |
| object only (white fill) | < 15 deg | 63 | 546 | 14 | 5.7 [4.9, 6.7] | 2.2 [0.3, 5.0] | 6.4 [5.6, 7.2] | 0.0 [0.0, 0.0] | 0.90 [0.79, 1.00] |
| object only (white fill) | 15-45 deg | 72 | 931 | 14 | 20.9 [16.1, 26.8] | 34.8 [27.3, 44.6] | 29.9 [27.5, 32.1] | 49.5 [39.8, 57.8] | 0.70 [0.56, 0.91] |
| object only (white fill) | 45-90 deg | 70 | 910 | 14 | 55.8 [44.2, 71.0] | 78.4 [71.0, 86.1] | 62.2 [58.9, 64.9] | 100.0 [100.0, 100.0] | 0.90 [0.74, 1.14] |
| object only (white fill) | > 90 deg | 54 | 1190 | 14 | 104.9 [91.5, 115.8] | 94.6 [91.5, 97.2] | 130.9 [121.8, 143.2] | 100.0 [100.0, 100.0] | 0.80 [0.72, 0.87] |
| object, re-aimed crop | < 15 deg | 63 | 546 | 14 | 4.7 [3.6, 5.8] | 2.6 [0.5, 5.4] | 6.4 [5.7, 7.2] | 0.0 [0.0, 0.0] | 0.73 [0.59, 0.85] |
| object, re-aimed crop | 15-45 deg | 72 | 931 | 14 | 16.3 [13.2, 21.4] | 27.0 [16.8, 39.5] | 29.9 [27.5, 32.1] | 49.5 [40.3, 58.4] | 0.55 [0.43, 0.73] |
| object, re-aimed crop | 45-90 deg | 70 | 910 | 14 | 46.4 [30.5, 66.0] | 65.8 [50.8, 78.6] | 62.2 [58.8, 65.2] | 100.0 [100.0, 100.0] | 0.75 [0.52, 1.05] |
| object, re-aimed crop | > 90 deg | 54 | 1190 | 14 | 103.8 [82.8, 117.4] | 86.6 [80.2, 92.3] | 130.9 [121.8, 142.8] | 100.0 [100.0, 100.0] | 0.79 [0.62, 0.93] |
