# E0: stock VGGT on the HOT3D test split - rotation error

Stock VGGT-1B (no training), bf16, 50 frames, on the frozen HOT3D test split (split.json). 73 tracks from 14 recordings. PARTIAL: the frozen split has 102 eligible tracks from 19 recordings; 29 tracks from 5 recordings were not retrieved before the GPU session stopped answering and will be added. Frames 1-49 of each track (frame 0 is the anchor). Brackets: 95 % interval from resampling whole recordings (2000 resamples). Method: see _scripts/score_test.py docstring.

## All test tracks

| input mode | tracks | frames | recordings | VGGT median (deg) | VGGT > 30 deg (%) | no-rotation median (deg) | no-rotation > 30 deg (%) | ratio of medians |
|---|---|---|---|---|---|---|---|---|
| raw frames | 73 | 3577 | 14 | 58.6 [48.8, 75.6] | 69.7 [64.4, 75.9] | 56.1 [46.4, 70.1] | 71.6 [66.2, 77.7] | 1.05 [0.96, 1.17] |
| object only (white fill) | 73 | 3577 | 14 | 44.4 [34.5, 57.5] | 60.8 [54.4, 67.5] | 56.1 [46.5, 69.9] | 71.6 [65.9, 77.7] | 0.79 [0.71, 0.89] |
| object, re-aimed crop | 73 | 3577 | 14 | 33.6 [23.9, 53.2] | 52.9 [43.3, 63.4] | 56.1 [46.4, 70.3] | 71.6 [65.9, 78.0] | 0.60 [0.48, 0.83] |

## By participant

| input mode | participant | tracks | frames | recordings | VGGT median (deg) | VGGT > 30 deg (%) | no-rotation median (deg) | no-rotation > 30 deg (%) | ratio of medians |
|---|---|---|---|---|---|---|---|---|---|
| raw frames | P0009 | 9 | 441 | 1 | 43.1 [43.1, 43.1] | 66.0 [66.0, 66.0] | 38.0 [38.0, 38.0] | 70.7 [70.7, 70.7] | 1.14 [1.14, 1.14] |
| raw frames | P0010 | 18 | 882 | 4 | 62.0 [40.3, 72.0] | 75.1 [54.9, 83.5] | 66.5 [57.3, 77.5] | 78.5 [71.4, 84.8] | 0.93 [0.69, 1.00] |
| raw frames | P0011 | 19 | 931 | 4 | 48.7 [36.3, 73.1] | 63.4 [57.9, 73.5] | 44.8 [35.3, 51.4] | 64.7 [59.9, 72.8] | 1.09 [0.94, 1.42] |
| raw frames | P0012 | 27 | 1323 | 5 | 81.5 [64.0, 106.1] | 71.7 [63.4, 83.3] | 78.6 [54.1, 104.9] | 72.2 [61.9, 85.8] | 1.04 [0.92, 1.29] |
| object only (white fill) | P0009 | 9 | 441 | 1 | 25.2 [25.2, 25.2] | 42.2 [42.2, 42.2] | 38.0 [38.0, 38.0] | 70.7 [70.7, 70.7] | 0.66 [0.66, 0.66] |
| object only (white fill) | P0010 | 18 | 882 | 4 | 47.8 [34.9, 53.0] | 63.9 [56.7, 68.3] | 66.5 [57.3, 77.5] | 78.5 [71.4, 84.8] | 0.72 [0.58, 0.82] |
| object only (white fill) | P0011 | 19 | 931 | 4 | 40.5 [29.4, 56.5] | 57.6 [49.6, 72.8] | 44.8 [35.3, 51.4] | 64.7 [59.9, 72.8] | 0.90 [0.75, 1.11] |
| object only (white fill) | P0012 | 27 | 1323 | 5 | 65.2 [46.1, 94.7] | 67.2 [58.9, 76.3] | 78.6 [54.2, 104.9] | 72.2 [61.9, 85.4] | 0.83 [0.67, 1.02] |
| object, re-aimed crop | P0009 | 9 | 441 | 1 | 16.4 [16.4, 16.4] | 25.2 [25.2, 25.2] | 38.0 [38.0, 38.0] | 70.7 [70.7, 70.7] | 0.43 [0.43, 0.43] |
| object, re-aimed crop | P0010 | 18 | 882 | 4 | 63.2 [31.4, 79.1] | 67.3 [50.7, 81.4] | 66.5 [57.3, 77.5] | 78.5 [71.4, 84.8] | 0.95 [0.40, 1.25] |
| object, re-aimed crop | P0011 | 19 | 931 | 4 | 30.9 [21.7, 54.3] | 50.8 [39.3, 65.0] | 44.8 [35.3, 51.4] | 64.7 [59.9, 72.8] | 0.69 [0.57, 1.06] |
| object, re-aimed crop | P0012 | 27 | 1323 | 5 | 35.4 [26.7, 69.2] | 54.1 [46.1, 64.6] | 78.6 [54.1, 103.1] | 72.2 [61.5, 85.8] | 0.45 [0.38, 0.66] |
