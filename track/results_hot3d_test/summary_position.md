# E0: position error (scale fitted per track)

Stock VGGT-1B (no training), bf16, 50 frames, on the frozen HOT3D test split (split.json). 102 tracks from 18 recordings. Frames 1-49 of each track (frame 0 is the anchor). Brackets: 95 % interval from resampling whole recordings (2000 resamples). Method: see _scripts/score_test.py docstring.

Object centre's translation since frame 0 in the camera frame. VGGT's relative transform moves the frame-0 centre to p_hat_k = R_hat_k p_0 + s t_hat_k, with one scale s per track and mode fitted by least squares over frames 1-49 against the truth (track/score.py position_errors, unchanged); error = |p_hat_k - p_k|. Share = error / the track's true path length (sum of frame-to-frame centre moves in the camera frame over all 50 frames). No-motion baseline: p_hat_k = p_0. The scale uses ground truth, so this is the best one scale can do.

## All test tracks

| input mode | tracks | frames | VGGT median (cm) | VGGT median / path length | no-motion median (cm) | no-motion median / path length |
|---|---|---|---|---|---|---|
| raw frames | 102 | 4998 | 12.14 [10.13, 14.92] | 0.138 [0.120, 0.161] | 13.16 [10.46, 15.99] | 0.156 [0.140, 0.170] |
| object only (white fill) | 102 | 4998 | 17.83 [15.32, 20.08] | 0.196 [0.160, 0.247] | 13.16 [10.27, 15.96] | 0.156 [0.140, 0.172] |
| object, re-aimed crop | 102 | 4998 | 19.70 [16.83, 23.43] | 0.214 [0.165, 0.286] | 13.16 [10.24, 15.99] | 0.156 [0.140, 0.171] |

## By hidden share

| input mode | hidden share | tracks | frames | VGGT median (cm) | VGGT median / path length | no-motion median (cm) | no-motion median / path length |
|---|---|---|---|---|---|---|---|
| raw frames | 0-10 % | 100 | 3704 | 11.90 [10.16, 14.23] | 0.145 [0.127, 0.167] | 13.58 [9.83, 17.22] | 0.161 [0.148, 0.180] |
| raw frames | 10-30 % | 81 | 920 | 12.13 [7.57, 16.58] | 0.120 [0.089, 0.156] | 12.19 [8.49, 15.26] | 0.140 [0.095, 0.175] |
| raw frames | 30-50 % | 39 | 328 | 14.90 [7.63, 19.36] | 0.124 [0.080, 0.194] | 12.28 [8.38, 16.90] | 0.122 [0.075, 0.185] |
| raw frames | > 50 % | 9 | 46 | 8.80 [4.71, 48.46] | 0.099 [0.060, 0.311] | 11.42 [4.99, 51.38] | 0.152 [0.065, 0.337] |
| object only (white fill) | 0-10 % | 100 | 3704 | 18.19 [15.91, 20.36] | 0.204 [0.170, 0.260] | 13.58 [9.70, 17.39] | 0.161 [0.148, 0.180] |
| object only (white fill) | 10-30 % | 81 | 920 | 17.24 [13.07, 20.84] | 0.184 [0.135, 0.230] | 12.19 [8.43, 15.19] | 0.140 [0.095, 0.175] |
| object only (white fill) | 30-50 % | 39 | 328 | 14.41 [10.01, 21.46] | 0.123 [0.096, 0.228] | 12.28 [8.30, 17.03] | 0.122 [0.075, 0.186] |
| object only (white fill) | > 50 % | 9 | 46 | 21.62 [18.16, 44.61] | 0.246 [0.122, 0.371] | 11.42 [5.48, 51.38] | 0.152 [0.068, 0.337] |
| object, re-aimed crop | 0-10 % | 100 | 3704 | 20.08 [17.10, 24.19] | 0.238 [0.182, 0.299] | 13.58 [9.89, 17.36] | 0.161 [0.147, 0.180] |
| object, re-aimed crop | 10-30 % | 81 | 920 | 17.70 [12.73, 22.03] | 0.180 [0.131, 0.264] | 12.19 [8.33, 15.24] | 0.140 [0.094, 0.174] |
| object, re-aimed crop | 30-50 % | 39 | 328 | 17.39 [9.09, 23.74] | 0.131 [0.108, 0.226] | 12.28 [8.21, 17.12] | 0.122 [0.075, 0.186] |
| object, re-aimed crop | > 50 % | 9 | 46 | 27.42 [24.18, 43.64] | 0.244 [0.172, 0.433] | 11.42 [5.49, 51.38] | 0.152 [0.065, 0.337] |

## By true turn

| input mode | true turn | tracks | frames | VGGT median (cm) | VGGT median / path length | no-motion median (cm) | no-motion median / path length |
|---|---|---|---|---|---|---|---|
| raw frames | < 15 deg | 89 | 815 | 2.64 [2.23, 4.53] | 0.037 [0.027, 0.056] | 3.74 [2.56, 6.04] | 0.044 [0.030, 0.061] |
| raw frames | 15-45 deg | 101 | 1389 | 10.88 [7.95, 15.75] | 0.122 [0.084, 0.154] | 14.06 [9.75, 18.12] | 0.150 [0.125, 0.176] |
| raw frames | 45-90 deg | 99 | 1248 | 17.15 [14.16, 20.26] | 0.179 [0.150, 0.219] | 18.24 [14.24, 22.46] | 0.182 [0.160, 0.226] |
| raw frames | > 90 deg | 71 | 1546 | 15.62 [12.52, 20.09] | 0.201 [0.160, 0.286] | 16.03 [11.79, 20.95] | 0.216 [0.185, 0.265] |
| object only (white fill) | < 15 deg | 89 | 815 | 3.91 [2.99, 4.88] | 0.044 [0.035, 0.052] | 3.74 [2.54, 6.03] | 0.044 [0.031, 0.061] |
| object only (white fill) | 15-45 deg | 101 | 1389 | 15.98 [14.01, 18.27] | 0.154 [0.134, 0.201] | 14.06 [9.83, 18.08] | 0.150 [0.128, 0.179] |
| object only (white fill) | 45-90 deg | 99 | 1248 | 22.67 [19.32, 28.31] | 0.244 [0.193, 0.327] | 18.24 [14.32, 22.56] | 0.182 [0.159, 0.228] |
| object only (white fill) | > 90 deg | 71 | 1546 | 22.33 [20.20, 24.89] | 0.317 [0.256, 0.386] | 16.03 [11.63, 21.03] | 0.216 [0.184, 0.265] |
| object, re-aimed crop | < 15 deg | 89 | 815 | 3.68 [2.31, 4.84] | 0.040 [0.024, 0.049] | 3.74 [2.54, 6.03] | 0.044 [0.031, 0.061] |
| object, re-aimed crop | 15-45 deg | 101 | 1389 | 16.52 [13.99, 19.38] | 0.154 [0.134, 0.191] | 14.06 [9.82, 18.20] | 0.150 [0.125, 0.175] |
| object, re-aimed crop | 45-90 deg | 99 | 1248 | 25.94 [19.08, 29.67] | 0.274 [0.197, 0.330] | 18.24 [14.39, 22.52] | 0.182 [0.160, 0.227] |
| object, re-aimed crop | > 90 deg | 71 | 1546 | 27.10 [23.62, 31.23] | 0.374 [0.302, 0.461] | 16.03 [11.69, 20.91] | 0.216 [0.184, 0.264] |
