# E0: position error (scale fitted per track)

Stock VGGT-1B (no training), bf16, 50 frames, on the frozen HOT3D test split (split.json). 73 tracks from 14 recordings. Frames 1-49 of each track (frame 0 is the anchor). Brackets: 95 % interval from resampling whole recordings (2000 resamples). Method: see _scripts/score_test.py docstring.

Object centre's translation since frame 0 in the camera frame. VGGT's relative transform moves the frame-0 centre to p_hat_k = R_hat_k p_0 + s t_hat_k, with one scale s per track and mode fitted by least squares over frames 1-49 against the truth (track/score.py position_errors, unchanged); error = |p_hat_k - p_k|. Share = error / the track's true path length (sum of frame-to-frame centre moves in the camera frame over all 50 frames). No-motion baseline: p_hat_k = p_0. The scale uses ground truth, so this is the best one scale can do.

## All test tracks

| input mode | tracks | frames | VGGT median (cm) | VGGT median / path length | no-motion median (cm) | no-motion median / path length |
|---|---|---|---|---|---|---|
| raw frames | 73 | 3577 | 12.52 [9.85, 15.35] | 0.136 [0.113, 0.163] | 12.26 [9.22, 15.22] | 0.147 [0.132, 0.167] |
| object only (white fill) | 73 | 3577 | 18.91 [16.55, 21.40] | 0.218 [0.174, 0.285] | 12.26 [9.17, 15.10] | 0.147 [0.129, 0.168] |
| object, re-aimed crop | 73 | 3577 | 20.72 [17.56, 24.18] | 0.225 [0.177, 0.310] | 12.26 [9.25, 15.11] | 0.147 [0.131, 0.168] |

## By hidden share

| input mode | hidden share | tracks | frames | VGGT median (cm) | VGGT median / path length | no-motion median (cm) | no-motion median / path length |
|---|---|---|---|---|---|---|---|
| raw frames | 0-10 % | 71 | 2625 | 11.41 [9.67, 14.38] | 0.141 [0.123, 0.165] | 11.80 [8.75, 15.93] | 0.152 [0.139, 0.169] |
| raw frames | 10-30 % | 62 | 665 | 13.85 [8.49, 18.99] | 0.125 [0.088, 0.188] | 12.58 [7.78, 17.26] | 0.140 [0.094, 0.190] |
| raw frames | 30-50 % | 29 | 246 | 15.38 [7.44, 20.22] | 0.129 [0.082, 0.200] | 13.27 [7.06, 17.39] | 0.124 [0.074, 0.202] |
| raw frames | > 50 % | 7 | 41 | 9.34 [5.23, 48.61] | 0.097 [0.060, 0.311] | 25.02 [6.00, 51.67] | 0.161 [0.074, 0.338] |
| object only (white fill) | 0-10 % | 71 | 2625 | 19.64 [17.07, 22.48] | 0.235 [0.187, 0.307] | 11.80 [8.87, 15.80] | 0.152 [0.139, 0.171] |
| object only (white fill) | 10-30 % | 62 | 665 | 17.84 [15.04, 20.41] | 0.190 [0.155, 0.229] | 12.58 [7.60, 17.26] | 0.140 [0.091, 0.190] |
| object only (white fill) | 30-50 % | 29 | 246 | 14.21 [9.04, 20.90] | 0.123 [0.106, 0.233] | 13.27 [7.77, 18.32] | 0.124 [0.074, 0.204] |
| object only (white fill) | > 50 % | 7 | 41 | 21.67 [18.41, 48.72] | 0.245 [0.122, 0.374] | 25.02 [6.00, 51.67] | 0.161 [0.074, 0.338] |
| object, re-aimed crop | 0-10 % | 71 | 2625 | 21.10 [17.41, 24.92] | 0.252 [0.192, 0.326] | 11.80 [8.72, 15.75] | 0.152 [0.139, 0.169] |
| object, re-aimed crop | 10-30 % | 62 | 665 | 19.36 [16.56, 23.66] | 0.188 [0.163, 0.290] | 12.58 [7.70, 17.27] | 0.140 [0.094, 0.191] |
| object, re-aimed crop | 30-50 % | 29 | 246 | 15.11 [8.07, 23.79] | 0.127 [0.101, 0.224] | 13.27 [7.11, 17.39] | 0.124 [0.074, 0.200] |
| object, re-aimed crop | > 50 % | 7 | 41 | 27.49 [24.91, 43.75] | 0.244 [0.172, 0.440] | 25.02 [6.00, 51.67] | 0.161 [0.074, 0.338] |

## By true turn

| input mode | true turn | tracks | frames | VGGT median (cm) | VGGT median / path length | no-motion median (cm) | no-motion median / path length |
|---|---|---|---|---|---|---|---|
| raw frames | < 15 deg | 63 | 546 | 2.62 [2.19, 4.67] | 0.034 [0.027, 0.052] | 3.66 [2.91, 5.74] | 0.044 [0.033, 0.064] |
| raw frames | 15-45 deg | 72 | 931 | 10.90 [7.51, 16.59] | 0.116 [0.073, 0.153] | 12.29 [8.78, 16.08] | 0.136 [0.113, 0.163] |
| raw frames | 45-90 deg | 70 | 910 | 17.56 [14.11, 22.65] | 0.179 [0.141, 0.261] | 18.52 [12.94, 24.59] | 0.185 [0.140, 0.252] |
| raw frames | > 90 deg | 54 | 1190 | 15.28 [12.51, 19.96] | 0.185 [0.151, 0.276] | 15.40 [9.69, 20.65] | 0.203 [0.175, 0.251] |
| object only (white fill) | < 15 deg | 63 | 546 | 4.08 [3.35, 5.43] | 0.050 [0.039, 0.064] | 3.66 [2.89, 5.92] | 0.044 [0.033, 0.064] |
| object only (white fill) | 15-45 deg | 72 | 931 | 16.30 [14.15, 19.87] | 0.178 [0.141, 0.238] | 12.29 [8.77, 16.00] | 0.136 [0.111, 0.163] |
| object only (white fill) | 45-90 deg | 70 | 910 | 23.61 [19.97, 30.90] | 0.258 [0.191, 0.367] | 18.52 [12.96, 24.59] | 0.185 [0.139, 0.252] |
| object only (white fill) | > 90 deg | 54 | 1190 | 23.10 [21.14, 26.69] | 0.336 [0.258, 0.423] | 15.40 [9.66, 20.63] | 0.203 [0.173, 0.251] |
| object, re-aimed crop | < 15 deg | 63 | 546 | 3.69 [2.60, 4.69] | 0.043 [0.028, 0.063] | 3.66 [2.90, 5.92] | 0.044 [0.033, 0.068] |
| object, re-aimed crop | 15-45 deg | 72 | 931 | 16.54 [12.96, 20.83] | 0.163 [0.135, 0.228] | 12.29 [8.79, 16.00] | 0.136 [0.113, 0.163] |
| object, re-aimed crop | 45-90 deg | 70 | 910 | 26.27 [19.08, 31.98] | 0.275 [0.190, 0.358] | 18.52 [13.24, 24.54] | 0.185 [0.139, 0.256] |
| object, re-aimed crop | > 90 deg | 54 | 1190 | 26.61 [22.43, 30.42] | 0.359 [0.286, 0.468] | 15.40 [9.72, 20.71] | 0.203 [0.174, 0.254] |
