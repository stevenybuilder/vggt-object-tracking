# G0: error by the true turn since frame 0 (relative to the camera), frames 1..49

HOT3D columns: VGGT on HOT3D (83 tracks, same mode, from track/results_hot3d/scores_per_frame.jsonl; matches summary_by_true_angle.md). Factor = sim median / HOT3D median (pass band for arm E object mode: 0.5-2).

| arm | input mode | true turn | clips | frames | median error (deg) | frames > 30 deg | HOT3D median (deg) | HOT3D frames > 30 deg | factor sim / HOT3D |
|---|---|---|---|---|---|---|---|---|---|
| A control (current sim) | object | <15 deg | 30 | 210 | 0.8 | 0.0 % | 7.3 | 12.2 % | 0.11 |
| A control (current sim) | object | 15-45 deg | 30 | 180 | 1.2 | 0.0 % | 21.8 | 36.8 % | 0.06 |
| A control (current sim) | object | 45-90 deg | 30 | 570 | 2.9 | 0.0 % | 55.5 | 79.0 % | 0.05 |
| A control (current sim) | object | >90 deg | 30 | 510 | 6.5 | 0.0 % | 125.1 | 93.8 % | 0.05 |
| B + small object | object | <15 deg | 30 | 210 | 1.9 | 0.0 % | 7.3 | 12.2 % | 0.26 |
| B + small object | object | 15-45 deg | 30 | 180 | 4.1 | 1.1 % | 21.8 | 36.8 % | 0.19 |
| B + small object | object | 45-90 deg | 30 | 570 | 6.9 | 5.3 % | 55.5 | 79.0 % | 0.13 |
| B + small object | object | >90 deg | 30 | 510 | 15.5 | 9.2 % | 125.1 | 93.8 % | 0.12 |
| C + HOT3D turns | object | <15 deg | 29 | 333 | 2.9 | 0.0 % | 7.3 | 12.2 % | 0.39 |
| C + HOT3D turns | object | 15-45 deg | 29 | 577 | 8.8 | 9.2 % | 21.8 | 36.8 % | 0.40 |
| C + HOT3D turns | object | 45-90 deg | 25 | 375 | 11.9 | 34.7 % | 55.5 | 79.0 % | 0.22 |
| C + HOT3D turns | object | >90 deg | 9 | 185 | 114.9 | 93.5 % | 125.1 | 93.8 % | 0.92 |
| D + moving head camera | object | <15 deg | 29 | 333 | 5.2 | 7.8 % | 7.3 | 12.2 % | 0.71 |
| D + moving head camera | object | 15-45 deg | 29 | 577 | 18.8 | 31.0 % | 21.8 | 36.8 % | 0.86 |
| D + moving head camera | object | 45-90 deg | 25 | 375 | 48.8 | 69.1 % | 55.5 | 79.0 % | 0.88 |
| D + moving head camera | object | >90 deg | 9 | 185 | 107.4 | 85.9 % | 125.1 | 93.8 % | 0.86 |
| E + real background | object | <15 deg | 29 | 333 | 5.2 | 7.5 % | 7.3 | 12.2 % | 0.71 |
| E + real background | object | 15-45 deg | 29 | 577 | 18.0 | 30.0 % | 21.8 | 36.8 % | 0.82 |
| E + real background | object | 45-90 deg | 25 | 375 | 48.0 | 69.9 % | 55.5 | 79.0 % | 0.86 |
| E + real background | object | >90 deg | 9 | 185 | 97.6 | 85.9 % | 125.1 | 93.8 % | 0.78 |
| A control (current sim) | object_crop | <15 deg | 30 | 210 | 1.8 | 0.0 % | 6.3 | 14.7 % | 0.29 |
| A control (current sim) | object_crop | 15-45 deg | 30 | 180 | 2.3 | 0.0 % | 20.4 | 37.7 % | 0.11 |
| A control (current sim) | object_crop | 45-90 deg | 30 | 570 | 5.3 | 0.0 % | 41.9 | 66.1 % | 0.13 |
| A control (current sim) | object_crop | >90 deg | 30 | 510 | 8.1 | 0.0 % | 118.3 | 94.2 % | 0.07 |
| B + small object | object_crop | <15 deg | 30 | 210 | 1.8 | 0.0 % | 6.3 | 14.7 % | 0.29 |
| B + small object | object_crop | 15-45 deg | 30 | 180 | 2.7 | 0.6 % | 20.4 | 37.7 % | 0.13 |
| B + small object | object_crop | 45-90 deg | 30 | 570 | 5.5 | 5.3 % | 41.9 | 66.1 % | 0.13 |
| B + small object | object_crop | >90 deg | 30 | 510 | 8.9 | 6.3 % | 118.3 | 94.2 % | 0.07 |
| C + HOT3D turns | object_crop | <15 deg | 29 | 333 | 1.9 | 0.0 % | 6.3 | 14.7 % | 0.30 |
| C + HOT3D turns | object_crop | 15-45 deg | 29 | 577 | 3.3 | 0.3 % | 20.4 | 37.7 % | 0.16 |
| C + HOT3D turns | object_crop | 45-90 deg | 25 | 375 | 7.7 | 16.3 % | 41.9 | 66.1 % | 0.18 |
| C + HOT3D turns | object_crop | >90 deg | 9 | 185 | 114.0 | 84.3 % | 118.3 | 94.2 % | 0.96 |
| D + moving head camera | object_crop | <15 deg | 29 | 333 | 3.2 | 3.9 % | 6.3 | 14.7 % | 0.51 |
| D + moving head camera | object_crop | 15-45 deg | 29 | 577 | 7.9 | 16.6 % | 20.4 | 37.7 % | 0.39 |
| D + moving head camera | object_crop | 45-90 deg | 25 | 375 | 31.9 | 50.7 % | 41.9 | 66.1 % | 0.76 |
| D + moving head camera | object_crop | >90 deg | 9 | 185 | 47.1 | 73.0 % | 118.3 | 94.2 % | 0.40 |
| E + real background | object_crop | <15 deg | 29 | 333 | 3.0 | 2.7 % | 6.3 | 14.7 % | 0.48 |
| E + real background | object_crop | 15-45 deg | 29 | 577 | 7.8 | 15.6 % | 20.4 | 37.7 % | 0.38 |
| E + real background | object_crop | 45-90 deg | 25 | 375 | 25.7 | 48.0 % | 41.9 | 66.1 % | 0.61 |
| E + real background | object_crop | >90 deg | 9 | 185 | 54.2 | 61.1 % | 118.3 | 94.2 % | 0.46 |
