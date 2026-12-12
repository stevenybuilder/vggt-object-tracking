# G0 simulator gate: stock VGGT-1B, per-frame rotation error (frames 1..49), from scores_per_frame.jsonl

Error = geodesic angle between VGGT's rotation since frame 0 and the true one (camera frame), same code as the HOT3D scoring. No rotation = the error of predicting no rotation (= the true turn). Ratio = median error / no-rotation median. Missing frames (no prediction): 0.

| arm | input mode | clips | frames | median error (deg) | p90 (deg) | frames > 30 deg | no-rotation median (deg) | no-rotation > 30 deg | ratio of medians |
|---|---|---|---|---|---|---|---|---|---|
| A control (current sim) | object | 30 | 1470 | 2.7 | 8.9 | 0.0 % | 74.1 | 79.6 % | 0.04 |
| B + small object | object | 30 | 1470 | 7.5 | 23.0 | 5.4 % | 74.1 | 79.6 % | 0.10 |
| C + HOT3D turns | object | 30 | 1470 | 8.5 | 110.9 | 24.2 % | 33.5 | 55.0 % | 0.25 |
| D + moving head camera | object | 30 | 1470 | 24.1 | 115.3 | 42.4 % | 33.5 | 55.0 % | 0.72 |
| E + real background | object | 30 | 1470 | 23.1 | 115.5 | 42.1 % | 33.5 | 55.0 % | 0.69 |
| HOT3D, all 83 tracks | object | 83 | 4067 | 29.6 | 134.4 | 49.7 % | 34.6 | 55.5 % | 0.85 |
| HOT3D, 30 twin tracks | object | 30 | 1470 | 30.7 | 117.7 | 51.1 % | 33.5 | 55.0 % | 0.91 |
| A control (current sim) | object_crop | 30 | 1470 | 5.1 | 11.1 | 0.0 % | 74.1 | 79.6 % | 0.07 |
| B + small object | object_crop | 30 | 1470 | 4.7 | 17.6 | 4.3 % | 74.1 | 79.6 % | 0.06 |
| C + HOT3D turns | object_crop | 30 | 1470 | 3.8 | 99.6 | 14.9 % | 33.5 | 55.0 % | 0.11 |
| D + moving head camera | object_crop | 30 | 1470 | 10.4 | 82.9 | 29.5 % | 33.5 | 55.0 % | 0.31 |
| E + real background | object_crop | 30 | 1470 | 10.4 | 85.4 | 26.7 % | 33.5 | 55.0 % | 0.31 |
| HOT3D, all 83 tracks | object_crop | 83 | 4067 | 27.1 | 124.6 | 47.3 % | 34.6 | 55.5 % | 0.78 |
| HOT3D, 30 twin tracks | object_crop | 30 | 1470 | 24.5 | 121.3 | 44.8 % | 33.5 | 55.0 % | 0.73 |
