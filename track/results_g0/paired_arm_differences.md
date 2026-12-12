# G0: paired differences between consecutive arms (later arm minus earlier arm, same clip indices)

Statistic on the pooled frames of the clips present in both arms; 95 % interval = 2.5/97.5 percentiles of 5000 bootstrap resamples of clip indices (the same indices for both arms).

| step | input mode | clips | change in median error (deg) [95 % CI] | change in frames > 30 deg (points) [95 % CI] | change in ratio of medians [95 % CI] |
|---|---|---|---|---|---|
| A -> B (+ small object) | object | 30 | +4.8 [+2.9, +7.2] | +5.4 [+2.1, +9.7] | +0.06 [+0.04, +0.10] |
| B -> C (+ HOT3D turns) | object | 30 | +1.0 [-2.0, +5.1] | +18.8 [+9.3, +29.3] | +0.15 [+0.08, +0.26] |
| C -> D (+ moving head camera) | object | 30 | +15.6 [+9.6, +23.6] | +18.2 [+8.4, +28.6] | +0.47 [+0.30, +0.66] |
| D -> E (+ real background) | object | 30 | -1.1 [-2.1, +0.6] | -0.3 [-1.8, +1.4] | -0.03 [-0.07, +0.02] |
| A -> B (+ small object) | object_crop | 30 | -0.5 [-1.4, +1.3] | +4.3 [+0.0, +10.7] | -0.01 [-0.02, +0.02] |
| B -> C (+ HOT3D turns) | object_crop | 30 | -0.9 [-2.5, +1.6] | +10.6 [+0.5, +21.6] | +0.05 [+0.02, +0.10] |
| C -> D (+ moving head camera) | object_crop | 30 | +6.6 [+2.4, +12.2] | +14.6 [+4.6, +26.1] | +0.20 [+0.08, +0.33] |
| D -> E (+ real background) | object_crop | 30 | +0.0 [-1.7, +1.8] | -2.9 [-6.3, -0.4] | +0.00 [-0.05, +0.05] |
