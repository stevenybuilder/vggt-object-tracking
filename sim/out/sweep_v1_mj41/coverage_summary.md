# Coverage: target against achieved

Scan-average hand coverage (share of the object's hand-free silhouette hidden by the hand or forearm), from the full-resolution renders. The 0 % level hides the hand. Grips (curl, grip shift in cm, phase in deg) were found by searching per object; both gyro seeds render identical images.

## Occlusion set (8 views x 30 deg)

| object | 0 % | 15 % | 30 % | 45 % | 60 % |
|---|---|---|---|---|---|
| nips_box | 0.0 | 15.2 (0.25, 0, -100) | 29.7 (1, 0, -55) | 44.8 (1, 0, 0) | 46.3 (1, 2, 0) |
| white_mug | 0.0 | 15.2 (1, 0, -105) | 30.9 (1, 4, 0) | 45.0 (1, 0, -15) | 50.4 (0.625, 0, 0) |
| pill_bottle | 0.0 | 15.1 (0.25, 0, -105) | 31.4 (1, -4, -45) | 45.5 (0.75, 4, 0) | 60.3 (1, 0, -15) |
| mario_figure | 0.0 | 15.2 (0.125, 2, -75) | 30.3 (0.625, 2, -65) | 44.4 (0.5, 2, -15) | 60.8 (1, -2, -15) |
| wooden_sheep | 0.0 | 15.4 (0.25, 2, -75) | 30.2 (1, 2, -60) | 45.1 (0.75, 2, -15) | 60.9 (0.5, 0, 0) |
| gaming_mouse | 0.0 | 16.1 (0.25, -4, -90) | 30.7 (1, -4, -45) | 45.3 (1, -2, -15) | 56.6 (1, 2, 0) |

Worst-frame forearm share in these scans (the default 210 deg turn passes the 180 deg limit): nips_box up to 3.1 %, white_mug up to 17.3 %, pill_bottle up to 3.3 %, mario_figure up to 0.0 %, wooden_sheep up to 9.0 %, gaming_mouse up to 0.9 %.

## Turn and view-count set (grip searched per combination)

| object | level | 15 deg x 04 views | 15 deg x 08 views | 30 deg x 04 views | 60 deg x 04 views |
|---|---|---|---|---|---|
| nips_box | low (15 %) | 15.4 | 14.6 | 14.4 | 15.0 |
| nips_box | middle (30 %) | 30.7 | 30.7 | 30.3 | 29.0 |
| white_mug | low (15 %) | 13.8 | 15.1 | 16.2 | 14.9 |
| white_mug | middle (30 %) | 29.4 | 30.2 | 31.0 | 29.3 |
| pill_bottle | low (15 %) | 16.4 | 15.2 | 14.7 | 14.3 |
| pill_bottle | middle (30 %) | 31.5 | 30.6 | 31.6 | 31.1 |
| mario_figure | low (15 %) | 15.6 | 14.0 | 15.5 | 14.4 |
| mario_figure | middle (30 %) | 29.5 | 28.6 | 30.8 | 30.4 |
| wooden_sheep | low (15 %) | 14.6 | 14.1 | 15.9 | 15.0 |
| wooden_sheep | middle (30 %) | 31.3 | 30.9 | 30.5 | 29.8 |
| gaming_mouse | low (15 %) | 15.5 | 14.2 | 14.9 | 15.3 |
| gaming_mouse | middle (30 %) | 31.4 | 30.7 | 30.0 | 30.6 |

## Continuous clips (60 frames, 3 deg per frame on average)

| object | 15 % | 30 % | 45 % |
|---|---|---|---|
| nips_box | 14.4 | 29.2 | 43.8 |
| white_mug | 13.6 | 29.6 | 45.5 |
| pill_bottle | 12.6 | 30.7 | 45.6 |
| mario_figure | 14.0 | 30.0 | 44.3 |
| wooden_sheep | 14.2 | 29.9 | 44.5 |
| gaming_mouse | 13.7 | 29.4 | 44.8 |

## Lighting and wrist-share sets (middle grip, target 30 %)

| object | room light | object light | wrist share 0.2 | wrist share 0.8 |
|---|---|---|---|---|
| nips_box | 29.7 | 29.7 | 29.7 | 29.7 |
| white_mug | 30.9 | 30.9 | 30.6 | 31.0 |
| pill_bottle | 31.4 | 31.4 | 31.4 | 31.4 |
| mario_figure | 30.3 | 30.3 | 30.3 | 30.3 |
| wooden_sheep | 30.2 | 30.2 | 30.2 | 30.2 |
| gaming_mouse | 30.7 | 30.7 | 30.7 | 30.7 |

## Skipped turn and view-count combinations

Total turn above 180 deg (forearm in front of the object), skipped for every object and both levels:

- 15 deg x 16 views = 225 deg
- 30 deg x 8 views = 210 deg
- 30 deg x 16 views = 450 deg
- 60 deg x 8 views = 420 deg
- 60 deg x 16 views = 900 deg
