# E0 extra scores on the test split (stock VGGT, re-aimed crop)

PARTIAL: 73 of 102 eligible tracks (14 of 19 recordings); 29 tracks will be added. Script: _scripts/extra_scores.py.
Roll ratio = predicted / needed in-plane rotation in the re-aimed camera, on frames that need more than 15 deg of turn and more than 10 deg of roll. Symmetry labels are HOT3D's own.

```
tracks/frames/recordings/objects: 73 3577 14 20
pooled: err 33.6, norot 56.1, >30 52.9% | sym-aware err 31.4, norot 52.5, >30 51.2%, ratio 0.60
roll (need>15: 3031): roll need/give 29.9/13.2; in-depth need/give 52.8/45.8; roll ratio 0.29 (n=2431), same sign 0.69
err by roll share: 41.3 (n=888) / 51.5 (n=1145) / 53.3 (n=855) / 18.1 (n=143)
per object: frames share err norot ratio sym-err rollratio
  vase                     490 0.137   29.9   51.9  0.58   29.9   0.31
  coffee_pot               441 0.123   69.5   97.4  0.71   69.5   0.10
  mug_patterned            245 0.068   57.7   45.3  1.27   57.7   0.25
  mug_white                245 0.068   33.8   48.3  0.70   33.8   0.13
  can_tomato_sauce         196 0.055   16.6   81.7  0.20   16.6   0.28
  potato_masher            196 0.055   46.6   58.9  0.79   45.7   0.05
  keyboard                 196 0.055   10.8   25.2  0.43   10.8   0.93
  carton_milk              196 0.055   47.0   61.4  0.77   47.0   0.17
  birdhouse_toy            196 0.055   15.9   77.1  0.21   15.9   0.87
  plate_bamboo             147 0.041   19.0   24.6  0.77   13.7   0.46
  bowl                     147 0.041   34.2   34.8  0.98   24.2   0.38
  holder_black             147 0.041   46.8  107.7  0.44   46.8   0.20
  aria_small               147 0.041   37.7  106.3  0.35   37.7   0.37
  dino_toy                 147 0.041   14.8   38.0  0.39   14.8   1.02
  carton_oj                147 0.041   92.1   69.5  1.32   92.1  -0.06
  can_parmesan              98 0.027   26.3   83.8  0.31   26.3  -0.07
  bottle_ranch              49 0.014   51.3   70.1  0.73   51.3   0.49
  spatula_red               49 0.014  166.0  166.6  1.00  166.0  -0.04
  holder_gray               49 0.014   53.9   60.3  0.89   35.2   0.09
  whiteboard_eraser         49 0.014  149.6  108.0  1.38  149.6   0.00
object-balanced: median of per-object err 42.2, norot 65.5, per-object ratio median 0.72, roll ratio 0.23
recording bootstrap: roll ratio [0.10, 0.54], sym-aware err [22.4, 48.6]
position raw: VGGT 12.52 cm, no motion 12.26, box direction + frame-0 range 6.40, box direction + box-size range 5.05
position object: VGGT 18.91 cm, no motion 12.26, box direction + frame-0 range 6.40, box direction + box-size range 5.05
position object_crop: VGGT 20.72 cm, no motion 12.26, box direction + frame-0 range 6.40, box direction + box-size range 5.05
```
