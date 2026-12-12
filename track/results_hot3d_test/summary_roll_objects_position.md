# E0 extra scores on the test split (stock VGGT, re-aimed crop)

Script: _scripts/extra_scores.py.
Roll ratio = predicted / needed in-plane rotation in the re-aimed camera, on frames that need more than 15 deg of turn and more than 10 deg of roll. Symmetry labels are HOT3D's own.

```
tracks/frames/recordings/objects: 102 4998 18 22
pooled: err 33.2, norot 52.7, >30 52.5% | sym-aware err 31.4, norot 49.7, >30 51.2%, ratio 0.63
roll (need>15: 4183): roll need/give 28.6/12.2; in-depth need/give 51.9/45.8; roll ratio 0.31 (n=3275), same sign 0.72
err by roll share: 40.3 (n=1304) / 49.8 (n=1597) / 57.3 (n=1065) / 31.1 (n=217)
per object: frames share err norot ratio sym-err rollratio
  coffee_pot               637 0.127   46.6   73.0  0.64   46.6   0.21
  vase                     490 0.098   29.9   51.9  0.58   29.9   0.31
  carton_milk              441 0.088   46.8   56.7  0.83   46.8   0.24
  flask                    343 0.069   30.4   49.9  0.61   30.4   0.29
  bowl                     294 0.059   14.5   28.7  0.51    8.9   0.51
  carton_oj                245 0.049   79.6   69.5  1.15   79.6  -0.05
  holder_gray              245 0.049   58.4   45.0  1.30   48.5   0.27
  mug_patterned            245 0.049   57.7   45.3  1.27   57.7   0.25
  aria_small               245 0.049   81.0  110.5  0.73   81.0   0.35
  mug_white                245 0.049   33.8   48.3  0.70   33.8   0.13
  can_tomato_sauce         196 0.039   16.6   81.7  0.20   16.6   0.28
  birdhouse_toy            196 0.039   15.9   77.1  0.21   15.9   0.87
  potato_masher            196 0.039   46.6   58.9  0.79   45.7   0.05
  keyboard                 196 0.039   10.8   25.2  0.43   10.8   0.93
  plate_bamboo             147 0.029   19.0   24.6  0.77   13.7   0.46
  dino_toy                 147 0.029   14.8   38.0  0.39   14.8   1.02
  holder_black             147 0.029   46.8  107.7  0.44   46.8   0.20
  can_parmesan              98 0.020   26.3   83.8  0.31   26.3  -0.07
  spoon_wooden              98 0.020   27.6   15.4  1.79   27.6   0.59
  whiteboard_eraser         49 0.010  149.6  108.0  1.38  149.6   0.00
  bottle_ranch              49 0.010   51.3   70.1  0.73   51.3   0.49
  spatula_red               49 0.010  166.0  166.6  1.00  166.0  -0.04
object-balanced: median of per-object err 40.2, norot 57.8, per-object ratio median 0.72, roll ratio 0.27
recording bootstrap: roll ratio [0.17, 0.49], sym-aware err [21.9, 43.9]
position raw: VGGT 12.14 cm, no motion 13.16, box direction + frame-0 range 6.52, box direction + box-size range 5.21
position object: VGGT 17.83 cm, no motion 13.16, box direction + frame-0 range 6.52, box direction + box-size range 5.21
position object_crop: VGGT 19.70 cm, no motion 13.16, box direction + frame-0 range 6.52, box direction + box-size range 5.21
```
