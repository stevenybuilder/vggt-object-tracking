# Manifest notes (sweep_v1)

Turn and view-count set: combinations whose total turn (turn per view x (views - 1)) exceeds 180 deg are skipped. Past that the forearm swings in front of the object. Worst-frame share of the object hidden by the forearm at the neutral grip (curl 1, no shift, phase 0, wrist_share 0.5), by total turn:

| object | 165 deg | 180 deg | 195 deg | 210 deg | 225 deg |
|---|---|---|---|---|---|
| nips_box | 0.0% | 0.0% | 0.5% | 3.2% | 7.5% |
| white_mug | 0.0% | 0.7% | 4.7% | 17.8% | 31.3% |
| pill_bottle | 0.0% | 0.0% | 0.0% | 3.1% | 10.4% |
| mario_figure | 0.0% | 0.0% | 0.0% | 0.7% | 9.8% |
| wooden_sheep | 0.0% | 0.0% | 1.7% | 8.6% | 25.2% |
| gaming_mouse | 0.0% | 0.0% | 0.0% | 0.9% | 4.9% |

Skipped combinations (each skipped for every object, at both low and middle coverage):

- turn 15 deg x 16 views = 225 deg total
- turn 30 deg x 8 views = 210 deg total
- turn 30 deg x 16 views = 450 deg total
- turn 60 deg x 8 views = 420 deg total
- turn 60 deg x 16 views = 900 deg total

That is 60 skipped scans (5 combinations x 2 levels x 6 objects). Note 30 deg x 8 views (210 deg) is the default used by the occlusion, lighting and wrist-share sets; there the forearm can cover part of the object in the last frames (see forearm_coverage_max_frame and per-frame forearm_coverage in gt.json).
