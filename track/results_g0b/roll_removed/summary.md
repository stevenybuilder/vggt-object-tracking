# G0b arm 4: stock VGGT on the re-aimed crop with the true in-plane rotation removed (HOT3D dev)

Reading (fixed in advance: <= 15 deg 'roll is the bottleneck', > 22 deg 'not the bottleneck', between = partial): **partial** - median error 19.8 deg with the true roll removed vs 27.1 deg in the stored crop, same frames.

Tracks 83 of 83; frames 4067 (frames 1..49 of each track); recordings 15; objects 20. Stock VGGT-1B, bf16, 50 frames, re-aimed crop (white fill, 518 px, fill 0.8, one focal per track) exactly as the stored run, except each crop is rendered with V'_k = Rz(a_k) V_k (a_0 = 0) so the true twist about the optical axis since frame 0 is zero; the prediction is mapped back with V' and scored by track/score.py against the same truth.

| run | tracks | frames | median error (deg) | 95% interval | frames > 30 deg | 95% interval | ratio to no-rotation median |
|---|---|---|---|---|---|---|---|
| stored re-aimed crop | 83 | 4067 | 27.1 | [22.6, 35.5] | 47.3 % | [40.7, 53.7] | 0.78 |
| true roll removed | 83 | 4067 | 19.8 | [15.6, 24.0] | 39.8 % | [34.4, 44.7] | 0.57 |

No-rotation median (error of answering 'no turn') on these frames: 34.6 deg. Difference of medians (removed - stored): -7.3 deg, 95% interval [-13.1, -4.3]. Intervals: 2000 resamples of recordings (seed 0).

## Roll and in-depth turn (frames that need more than 15 deg of turn)

| run | camera the split is taken in | frames | roll need / give (median abs, deg) | in-depth need / give (median, deg) | roll ratio (frames, same sign) |
|---|---|---|---|---|---|
| stored re-aimed crop | stored re-aimed camera V | 3166 | 22.0 / 10.6 | 27.4 / 40.2 | 0.39 (2461, 0.76) |
| true roll removed | roll-removed camera V' (what VGGT saw) | 3166 | 0.0000 / 4.2 | 27.4 / 32.6 | - (no roll needed) |
| true roll removed | mapped back to V (roll added back exactly) | 3166 | 22.0 / 20.4 | 27.4 / 32.6 | 0.96 (2461, 0.93) |

In the roll-removed cameras the needed roll is zero by construction, so any roll VGGT outputs there is error; the in-depth columns show whether the out-of-plane turn is read. The in-depth need is the same in V and V' (a rotation about the optical axis does not change it).

## Error by true turn since frame 0

| true turn | frames | stored crop median (deg) | removed median (deg) | stored > 30 deg | removed > 30 deg |
|---|---|---|---|---|---|
| < 15 deg | 901 | 6.3 | 5.3 | 14.7 % | 11.4 % |
| 15-45 deg | 1584 | 20.4 | 14.0 | 37.7 % | 27.8 % |
| 45-90 deg | 1052 | 41.9 | 35.4 | 66.1 % | 57.9 % |
| > 90 deg | 530 | 118.3 | 82.0 | 94.2 % | 87.7 % |

## Per object

| object | tracks | frames | stored crop median (deg) | removed median (deg) | stored > 30 deg | removed > 30 deg | median roll needed in V (abs, deg) |
|---|---|---|---|---|---|---|---|
| carton_milk | 10 | 490 | 55.4 | 16.2 | 60.6 % | 40.4 % | 17.5 |
| carton_oj | 10 | 490 | 65.4 | 40.6 | 68.6 % | 56.5 % | 19.7 |
| potato_masher | 9 | 441 | 20.7 | 19.6 | 31.5 % | 36.1 % | 15.8 |
| coffee_pot | 8 | 392 | 17.0 | 14.9 | 36.7 % | 27.8 % | 19.1 |
| flask | 7 | 343 | 24.0 | 27.5 | 44.9 % | 48.7 % | 23.2 |
| spatula_red | 4 | 196 | 52.5 | 22.9 | 73.0 % | 43.4 % | 12.3 |
| aria_small | 4 | 196 | 17.7 | 15.9 | 35.7 % | 19.4 % | 11.0 |
| puzzle_toy | 4 | 196 | 130.6 | 81.4 | 70.9 % | 65.3 % | 27.5 |
| keyboard | 4 | 196 | 28.4 | 12.3 | 47.4 % | 7.1 % | 3.5 |
| holder_gray | 3 | 147 | 23.6 | 33.1 | 43.5 % | 53.1 % | 14.1 |
| bowl | 3 | 147 | 7.8 | 5.4 | 10.9 % | 13.6 % | 10.8 |
| mug_white | 3 | 147 | 13.5 | 7.2 | 17.0 % | 16.3 % | 14.8 |
| can_parmesan | 3 | 147 | 24.5 | 9.9 | 30.6 % | 20.4 % | 16.1 |
| vase | 3 | 147 | 26.4 | 25.6 | 48.3 % | 42.9 % | 23.0 |
| spoon_wooden | 2 | 98 | 24.7 | 27.2 | 37.8 % | 44.9 % | 8.8 |
| mug_patterned | 2 | 98 | 49.4 | 50.5 | 68.4 % | 71.4 % | 3.5 |
| can_tomato_sauce | 1 | 49 | 26.2 | 45.2 | 28.6 % | 91.8 % | 47.1 |
| bottle_mustard | 1 | 49 | 71.0 | 57.8 | 71.4 % | 77.6 % | 71.9 |
| cellphone | 1 | 49 | 21.9 | 56.8 | 42.9 % | 61.2 % | 4.3 |
| bottle_ranch | 1 | 49 | 15.6 | 11.6 | 26.5 % | 0.0 % | 4.6 |

## Checks

CPU, before any GPU time (track/results_g0b/_scripts/plan_angles.py, all 83 tracks, 4150 frames):
- (i) round trip with truth in place of the prediction, through run_vggt's own conversion with a random 5 deg gauge on the model world: max 6.0e-14 deg in float64 (pass < 1e-6); 2.1e-06 deg if the extrinsics are float32 as VGGT returns them.
- (ii) roll still needed after removal: max 1.5e-11 deg over all frames (pass < 0.01). Sign: a_k = -phi_k; the other sign leaves up to 180 deg.
- truth: R_cam_obj[k] R_cam_obj[0]^T equals gt R_rel_cam to 2.2e-16.
- (iii) object kept inside the crop: gt mesh sample points (amodal, so hidden parts count) outside the crop in 86 frames (10 tracks) before and 72 frames (8 tracks) after removal; worst share of points outside after: 12.3 %.
- (iii) on the runtime from the real masks of all 83 tracks: object-mask pixels outside the crop in 0 frames (0 tracks) before and 0 frames (0 tracks) after; worst share after 0.00 %. Re-converted truth vs the Mac copy: max abs difference 0.0e+00; V and K_v recomputed from the re-converted masks vs stored: 0.0e+00 / 0.0e+00.
- (iii) contact sheet of 3 tracks whose turn is mostly in-plane (before / after, frames 0-49): _checks_runtime/contact_sheet_roll_removed.jpg. Carton (milk): after removal its in-plane orientation stays close to frame 0 in every shown frame (before, it turns by 38-57 deg). Flask: frames 10-49 stay aligned with each other (before, they lean by up to about 60 deg), but sit about 30 deg from frame 0, because between frames 0 and 10 the flask also tips toward the camera (frame 0 shows its top); zero twist about the optical axis does not keep the silhouette's 2D angle when the turn has an out-of-plane part. Mustard bottle: stable for frames 0-30; at frames 40 and 49 the turn is near 180 deg, the twist is then +-170-180 deg and the image comes out flipped (the twist is ill-conditioned near 180 deg turns). No object is cut by the corners. Sheet tracks chosen in advance by plan_angles.py (median |roll| 30-90 deg, roll >= 0.85 of the turn, distinct objects).
- GPU plumbing check (a_k = 0 on 3 tracks, 147 frames): angle between the new and the stored crop predictions median 0.00 deg, p90 0.00, max 0.00 (pass < 1 deg median); recomputed on the Mac from the pulled files: median 0.00 deg; error vs truth median 48.6 (rerun) vs 48.6 (stored).

Files: roll_removed/<track>/pred.json, raw_outputs_slim.npz, angles.json (a_k used and the V / K_v reproduction check); roll_removed/_strips/<track>__roll_removed.jpg (6 model inputs); roll_removed/scores_per_frame.jsonl; scripts track/results_g0b/_scripts/, tools/colab/g0b_driver.py.
