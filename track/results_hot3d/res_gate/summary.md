# E0 resolution sweep: stock VGGT-1B on the HOT3D dev tracks, re-aimed crop at cheaper input sizes

518x336 = the stored 518x518 crop (same virtual camera, same focal) keeping only the central 336 rows. 336x336 = the stored 518x518 crop resized to 336x336 by VGGT's own square loader. Everything else as the stored run (bf16, 50 frames, white fill). Frames 1..49 of each track; each size is compared with the stored 518x518 crop on the same frames. Brackets: 95 % interval from 2000 resamples of recordings (seed 0). Roll ratio = predicted / needed in-plane rotation in the re-aimed camera on frames needing > 15 deg of turn and > 10 deg of roll.

| input size | tracks | frames | median error (deg) | frames > 30 deg | ratio to no-rotation median | roll ratio | median s per call (forward) | peak GPU memory (MiB) |
|---|---|---|---|---|---|---|---|---|
| 518x518 stored (same 83 tracks) | 83 | 4067 | 27.1 [22.6, 35.5] | 47.3 [40.7, 53.7] % | 0.78 [0.64, 0.98] | 0.39 [0.23, 0.48] | 17.35 | 11492 |
| 518x336 | 83 | 4067 | 24.6 [18.5, 33.3] | 44.9 [37.2, 52.2] % | 0.71 [0.55, 0.92] | 0.33 [0.17, 0.45] | 9.37 | 9771 |
| 336x336 | 83 | 4067 | 23.2 [18.7, 27.6] | 41.0 [35.4, 47.6] % | 0.67 [0.55, 0.79] | 0.28 [0.12, 0.39] | 5.34 | 8652 |

518x336 strip: the object's box is cut by the strip in 25.8 % of frames (1072 of 4150, all 50 frames of 83 tracks); tracks with at least one cut frame: 72.
Same runtime, same day, 518x518 crop calls (G0b roll-removed run, 83 calls): median forward 17.25 s, peak 11492 MiB (the stored 518x518 seconds are from the 2026-12-11 runtime).

Files: res_gate/<size>/<track>/pred.json, raw_outputs_slim.npz, res_info.json (per-call time, memory, strip cut per frame); res_gate/_strips/ (6 model inputs per call); res_gate/scores_per_frame.jsonl; scripts track/results_hot3d/_scripts/score_res_gate.py, tools/colab/res_driver.py.
