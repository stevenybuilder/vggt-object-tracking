# R1-pilot training code

Four arms, all trained on the re-aimed 336 x 336 crops in `sim/out/pilot_v1`, with VGGT's camera loss, 1,000 updates of 2 clips x 12 frames:

| arm | config | what is trained | trainable parameters | checkpoint |
|---|---|---|---|---|
| A | `configs/arm_a.json` | rank-8 adapters on attn qkv + proj of the 24 global-attention blocks | 1,179,648 | about 14 MB |
| B small | `configs/arm_b_small.json` | rank-8 adapters on attn qkv + proj of the camera head's 4 trunk blocks, from cached tokens | 393,216 | about 5 MB |
| B full | `configs/arm_b_full.json` | the whole camera head, from cached tokens | about 216M (from layer shapes) | about 2.6 GB |

The labels are derived in `LABELS.md`.

Occlusion augmentation (tick 013, Pilot): `aug.occlusion` in all three configs, `"on": false` gives the earlier outputs bit for bit. White in-mask erasing in `data.augment_clip`, before the roll warp: 1-3 finger capsules anchored to object points (plus a blob on 30% of views), total hidden share U(0.05, 0.55) ± 0.05, cap 0.7, from its own random stream (seed, clip, view). Half of the views training samples carry holes: arm A p 0.5; arm B's cache (`cache_tokens.view_images`, the same function) erases views 1..K-1 with p 0.5·K/(K-1), stores the realised hidden share, and `train.py` refuses a cache made with another `aug` block. Train logs carry `occluded` and `hidden` per sample. Realised mix and contact sheet on the rendered clips: `.venv-train/bin/python train/check_occlusion.py` (writes `sim/out/pilot_v1/_checks/occlusion_mix.json`, `occlusion_sheet.jpg`). Positive control for the on/off run: `evaluate.py --what val_holes` (val clips, capsule holes at 0.3-0.6, fixed seed).

## Tests (CPU, Mac)
```
.venv-train/bin/python train/tests/run_all.py
```

## Next GPU session (A100)
Mac, once per fresh session: build and upload code + clips, unpack, VGGT + weights, start the HOT3D dev conversion:
```
python3 tools/colab/pilot_bundle.py dry-run          # what would be uploaded, sizes
python3 tools/colab/pilot_bundle.py setup <session>
python3 tools/colab/pilot_pull.py pull <session> --loop 120      # keep running while any job runs
```
Runtime, one job at a time. The guard line is the same for each job; replace `<job>`:
```
cd /content/vggt_run && setsid nohup python3 tools/colab/guard.py --name pilot_<job> --deadline-min 145 --root /content/vggt_run \
  -- python3 tools/colab/pilot_train_driver.py --job <job> --gpu A100 > _logs/guard_pilot_<job>.log 2>&1 < /dev/null &
```
Jobs, in order:
1. `measure_a`: 50 updates; seconds per update, peak memory, projected 1,000-update time.
2. `train_a`: resumes by itself. On a fresh session, first run `python3 tools/colab/pilot_pull.py push <session> arm_a`.
3. `cache_b`: builds the token cache, then measures 50 updates of B small and of B full.
4. `train_b`: trains B small, then B full.
5. `eval_stock`, `eval_a`, `eval_b`: wait for `_xfer/pilot/hot3d_prep.DONE` and fetch TUM first (commands in `evaluate.py`).

Stop rules, on the Mac after pulling:
```
.venv-train/bin/python train/evaluate.py --stop_rules --stock train/runs/stock/eval --run train/runs/arm_a
```
Run it again with `--run train/runs/arm_b_small` and `--run train/runs/arm_b_full`.

Roll rule (ledger R1-pilot, CHANGED 2026-12-12 17:17 ET): old rule (iii) "roll ratio >= 0.6" is replaced by (a)-(e) on HOT3D dev 336 px, paired with stock over the 15 recordings: (a) roll error on roll frames <= 13.0 deg with the paired interval below 0, (b) same sign >= 0.80, (c) roll ratio in 0.45-1.1, (d) median given roll on frames needing < 5 deg <= 3.6, (e) median error below stock's x1.5 roll rescale. `stop_rules.md` also lists the object-balanced roll ratio, the in-depth over-turn and a per-object table. Stock's numbers are computed from stock's own per-frame rows. `evaluate.py --stored_stock` prints them for stock's stored 336 px predictions; the test suite checks them against the coordinator's numbers.

2D roll baseline (`roll2d.py`, CPU, OpenCV): SIFT + RANSAC similarity inside the masks (mask principal axis below 10 inliers), swapped into VGGT's twist with its swing kept. On the runtime, add `--roll2d` to an eval job; it then runs `python3 train/roll2d.py hot3d --run_eval train/runs/<run>/eval` after HOT3D. The baseline is dropped if its roll error on roll frames is > 15 deg. Rendered val clips: `.venv-train/bin/python train/roll2d.py sim` (writes `sim/out/pilot_v1/_checks/roll2d_val.json`). Eval jobs now include `val_holes`.
