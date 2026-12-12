# R1-pilot training code

Four arms, all trained on the re-aimed 336 x 336 crops in `sim/out/pilot_v1`, with VGGT's camera loss, 1,000 updates of 2 clips x 12 frames:

| arm | config | what is trained | trainable parameters | checkpoint |
|---|---|---|---|---|
| A | `configs/arm_a.json` | rank-8 adapters on attn qkv + proj of the 24 global-attention blocks | 1,179,648 | about 14 MB |
| B small | `configs/arm_b_small.json` | rank-8 adapters on attn qkv + proj of the camera head's 4 trunk blocks, from cached tokens | 393,216 | about 5 MB |
| B full | `configs/arm_b_full.json` | the whole camera head, from cached tokens | about 216M (from layer shapes) | about 2.6 GB |

The labels are derived in `LABELS.md`.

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
