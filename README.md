# vggt-object-tracking

How well does [VGGT](https://github.com/facebookresearch/vggt) follow an object that someone turns in
their hand, where does it break as fingers cover the object, and does a motion sensor fix it?

**[Training and replay results](track/rotation_results.md) · 15 December 2026.**
After fine-tuning 1.18 million adapter weights in simulation, VGGT reached **4.91° median rotation
error** across 83 masked [HOT3D](https://github.com/facebookresearch/hot3d) development tracks.
On turns over 90° the median rose to **75.14°**. The evaluation uses complete clips and supplied masks.
A matched hardware comparison with stock VGGT is pending.

## What is here

| Folder | What it does |
|---|---|
| `sim/` | MuJoCo generator: a hand turns an object in front of a still camera. Every frame has exact ground truth (object pose, masks, hand coverage) and a simulated gyro on the object and on the forearm. See `sim/README.md`. |
| `track/` | Runs VGGT on a scan in four input modes, fuses its per-frame rotation with a gyro (rotation-only hand-eye calibration, robust rotation averaging on SO(3), failure flag), and scores every frame. See `track/README.md`. |
| `tools/colab/` | Helper scripts used to run the GPU part on one Colab L4. |
| `sim/out/sweep_v1_mj41/` | The 150-scan test set (MuJoCo 4.1): ground truth, gyro and manifests. Images are left out; `sim/make_sweep.py` regenerates them. |
| `track/results_vggt/` | VGGT (`facebook/VGGT-1B`) outputs for all 150 scans in four input modes, fused and gyro-only estimates, and `scores_per_frame.jsonl` (one line per frame per method). |
| `track/results_vggt_extra/` | Fusion repeated on the "hand left in" camera estimates. |

## Result so far (simulated scans)

150 scans, 6 objects, 1,842 scored frames. Rotation error of the object since the first frame.
Every number below was recomputed from `pred.json` and `gt.json`.

| Estimate | Median | Frames off by more than 30° |
|---|---|---|
| VGGT, untouched frames | 90.0° | 85.2% |
| VGGT, background removed | 4.0° | 7.2% |
| VGGT, background removed, hand left in | 4.3° | 0.1% |
| Gyro on the object, alone | 1.5° | 0.0% |
| Gyro on the object + VGGT (background removed) | 1.9° | 0.0% |
| Gyro on the forearm, alone | 3.7° | 5.0% |
| Gyro on the forearm + VGGT (background removed) | 3.0° | 5.6% |

- On untouched frames VGGT reports the still camera, not the object, so the error is the turn itself.
- With the background removed, the median goes from 3.0° with no hand to 12.1° at the heaviest
  finger coverage, where 21% of frames are off by more than 30°.
- Leaving the hand in the image removes almost all large failures. The simulated hand turns rigidly
  with the object, so this may not carry over to real hands.
- A gyro on the object solves rotation almost alone. A gyro on the forearm adds little.

## Initial stock baseline on HOT3D (518 px crops)

83 object tracks from HOT3D training clips (headset video, motion-capture ground truth), 4,067 scored
frames, stock `facebook/VGGT-1B`. Camera-only rows recomputed from the prediction and ground-truth files.

| Estimate | Median | Frames off by more than 30° |
|---|---|---|
| Predict "the object did not turn" | 34.6° | 55.5% |
| VGGT, untouched frames | 36.2° | 55.9% |
| VGGT, background removed | 29.6° | 49.7% |
| VGGT, background removed, cropped to the object | 27.1° | 47.3% |

On real video stock VGGT is barely better than predicting no rotation, even with a perfect object mask.
The error grows with how far the object has turned. The initial simulated sweep underestimates
this difficulty. See `track/results_hot3d/` and the [later 336 px evaluation](track/rotation_results.md).

## Limits

- The simulated scans are kinematic (no physics), the hand is a robot hand with a skin colour, and the
  gyro model is bias plus white noise.
- Simulation supplies synthetic masks. Real-video evaluations use dataset masks.
- The two baseline tables above use frozen VGGT. The [training code](train/README.md) covers the later adaptation.

## Reproduce

```
python -m venv .venv-sim && .venv-sim/bin/pip install mujoco numpy scipy pillow
.venv-sim/bin/python sim/fetch_assets.py
.venv-sim/bin/python sim/make_sweep.py            # renders the scans
.venv-sim/bin/python track/tests/run_all.py       # checks the tracking code without a GPU
```

The VGGT call needs a GPU; see `track/setup_gpu.sh` and `track/run_vggt.py`.

## Credits

VGGT (Wang et al., CVPR 2025); MuJoCo and MuJoCo Menagerie (Shadow Hand model); Google Scanned
Objects; HOT3D (Banerjee et al., CVPR 2025).
