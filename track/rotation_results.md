# Object rotation from egocentric video

**15 December 2026 · Offline development results.** A simulation-trained adapter for VGGT-1B reached **4.91° median orientation error** on masked HOT3D tracks. That median hides a sharp failure. Turns over 90° accounted for 13% of scored frames and 54% of errors over 30°.

## What the model saw

The task measures how an object's orientation relative to the camera changes from the first frame. Camera motion also changes the answer. Each of 83 object tracks from 73 HOT3D clips contributed 49 comparisons against its initial view. There were 15 recordings from three wearers. These are development examples from the training split.

The model received a supplied mask in each frame and all 50 images together. The crop scale also depended on the full clip. The [label transform](../train/LABELS.md) treats the isolated object as the reference scene and maps the estimated virtual camera rotations back into the original camera coordinates. The evaluation excludes detection, mask acquisition and streaming.

## Training and error breakdown

The [training configuration](../train/configs/arm_a.json) adds rank-8 LoRA to the QKV and output projections of 24 global attention blocks. Only 1,179,648 weights trained. DINOv2 and all base weights stayed frozen. AdamW took 1,000 updates on an A100 with two 12-frame sequences per step. The sampler visited 857 distinct MuJoCo 4.1 clips covering 100 training objects. On 147 steps, a second loss matched frozen VGGT camera predictions on eight uncropped views. The individual contribution of this loss is still open.

| Evaluation | Comparisons | Median angular error | Error above 30° |
|---|---:|---:|---:|
| Simulation validation, 100 clips | 4,900 | 3.09° | 204 (4.16%) |
| Same validation clips with extra erasure | 4,900 | 5.26° | 319 (6.51%) |
| HOT3D development, 336 px crops | 4,067 | 4.91° | 567 (13.94%) |
| Subset with true turns over 90° | 530 | 75.14° | 308 (58.11%) |

The archived 336 px stock run used an L4. A matched A100 stock comparison and camera-head training controls remain outstanding. No claim of improvement over matched stock, retained whole-scene performance or device speed follows from this run.

## How long does one correction help?

A separate replay combines [VGGT-μ](https://github.com/davnords/VGGT-Mu) at 256 px with the adapted model at 336 px. At frames 10, 20, 30 and 40, take a saved estimate from the adapted model. Deliver each one a frame later. Keep the compact model's first ten answers unchanged. Compare two rules with the same four updates.

- **Hold** repeats the most recent delivered orientation until the next update.
- **Advance** applies the motion inferred by the compact model since the update was captured. At frame `t`, given the latest delivered sample from frame `s`, return `P(t) P(s)ᵀ A(s)`. Here `P` is the compact estimate and `A` the adapted estimate.

| Saved predictions used | Error ≤30° | Error ≤15° |
|---|---:|---:|
| Compact model alone | 2,424 (59.60%) | 1,836 (45.14%) |
| Hold | 2,814 (69.19%) | 1,860 (45.73%) |
| Advance | 2,971 (73.05%) | 2,399 (58.99%) |

At 30°, advancing yielded **157 more correct estimates** than holding, a gain of **3.86 percentage points**. It helped in 12 recordings, hurt in two and tied in one. A paired bootstrap resampling the 15 recordings gave a 95% interval of +0.63 to +7.32 points using 20,000 draws with seed 0. All three wearers had a positive difference. This exploratory interval reflects variation across recordings within a small group of people.

Both models had already processed the entire clip. Four lookups into those predictions do not measure the performance or cost of four independent model calls. The replay changes only the output rotations. It never feeds a corrected pose into the next network call.

## Check the calculation

Run the [synthetic tests](tests/test_replay_rotations.py) with Python and NumPy. To use the [scorer](replay_rotations.py) with your own predictions, provide an array archive with aligned `fast`, `slow` and `truth` rotation matrices of shape `[tracks, 49, 3, 3]`, each relative to frame zero with that frame omitted. Store `recording` as one integer or string ID per track. Track order, timestamps and axes must match across inputs. HOT3D imagery and prediction archives are excluded.

```sh
python track/tests/test_replay_rotations.py
python track/replay_rotations.py poses.npz --period 10 --delay 1 --tolerance 30
```
