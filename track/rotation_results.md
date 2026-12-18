# Object rotation from egocentric video

**15 December 2026 · Offline development results.** On matched masked HOT3D inputs, enabling a simulation-trained adapter in VGGT-1B reduced median orientation error from **23.15° to 4.95°**. Even with the adapter, turns over 90° accounted for 13% of scored frames and 54% of errors over 30°.

## What the model saw

The task measures how an object's orientation relative to the camera changes from the first frame. Camera motion also changes the answer. Each of 83 object tracks from 73 HOT3D clips contributed 49 comparisons against its initial view. There were 15 recordings from three wearers. These are development examples from the training split.

The model received a supplied mask in each frame and all 50 images together. The crop scale also depended on the full clip. The [label transform](../train/LABELS.md) treats the isolated object as the reference scene and maps the estimated virtual camera rotations back into the original camera coordinates. The evaluation excludes detection, mask acquisition and streaming.

## Matched comparison on one NVIDIA L4

We ran the same pretrained VGGT-1B with the step-1,000 LoRA weights disabled and enabled. Both conditions used identical 336 px crops, BF16 inference and the frozen camera head in FP32. Both returned all 4,067 estimates.

| VGGT-1B configuration | Median error | Within 30° | Over 30° | Within 30° on turns above 90° |
|---|---:|---:|---:|---:|
| Stock | 23.15° | 2,398/4,067 | 41.04% | 36/530 |
| Arm A | 4.95° | 3,498/4,067 | 13.99% | 221/530 |

Arm A gained 27.05 percentage points within 30°. The paired 95% interval was 23.10 to 31.46 points from 2,000 bootstrap samples of whole recordings. This measures variation across the 15 development recordings for a single trained checkpoint. The test leaves open how much of the gain survives when the tracker receives only an opening mask and cannot see future frames.

## Independent offline comparison

The released π³ model ran on a separate NVIDIA L4 with the same 83 targets, 50 masked views at 336 px, crop fingerprints and BF16 autocast. The model produced camera-to-world poses. We transformed all predictions back to the original camera coordinates and compared them with the opening orientation. All three models returned all 4,067 answers.

| Model | Median error | Within 30° | Within 30° on turns above 90° | Median error on those turns |
|---|---:|---:|---:|---:|
| Stock VGGT-1B | 23.15° | 58.96% | 36/530 | 116.07° |
| π³ | 11.80° | 67.91% | 160/530 | 69.72° |
| VGGT-1B with Arm A | 4.95° | 86.01% | 221/530 | 74.92° |

Arm A produced 736 more answers within 30° than π³, gaining in all 15 recordings. The paired gain was 18.10 percentage points (95% recording bootstrap interval 13.39 to 23.48). For turns above 90°, Arm A got 61 more answers within tolerance, while π³ had a lower median error. Both missed more than half of these turns. Only Arm A received our simulation training. The ranking applies to offline systems on these development recordings. It does not establish a new architecture, physical rotation in the room or equal-cost performance on a live stream.

## Original A100 training and evaluation

The [training configuration](../train/configs/arm_a.json) adds rank-8 LoRA to the QKV and output projections of 24 global attention blocks. Only 1,179,648 weights trained. DINOv2 and all base weights stayed frozen. AdamW took 1,000 updates on an A100 with two 12-frame sequences per step. The sampler visited 857 distinct MuJoCo 4.1 clips covering 100 training objects. On 147 steps, a second loss matched frozen VGGT camera predictions on eight uncropped views. The individual contribution of this loss is still open.

| Evaluation | Comparisons | Median angular error | Error above 30° |
|---|---:|---:|---:|
| Simulation validation, 100 clips | 4,900 | 3.09° | 204 (4.16%) |
| Same validation clips with extra erasure | 4,900 | 5.26° | 319 (6.51%) |
| HOT3D development, 336 px crops | 4,067 | 4.91° | 567 (13.94%) |
| Subset with true turns over 90° | 530 | 75.14° | 308 (58.11%) |

The 4.91° A100 result and the 4.95° L4 result are separate evaluations of the same adapter. Only the L4 comparison above has a matched stock run. The original A100 stock comparison, camera-head training controls, whole-scene retention and live timing remain open.

## Does keeping the target in view solve large turns?

In a separate first-mask HOT3D development test, we held the opening crop scale and in-plane roll estimate fixed. At each step we moved the crop by the median displacement of tracked image points. One version replenished the points when fewer than ten survived. New points could move the center but did not enter the roll fit. The diagnostic centered each crop on the current annotated visible box. No neural model saw these new images in this test.

| Center rule | At least half of visible pixels in crop | Within 30° | Median | Hits on 530 apparent turns over 90° |
|---|---:|---:|---:|---:|
| Fixed opening center | 2,712 / 4,067 | 1,941 | 31.78° | 0 |
| Original flow | 3,132 / 4,067 | 2,012 | 30.48° | 0 |
| Replenished flow | 3,411 / 4,067 | 2,039 | 29.94° | 0 |
| Annotated center | 4,048 / 4,067 | 2,086 | 28.93° | 0 |

Replenishing points gained 6.86 percentage points of coverage (95% paired recording interval 1.76 to 11.93). It corrected 151 rotation answers and spoiled 124, a net gain of 0.66 points (−1.44 to 2.77). Among large turns, retention rose from 272 to 381. Even with all 530 retained by the diagnostic, the tracker missed every large turn. Keeping more of the object in view leaves the problem of inferring its 3D orientation.

## Can each method return a pose within 100 ms?

We replayed measured CPU callback times at 10 Hz on the same 83 first-mask targets. Each serial queue processes every frame and returns its latest completed estimate by each deadline, starting from identity. We included late work. These are simulated deadlines on separate Intel i5-1038NG7 traces. The test starts at rectified RGB and excludes capture and transport.

| Method | Within 30° at capture | Within 30° by deadline | Deadline median | Deadline error above 30° | Median age in ticks |
|---|---:|---:|---:|---:|---:|
| Stationary | 1,811 | 1,811 | 34.61° | 55.47% | — |
| Calibrated optical flow with retained roll | 2,012 | 2,012 | 30.48° | 50.53% | 0 |
| Full VGGT-μ on every opening/current pair | 1,865 | 1,781 | 34.49° | 56.21% | 24 |

The compact model corrected 159 roll answers and spoiled 390, a difference of −5.68 percentage points (95% paired recording interval −9.16 to −3.15). Neither method got a large turn right. Callback p50 / p95 including opening was 3.53 / 36.43 ms for roll and 1,317 / 2,762 ms for VGGT-μ. Only 239 of 4,067 post-opening neural updates finished within their five-second tracks. The effect of delay alone on VGGT-μ was −2.07 points (−4.21 to +0.26). The compact model also trailed at capture. We retain roll as the inexpensive comparison for sparse corrections. This experiment leaves faster devices and frame skipping open.

## Should a queued request take a fresher image?

On the same first-mask targets, both policies prepared every crop and made four VGGT-μ calls per track. They paid the slower service time at each dispatch and held the latest delivered pose. The fixed policy used the crop selected at submission. Choosing the newest ready crop at dispatch cut median age at delivery from 1,567 to 1,381 ms. Accuracy fell from 1,837 to 1,796 hits, with 16 fixes and 57 spoils (−1.01 percentage points, paired recording interval −2.31 to −0.02). With separate service times the interval included zero. Both missed all 530 large turns and trailed standalone roll. Of 332 calls per policy, 221 arrived before their tracks ended on the shared clock.

Substituting perfect capture-time poses changed the effect of freshness to +42 hits. Even this diagnostic got just 53 large turns right using fresh images. This replay supports testing pose quality and motion during the delay before investing in a scheduler. It uses two independent simulated lanes on recorded CPU timings. The results are separate from the adapted VGGT-1B comparison.

## Does rotation help point toward the object after a head turn?

The optical axis turned more than 30° from the opening direction on 722 observations from 33 tracks and 13 recordings. We asked whether the output ray came within 10° of the calibrated visible box center. Advancing the last VGGT-μ rotation with flow and using it to rotate the opening ray got 161 right. Ignoring the same replies got 257. The difference was −13.30 percentage points (paired recording interval −25.35 to −2.89).

The same readout got 146 with perfect apparent rotations at capture and 330 with true center directions at capture. Replacing lost optical-flow points got 355, with substantial variation across recordings. An object can spin while its center stays fixed. Keep location as a separate output and benchmark against point replacement. This is a development replay of pointing direction. It leaves human performance, recovery after disappearance and the effect of Arm A open.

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

## Can a small network carry a delayed pose forward?

We isolated motion estimation by supplying the **true rotation at capture** four times per track, at ticks 1, 13, 25 and 37 with a one-tick delay. These answers are privileged. Between deliveries the compact tracker saw optical flow initialized by the first mask. A 2,662-parameter recurrent model learned the rotation since capture. We held out each development wearer in turn and matched initialization, examples and optimizer updates over three seeds.

| Motion rule | Within 30° | Median error | Within 30° on large turns |
|---|---:|---:|---:|
| Hold the delayed pose | 72.68% | 15.64° | 46.79% |
| Apply optical-flow roll and crop motion | 73.79% | 14.17° | 46.79% |
| Learn motion from true poses | 72.91% | 14.77° | 46.35% |
| Stop gradients through recurrent history | 72.81% | 14.79° | 46.23% |
| Add Arm A motion targets during training | 72.83% | 14.83° | 46.42% |
| Shuffle Arm A targets across training tracks | 73.14% | 15.06° | 46.73% |

The directly supervised model lost 0.88 percentage points to optical flow (paired recording bootstrap 95% interval −1.64 to −0.29). Adding the teacher lost 0.31 points against shuffling (−1.24 to +0.40). Neither training method cleared the two-point improvement requirement. Even with true poses, holding and optical-flow propagation each missed 282 of 530 large turns. This experiment used a different receiver, request schedule and source from the preceding full-clip replay. Its scores cannot estimate what a deployed VGGT system would achieve.

## Does the correspondence failure appear on other objects?

We ran two classical trackers with calibrated PnP on all 54 HO3D, 55 iTACO and nine YCBInEOAT clips in the MoSE3 evaluation release. They received opening 3D points, known target grouping and intrinsics. Both assumed a fixed camera. This privileged diagnostic is separate from the RGB-only VGGT experiment and the MoSE3 network.

| Mean rotation error per clip, including 180° for a missing pose | Stationary | Lucas–Kanade | Dense inverse search | Exact projections |
|---|---:|---:|---:|---:|
| HO3D | 63.75° | 83.94° | 70.01° | 3.33° |
| iTACO | 45.33° | 64.53° | 71.20° | 0.00° |
| YCBInEOAT | 43.02° | 44.84° | 40.79° | 0.00° |

Across 1,383 turns above 90°, the two image trackers got 42 and 73 within 30°. Giving the solver exact projected correspondences recovered 1,362. The remaining 21 came from one clip with only two opening points. Exact projections include invisible points and assume a fixed camera. They test the solver under ideal geometry and leave camera motion and visibility confounded with correspondence error. Holding the last fit on failure helped on HO3D and had mixed results elsewhere.

## Check the full-clip replay calculation

Run the [synthetic tests](tests/test_replay_rotations.py) with Python and NumPy. To use the [scorer](replay_rotations.py) with your own predictions, provide an array archive with aligned `fast`, `slow` and `truth` rotation matrices of shape `[tracks, 49, 3, 3]`, each relative to frame zero with that frame omitted. Store `recording` as one integer or string ID per track. Track order, timestamps and axes must match across inputs. HOT3D imagery and prediction archives are excluded.

```sh
python track/tests/test_replay_rotations.py
python track/replay_rotations.py poses.npz --period 10 --delay 1 --tolerance 30
```
