# Tracking code: VGGT, gyro fusion and scoring

Everything here except the VGGT model call runs and is tested on the Mac (`.venv-sim`, no torch).
The code around the call (`VGGTModel` in `run_vggt.py`) is exercised with stand-ins for torch and the
vggt package. Untested until the GPU box: real torch and VGGT behind that class (importing the
package, loading the gated weights, autocast, CUDA timing and memory), whether VGGT's own loader
matches our copy pixel for pixel (checked and logged automatically on every call), `setup_gpu.sh`,
torch 2.7.1 on Blackwell cards, and MuJoCo 4.1.0.

| File | Job |
|---|---|
| `common.py` | rotations, scan and pred.json reading/writing, gyro integration |
| `score.py` | pred.json + gt.json -> one JSON line per frame, and a summary computed only from those lines |
| `fuse.py` | gyro + camera fusion, mount calibration, bias, failure flags -> pred.json for fused and gyro-only |
| `standin.py` | SYNTHETIC camera estimates made by corrupting ground truth, to test the fusion code |
| `inputs.py` | masking and fill, re-aimed crop, a numpy copy of VGGT's image loader, the segmenter interface |
| `run_vggt.py` | prepares inputs, calls VGGT (or a fake with `--dry_run`), converts, writes pred.json + npz |
| `setup_gpu.sh` | install steps for the Linux GPU box (not run here) |
| `hot3d_to_scan.py` | HOT3D-Clips (real Aria video) -> scan folders in the sim layout; runs where the clips are (needs opencv, trimesh, hand_tracking_toolkit); see section 7 |
| `tests/` | `run_all.py` runs everything below; results go to `results/`; test outputs go to `out_dryrun/`, `out_synthetic/`, `out_glue_test/` |

```
.venv-sim/bin/python track/tests/run_all.py          # ~2 min; --quick skips the 50-seed stand-in test
.venv-sim/bin/python track/run_vggt.py --scan sim/out/demo_scan --dry_run
.venv-sim/bin/python track/fuse.py --scan sim/out/demo_scan --camera_pred track/out_dryrun/demo_scan/vggt_object_white/pred.json
.venv-sim/bin/python track/score.py --pred track/out_dryrun/demo_scan/*/pred.json --out track/results/x.jsonl
.venv-sim/bin/python track/score.py --from_results track/results/x.jsonl
```

## 1. The predictions file

One `pred.json` per scan per method. Everything downstream reads only this.

```json
{
 "format": "track-pred/1",
 "quantity": "R_rel_cam",
 "scan_id": "demo_scan",              // folder path relative to sim/out
 "scan_dir": "sim/out/demo_scan",     // relative to the project folder when inside it
 "method": "vggt",
 "settings": {"input_mode": "object", "fill": "white", ...},
 "settings_hash": "1c5fb1146d",       // sha1 of the sorted settings JSON, first 10 hex
 "n_frames": 8,
 "frames": [
   {"index": 0, "R_rel_cam": [[1,0,0],[0,1,0],[0,0,1]], "confidence": 4.98, "extra": {...}},
   {"index": 1, "R_rel_cam": [[...]], "confidence": null}
 ],
 "meta": {...}                        // timings, memory, diagnostics; never read by score.py
}
```

`R_rel_cam[k]` is the object's rotation since frame 0, in the still camera's frame (OpenCV axes:
x right, y down, z forward). It maps a camera-frame vector fixed on the object at frame 0 to the
same vector at frame k, so it equals gt `R_rel_cam[k] = R_cam_obj[k] R_cam_obj[0]^T`, and also the
rotation block of gt `objcentric_cam_from_cam0[k]` (the camera motion an object-fixed reconstruction
reports, which is what VGGT's extrinsic is when it follows the object). A frame the method could not
estimate has `"R_rel_cam": null`. `confidence` is optional; `extra` is free per-frame detail that
`score.py` copies into its lines (the fused method puts its failure flag there).

Optional translation (VGGT files carry it; gyro and fused files do not). Each frame may also hold
`"t_rel_cam": [x, y, z]` (or null), and the file then has a top-level
`"translation": {"quantity": "t_rel_cam", "definition": ..., "units": ...}`. `t_rel_cam[k]` is the
translation of the same rigid motion: an object-fixed point at camera-frame position `p_0` in frame 0
is at `p_k = R_rel_cam[k] p_0 + t_rel_cam[k]` in frame k. It equals the translation block of gt
`objcentric_cam_from_cam0[k]` up to one unknown scale per file (VGGT's units are per call). Files
without the field are read exactly as before.

## 2. Scoring and what exactly is compared

For frame k, `score.py` re-anchors the estimate at frame 0 and compares it with the truth:

```
R_hat_k = R_pred[k] @ R_pred[0]^T        err_deg[k] = angle(R_hat_k^T @ R_rel_cam_true[k])
```

So `err_deg[k]` is the error of the relative rotation between frame 0 and frame k, measured in the
camera frame. The re-anchoring is a right-multiplication: it removes any rotation of the method's
world frame (VGGT's world is camera 0 only approximately, see section 4) and nothing else. A bad
frame 0 therefore shows up in every other frame's error; that is intended, because the scored
quantity is rotation since frame 0. Frame 0 scores 0 and is left out of the summaries.

Each result line holds: `scan_id, frame, t_s, true_turn_deg` (commanded cumulative turn),
`true_rel_angle_deg` (angle of the true R_rel_cam), `hand_coverage, err_deg, missing, method,
settings, settings_hash, confidence, extra, pred_frame0_offset_deg` (how far the method's own
frame 0 was from identity), `pred_file`. The printed summary (median, mean, p90, max, share within 3
and 10 degrees, and "usable" = every frame within 10 degrees and median within 3, from the project
spec) is computed by `run_summary()` from these lines only; `--from_results` recomputes it from a
results file, and the dry-run test checks the two give identical output.

**Position and full pose** (files with `t_rel_cam`). The translation is re-anchored the same way,
`t_hat_k = t_pred[k] - R_hat_k t_pred[0]`. The scored point is the gt object origin (the mesh's
bounding-box centre), true position `p_k = T_cam_obj[k][:3, 3]`. The prediction is given the true
frame-0 position `p_0` (the same frame-0 gauge as for rotation) and one scale `s` per file, fitted by
least squares over frames 1..N-1:

```
p_hat_k = R_hat_k p_0 + s t_hat_k          s = sum_k t_hat_k . (p_k - R_hat_k p_0) / sum_k |t_hat_k|^2
pos_err_mm[k] = |p_hat_k - p_k|            pos_err_frac[k] = pos_err / |p_k|   (camera-to-object distance)
add_mm[k] = mean over gt sample_points_obj of |R_hat_k q_0 + s t_hat_k - (R_k q + p_k)|   (q_0 = point in camera 0)
```

The scale uses ground truth: it is the best single number the file could be given, so the error is what
is left once the one thing VGGT cannot output (metric scale) is set optimally; `pos_err_frac` does not
depend on the units at all. `add_mm` is the ADD metric of 6D pose estimation (mean distance of model
points) and checks rotation and position together. Extra line fields: `pos_err_mm, pos_err_frac,
add_mm, add_frac, pos_scale_m_per_unit, pos_scale_n_frames, true_obj_dist_mm, true_obj_disp_mm`; the
summary adds their medians and maxima and prints a second table. Caution for the sim scans: the object
turns about its own centre, so the true centre never moves (`true_obj_disp_mm` is 0 to 1e-11 mm) and a
prediction of "no motion" scores zero position error there. `add_mm` is the informative number on
these scans; `pos_err_mm` becomes informative when the object also moves.

## 3. Gyro fusion (`fuse.py`)

**Integration.** Between consecutive frame times (`frame_times.csv`) the rate is linearly
interpolated at both ends and at every sample in between; each sub-interval uses its midpoint rate
through the exponential map, `Delta = prod exp((w_i + w_i+1)/2 * dt_i)`. Cumulative gyro rotation
since frame 0 is `G_0k`.

**The fixed mount rotation.** With `Y` = gyro frame to camera frame at frame 0 (unknown), the
object's rotation since frame 0 is `R_rel[k] = Y G_0k Y^T`. Which way the gyro is mounted on the
object cancels out; only `Y` matters. For every frame pair the camera says `A_ij = Z_i^T Z_j` and the
gyro says `B_ij = G_0i^T G_0j`, with `A_ij = Y B_ij Y^T` (rotation-only hand-eye, AX = XB). `Y` is
fitted inside RANSAC over pairs (2-pair samples, Kabsch on rotation vectors; inlier = pair residual
under 8 degrees), then refit on the inliers. Pairs with a gyro angle under 3 or over 160 degrees are
skipped (axis undefined, or sign ambiguous near 180).

**One-axis turns.** When every gyro increment turns about one axis `n` (the sweep's case; detected
when the second axis of the gyro rotation vectors is under 5% of the first), `Y` is fixed only up to
a twist about `n`: `Y` and `Y Rot(n, phi)` fit the data equally. The code sets the twist to zero
(smallest rotation taking the gyro axis to the camera axis) and records the free axis. This does not
hurt the prediction: for any rotation `G` about `n`, `Y Rot(n,phi) G Rot(n,phi)^T Y^T = Y G Y^T`,
because rotations about the same axis commute. The only parts of the gyro signal that do see the
twist are off-axis noise and bias; the twist rotates their direction but not their size, and the
bias estimate in the next step absorbs it exactly (`b -> Rot(n,phi)^T b`). The unit test shows a
73-degree twist changes predictions by 9.6e-15 degrees.

**When the calibration cannot be trusted.** The scan is flagged if fewer than 3 frames support the
fitted `Y`, or if a clearly different `Y` (turn axis mapped more than 30 degrees away) explains as many
pairs. The second case is real, not theoretical: at a 90-degree turn, a 180-degree symmetric flip
looks exactly like the same turn the other way round.

**Bias.** First estimated from rest samples (windows whose spread is within 2x the quietest windows'
and whose mean rate is under 5 deg/s; the simulator records 0.2 s of rest at each end), then
re-estimated jointly in the averaging below under a Gaussian prior (3 standard errors of the rest
mean, at least 0.05 deg/s; 2 deg/s when there are no rest samples) and a hard bound of 5 deg/s.

**Robust rotation averaging (IRLS on SO(3)).** Unknowns: `X_1..X_N-1` (X_0 = I is the gauge), the
bias `b`, and a small correction to `Y` (prior 10 degrees). Camera estimates are absolute
measurements `X_k ~ Z_k` (Cauchy loss, scale 3 degrees, sigma 2 degrees, optional confidence weight);
gyro increments are relative measurements `X_k+1 ~ X_k Y Delta_k(b) Y^T` (Cauchy loss, scale 2
degrees, sigma 0.25 degrees per interval). Gauss-Newton with right perturbations and exact SO(3)
Jacobians; weights recomputed every iteration; started from the gyro chain so bad camera frames start
as large residuals. The bias Jacobian of each increment is taken by finite differences.

**Failure detector.** Per frame, the angle between the camera estimate and the gyro-only prediction
`Y G_0k(b) Y^T` (final `Y`, `b`); flagged above `--flag_deg` (default 5). Written per frame into
`extra` as `disagreement_deg`, `flag`, plus `scan_flag`, `cam_weight`, `cam_residual_to_fused_deg`.

**Outputs.** `fused__<camera folder>/pred.json` and `gyro_obj__<camera folder>/pred.json` (gyro only:
mount from the hand-eye step, bias from rest samples). A gyro alone cannot report rotation in the
camera frame; it needs `Y` once per scan, so the gyro-only method borrows the camera for that one
step. `--oracle_gyro` also writes a gyro-only file using the true mount from gt.json, as a reference.

**Forearm gyro (`--mount fa`, a watch on the wrist).** The forearm turns about the same axis as the
object but only through part of the turn; the rest happens in the wrist joint (in the sim, the
`fa_w*` columns see `1 - wrist_share` of it). So the watch informs the object's rotation without
equalling it. The model is a partial prior:

```
object increment  ~  Y exp( log(forearm increment) / f ) Y^T        f = share of the turn the forearm sees
```

- `f` is fitted with `Y` in the hand-eye step: every RANSAC hypothesis gets its own `f`, the pair
  residual compares the camera with the scaled gyro, and the final `f` is a least-squares fit on the
  inlier pairs, i.e. on frames where camera and gyro agree under the model (the camera's noise is the
  regressed side: `1/f = sum a.Yb / sum |Yb|^2`). `--share` fixes it instead. `f` is then held fixed.
- The gyro term is loosened in proportion to each increment: sigma = `rel` x the scaled increment's
  angle (at least 0.25 deg), Cauchy scale 3 sigma. `rel` comes from the data: `f` is refit on the
  inlier pairs inside each half of the scan, and `rel = |f_first - f_second| / f`, at least 0.05 (0.2
  if a half has no inlier pair). A steady share gives a tight prior; a drifting share loosens it so the
  camera carries the angle. This assumes the share drifts smoothly; it is not tracked frame by frame.
- Failure detector: each camera frame against the fused estimate (`cam_residual_to_fused_deg`),
  because the forearm chain from frame 0 drifts whenever the share changes.
- Outputs: `fused_fa__<camera folder>/` (method `fused_forearm_partial[...]`) and `gyro_fa__<camera
  folder>/` (`gyro_fa_scaled[...]`, the scaled chain alone); `share_used` is in every frame's `extra`.
  `--oracle_gyro` uses the true forearm mount and `f = 1 - wrist_share` from gt.json.

## 4. Running VGGT (`run_vggt.py`)

### VGGT's output conventions, quoted from the source

Read from `third_party/vggt` at commit `a288dd0f14786c93483e45524328726ab7b1b4ce` (2026-05-18).

- Extrinsics direction. `README.md:121-122`:
  `# Extrinsic and intrinsic matrices, following OpenCV convention (camera from world)` /
  `extrinsic, intrinsic = pose_encoding_to_extri_intri(pose_enc, images.shape[-2:])`.
  `vggt/utils/pose_enc.py:88-89`: "In OpenCV coordinate system (x-right, y-down, z-forward),
  representing camera from world transformation." Quaternions, `vggt/utils/rotation.py:16`:
  "Quaternion Order: XYZW or say ijkr, scalar-last".
- First frame as world. Set by training, not enforced at inference.
  `training/train_utils/normalization.py:38`: "This function transforms the coordinate system to be
  centered at the first camera"; `:80` `first_cam_extrinsic_inv = closed_form_inverse_se3(extrinsics_homog[:, 0])`;
  `:82` `new_extrinsics = torch.matmul(extrinsics_homog, first_cam_extrinsic_inv.unsqueeze(1))  # (B,N,4,4)`.
  `vggt/models/aggregator.py:128`: "# Note: We have two camera tokens, one for the first frame and one
  for the rest". The camera head's output is not projected to identity for frame 0
  (`vggt/heads/camera_head.py:35` `quat_act: str = "linear",`), so frame 0 is near identity, not exactly.
- Intrinsics. `vggt/utils/pose_enc.py:96-97`: "(cx, cy) is the principal point, assumed to be at the
  center of the image (W/2, H/2)." and `:113-114, :118-119`:
  `fy = (H / 2.0) / torch.tan(fov_h / 2.0)`, `fx = (W / 2.0) / torch.tan(fov_w / 2.0)`,
  `intrinsics[..., 0, 2] = W / 2`, `intrinsics[..., 1, 2] = H / 2`. They are in pixels of the
  518-wide model input; `demo_colmap.py:168-169` rescales them for another resolution:
  `# rescale the intrinsic matrix from 518 to 1024` / `intrinsic[:, :2, :] *= scale`.
- Resizing to 518. `vggt/utils/load_fn.py:105`: `- "crop" (default): Sets width to 518px and center
  crops height if needed.`; `:135` `target_size = 518`; `:164` `new_width = target_size`;
  `:166` `new_height = round(height * (new_width / width) / 14) * 14`;
  `:169` `img = img.resize((new_width, new_height), Image.Resampling.BICUBIC)`;
  `:174-175` `start_y = (new_height - target_size) // 2` / `img = img[:, start_y : start_y + target_size, :]`.
  Pad mode, `:157-158` (largest side to 518, other side rounded to a multiple of 14) and `:188-190`
  `# Pad with white (value=1.0)` / `... mode="constant", value=1.0`.
  What this does to intrinsics: x is scaled by 518/W and y by new_h/H (not exactly equal, because of
  the rounding to 14: 640x480 becomes 518x392, scales 0.8094 and 0.8167), then the crop subtracts
  `start_y` from cy, or the pad adds the left/top padding. The principal point stays at the centre to
  within half a pixel, which is what VGGT assumes. The loader itself never returns intrinsics; the
  model predicts a field of view for the 518 image. Our 518x518 sim frames pass through unchanged.
- Pixel convention (for later bundle adjustment, not for rotations). `vggt/utils/geometry.py:107,110`:
  `u, v = np.meshgrid(np.arange(W), np.arange(H))`, `x_cam = (u - cu) * depth_map / fu` with
  `cu = W/2`: integer pixel indices against a centre at W/2, half a pixel off the sim's continuous
  convention (about 0.05 degrees at f = 555 px). Tracks and query points are in index units
  (`vggt/heads/track_modules/utils.py:143-145`, "0 corresponding to the center of the left-most image
  pixel"); `run_vggt.py` converts.

### Input modes and the segmenter

`--modes raw object object_hand object_crop`; `--fill white|black|gray|mean|R,G,B` (mean = mean
colour of the visible object in that frame). `object` keeps only object pixels; `object_hand` keeps
object and hand; `object_crop` is `object` re-aimed (below). Masks come from `inputs.Segmenter`;
`SimMaskSegmenter` reads the simulator's `mask/NNN.png`. A learned segmenter implements the same
`__call__(frame_index, rgb) -> {"object": bool HxW, "hand": bool HxW}` and is selected with
`--segmenter module:ClassName`. The real model path never reads gt poses; it reads intrinsics from
`gt.json["intrinsics"]` (a real capture needs the same field).

### The re-aimed crop and the conversion back

The crop is a virtual camera rotated about the camera centre so its optical axis passes through the
visible object's centroid, with no roll (its y axis stays closest to the original). The image is
warped by `H = K_v V K^-1` (`V` = virtual-from-original rotation, `K_v` with the principal point at
the crop centre and one focal length per scan, chosen so the largest view of the object spans 80% of
the crop). Because VGGT then sees virtual cameras, its re-anchored rotation is
`E_k = R_k R_0^T = V_k R_rel[k] V_0^T`, so `run_vggt.py` writes

```
R_rel[k] = V_k^T (R_k R_0^T) V_0          (R_k = extrinsic[k, :3, :3]; V = I in the other modes)
t_rel[k] = V_k^T (t_k - R_k R_0^T t_0)    (t_k = extrinsic[k, :3, 3]; model units)
```

Why the translation line holds in every mode: suppose the model's world is any similarity of (virtual)
camera 0, `X = s A p + b`, and its camera coordinates are `s` times the true ones. Then
`t_k - R_k R_0^T t_0 = s V_k t_rel[k]`: the world's rotation `A` and offset `b` cancel and only the
scale `s` is left. The virtual camera shares the original's optical centre, so undoing the crop is the
rotation `V_k^T` alone; its zoom changes no extrinsic.

### Position: what an object-centric reconstruction gives, and what it cannot

In the object-only modes the background is gone and the object is the only rigid thing in view, so
VGGT reports a camera orbiting a still object: `extrinsic[k]` is `objcentric_cam_from_cam0[k]` with
translation times one unknown `s`. The object's own motion in the still original camera follows
directly: an object-fixed point at `p_0` in frame 0 is at `p_k = R_rel[k] p_0 + t_rel[k]` in frame k.
So the object's track in the camera frame is recoverable up to one scale per scan once `p_0` is known
in the same units; VGGT's depth map for the object's pixels in frame 0 gives it, because training
divides depths, points and camera translations by the same number
(`training/train_utils/normalization.py:106-109`: `new_world_points = new_world_points / avg_scale...`,
`new_extrinsics[:, :, :3, 3] = new_extrinsics[:, :, :3, 3] / avg_scale...`, `new_depths = new_depths / avg_scale...`;
`:100-103`: `avg_scale` is the mean distance of the valid points from camera 0). What stays unobservable:

- **Metric scale.** One positive number per VGGT call. Without an outside scale (known object size, a
  depth sensor, the hand) positions are known only as fractions of the camera-to-object distance.
  Because training sets the mean point distance from camera 0 to 1, in the object-only modes one model
  unit is roughly the camera-to-object distance; this is a learned habit, not a guarantee.
- **Which point is "the object's position".** The gt origin is the mesh's bounding-box centre; a camera
  sees only surface. The scorer therefore gives the prediction the true `p_0`, as it does for frame 0's
  rotation; a deployed system would use, for example, the centroid of the object's depth points.
- **Camera motion against object motion.** The reconstruction gives the object relative to the camera
  only. The sim camera is still, so this is the object's motion; with a hand-held camera, splitting the
  two needs the background (raw mode) or another sensor.
- **Raw mode.** With the background visible, VGGT's cameras follow the background, so `R_rel` stays near
  identity and `t_rel` near zero: raw mode measures the camera, not the object (it is the control).

### Outputs, time and memory

Per scan and mode, `<out_root>/<scan_id>/<tag>/` (tag e.g. `vggt_object_crop_white`):
`pred.json` (confidence = median VGGT depth confidence over the object's pixels, a proxy: VGGT has no
per-camera confidence), `raw_outputs.npz` (`pose_enc, extrinsic, intrinsic, depth_conf` as returned,
`track, vis, track_conf, query_points_xy_index` with `--tracks N`, `depth` with `--save_depth`, plus
`V_virtual_from_orig, K_orig, K_model_input, H_model_from_orig, labels_model, R_rel_cam_pred,
model_wall_s, peak_gpu_mem_mib, total_wall_s`) and `inputs/NNN.png` (the exact images given to
VGGT's own loader). `pred.json` meta holds the model wall time (CUDA-synchronised, model call only),
peak and reserved GPU memory (`torch.cuda.max_memory_allocated` after a reset), preparation and total
time, whether it was the first call, and two checks run on the box: our loader copy against VGGT's
loader (max pixel difference) and our numpy pose decoding against VGGT's.

`--dry_run` replaces only the model call with `FakeVGGT`: ground truth in VGGT's own convention
(float32 pose encoding, decoded by a port of `pose_encoding_to_extri_intri`, a random 5-degree world
rotation so frame 0 is not identity, a random scale), with a rotation error of exactly
`--dry_noise_deg` on frames 1..N-1. So the scored error must equal the injected value. Its translation
keeps the object centre where it truly is in each original camera frame, plus an offset of exactly
`--dry_pos_noise_mm` in a random direction on frames 1..N-1 (as a model consistent with the images
would; the position error then does not depend on the rotation error). `raw_outputs.npz` also holds
`t_rel_cam_pred`.

### GPU box

`track/setup_gpu.sh` (not run here): clones VGGT at the pinned commit, makes `.venv-gpu` with torch
2.3.1/cu121 as VGGT pins it (or torch 2.7.1/cu128 on Blackwell, which 2.3.1 cannot run), `numpy<2`,
the rest of VGGT's requirements and scipy; makes a separate `.venv-sim` with `mujoco==4.1.0`; then
downloads **facebook/VGGT-1B-Commercial** with `HF_TOKEN` from the environment. The VGGT README
(line 36) names it as the only checkpoint licensed for commercial use; it is gated behind an approval
form, so the account must be approved first. `ALLOW_NONCOMMERCIAL=1` fetches the standard
facebook/VGGT-1B (CC-BY-NC-4.0) instead. It ends with the quick tests and one real call on the demo scan.

## 5. Test results (numbers as in `track/results/`)

**Math (`test_math.json`).** Constant-rate integration error 2.9e-14 deg; non-commuting two-axis rate,
100 Hz against 20 kHz, 0.0037 deg. Noise-free demo-scan gyro with the true mount reproduces gt
R_rel_cam to 2.4e-07 deg. Rest-sample bias on the demo scan: 48 samples, worst axis off by 0.048
deg/s (true bias 0.33 deg/s). Hand-eye, general motion with 3 of 12 frames corrupted: not degenerate,
mount error 0.76 deg, outlier frames' pair inlier share 0. Hand-eye, one-axis: degenerate detected,
turn axis off by 0.18 deg, predictions off by at most 0.37 deg, 73-degree twist changes predictions by
9.6e-15 deg. IRLS on a simulated one-axis turn with 0.5 deg/s bias and no rest samples: fused max
error 0.78 deg (camera max 71.2, gyro without bias correction 1.97), bias along the turn axis off by
0.048 deg/s, the two corrupted frames' weights 0.0018 and 0.0019. Pose encoding port, float32
round trip: 3.5e-06 deg.

**Re-aimed crop (`test_reaim.json`, demo scan, zoom 2.07x).** Marker centroids in the warped image
against markers projected through the virtual camera: 48 sightings, mean 0.167 px, max 0.370 px
(0.179 original pixels; the unwarped image gives 0.179). The 300 gt sample points (mesh vertices,
many on the silhouette edge) against the warped hand-free mask: largest distance outside 0.644
original pixels (the unwarped image's own floor is 0.893); 93.1% strictly inside vs 93.8% unwarped.
Object centroid maps to the crop centre to 1.3e-13 px. True rotations through the conversion: worst
round trip 4.3e-14 deg; skipping the `V` correction gives 0.93 deg, so the test can fail. Loader copy:
a blob lands where the intrinsics bookkeeping says to within 0.009 px for 640x480, 480x640 and
518x518 in crop and pad modes.

**Dry run (`dry_run_demo_scan_summary.json`).** All four modes, injected 1 and 2 degrees: scored
errors 1.000 and 2.000 degrees on every frame (largest deviation 2.5e-06 deg); frame 0 scores 0
although the fake's frame 0 is 5 degrees off identity. Fusing the 2-degree crop output with the gyro
gives median 0.482, max 0.671 deg (gyro only: median 1.073, max 1.257).
Position, all four modes: with no offset injected, the largest scored position error is 2.9e-05 mm
(fitted scale 0.4779 m per model unit, the fake's own). With 5 mm injected, every frame's error at the
fake's true scale is 5 mm to within 3.5e-05 mm; as scored, with the scale fitted to each file, the
errors are 4.010 to 5.496 mm, median 4.989 mm (the one fitted number absorbs a little of the offset;
the four modes agree to within 1.3e-04 mm). Negative check: crop mode with the virtual rotation left in gives
median 3.29 mm with nothing injected (6.56 mm with 5 mm injected).

**Real-model code path with stand-ins (`test_model_glue.json`).** `run_vggt.py` without `--dry_run`,
with torch and the vggt package replaced by stand-ins whose model returns ground truth plus 1.5
degrees, including the warm-up call, tracks and depth: all four modes score 1.5 degrees, largest
deviation 1.53e-06 deg; largest position error 3.6e-05 mm (no offset injected); time, memory and both
consistency checks are written.

**SYNTHETIC stand-in test of the fusion code (`SYNTHETIC_standin_fuse_test_demo_scan_summary.json`).**
Camera estimates made by corrupting ground truth: not VGGT, not a finding about VGGT. Demo scan,
50 seeds per row, 350 scored frames per row. Errors in degrees.

| Stand-in camera errors | camera only: median / max | gyro only: median / max | fused: median / max | usable scans (cam / gyro / fused) |
|---|---|---|---|---|
| noise 1 deg x (1 + coverage) | 2.203 / 6.234 | 0.877 / 2.889 | 0.583 / 2.484 | 47 / 50 / 50 |
| + gross errors, probability 0.5 x coverage | 2.669 / 118.629 | 1.082 / 3.476 | 0.779 / 3.021 | 10 / 50 / 50 |
| + gross 0.8 x coverage, 180-degree flips 0.15 | 4.118 / 180.000 | 1.182 / 179.343 | 1.068 / 179.443 | 1 / 45 / 46 |

Failure flags at 5 degrees: 4 of 350 clean frames flagged in the first row (largest clean
disagreement 6.54 deg); recall of gross frames 1.000 (second row) and 0.994 (third), with 0 false
flags on clean frames in the third. In the third row 3 scans (seeds 25, 31, 46) had an unsupported or
ambiguous calibration and are flagged; seed 31 has every camera frame corrupted and is the 179-degree
failure. On the other scans the fused max error is 4.521 deg. Gyro only with the true mount: median
0.130, max 0.192 deg. Fusion beats gyro only on average here, not on every scan.

## 6. Decisions the task left open

- "VGGT's frame 0 is identity by construction" is true only by training (quotes above), so both
  `run_vggt.py` and `score.py` re-anchor at frame 0, and the dry run tests it with a 5-degree offset.
- Gyro only needs the mount rotation from somewhere; it takes it from the hand-eye step (one use of
  the camera per scan), and `--oracle_gyro` gives the true-mount reference.
- "Sub-pixel agreement with the warped mask": mesh vertices sit on the silhouette edge, so about 6%
  fall just outside even the unwarped mask. The test measures sub-pixel distance to the mask and
  compares it with the unwarped floor, plus marker centroids, instead of an inside share.
- The 0.01-degree round trip is exact algebra (4.3e-14), so it only catches a wrong formula; the
  float32 path is covered by the dry run, and a negative check confirms the test can fail. On the
  demo scan the object sits near the image centre (largest virtual rotation 1.03 deg), so the
  correction is small there (0.93 deg); it grows with off-centre objects.
- VGGT has no camera confidence; `confidence` is the median depth confidence on the object.
- Real captures: in the three non-cropped modes VGGT assumes the principal point at the image centre;
  an off-centre one biases the rotation axis by about (offset / focal) radians. The re-aimed mode uses
  the true K and avoids it.
- Position alignment: one scale per file, least squares over frames 1..N-1 on the object-centre
  position (not on `t_rel` alone, so a model that keeps the object where the image shows it but turns it
  wrongly is not charged twice), with the true frame-0 position given. Frame pairs with their own scale
  were not used: they would hide scale drift within a call, which is a real error.
- Which point to score: the gt object origin (bounding-box centre) for `pos_err`, and the 300 gt
  sample points for `add`. In the sim scans the centre never moves, so `add` is the number to read.
- The dry-run fake keeps the object centre where the image shows it (plus the injected offset), so its
  rotation error does not leak into position. A model whose camera centres are right but orientations
  wrong would instead show a position error of about (rotation error in radians) x (distance).

## 7. Real video: HOT3D-Clips (`hot3d_to_scan.py`)

One scan per (clip, object) from the HOT3D-Clips `train_aria` split (the only split with ground truth),
under `data/hot3d_scans/<clip>_obj<bop id>_<name>/`, in the sim layout, so `run_vggt.py`, `fuse.py` and
`score.py` run on it unchanged. The converter's docstring quotes the HOT3D README and loader lines that fix
each transform's direction. What differs from the sim scans:

- Images: Aria RGB (stream 214-1) undistorted to a 1408 x 1408 pinhole camera (focal = the fisheye focal,
  principal point at the image centre) and turned upright (a quarter turn, same as `np.rot90(k=3)` in
  HOT3D's own `vis_clips.py`); gt is in that upright camera. Every 3rd clip frame (50 frames, 10 fps).
  The camera moves (it is on the head); position error is meaningful here.
- `mask/`: 0 = background, 2 = object (HOT3D `masks_modal`, SAM2-based). No hand label: HOT3D has no
  hand masks, so the object+hand input mode is not run.
- `hand_coverage` in gt.json is `1 - visibilities_modeled`: the share of the object hidden by anything HOT3D
  models (hands, other objects, the fisheye vignette), not by hands only. The score tables bin by it.
- `gyro.csv` is SIMULATED from the motion-capture poses (no real IMU data is used): obj_* on the object, fa_*
  on the wrist (UmeTrack wrist frame) of the hand closest to the object, NaN when no wrist averages within
  25 cm. Both are relative to the camera, i.e. an object or wrist gyro combined with the headset's own
  rotation, which is removed exactly (only the object/wrist sensor noise is added; the sim's bias and noise
  model and magnitudes). `gyro_world.csv` keeps the world-frame rates (head rotation not removed).
  The UmeTrack wrist frame turns with the palm, not the forearm, so it sees more of the object's turn than
  a watch would; the true share is saved per track (gt.json `hand.wrist_share`) and is not constant.
- Selection is by fixed rules, every object of every clip in listing order (see the docstring);
  `track/results_hot3d/selection.csv` lists every candidate and why it was rejected, `checks.csv` the
  converter checks (mesh render vs `masks_amodal` IoU; integrated gyro vs gt rotation).
- HOT3D licences: video and object annotations CC BY-SA 4.0, hand annotations CC BY-NC-SA 4.0, object
  models CC BY-SA with a no-sale clause. Research use; keep the data out of public places.
