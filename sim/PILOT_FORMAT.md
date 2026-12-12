# R1-pilot training clips: on-disk format (pilot_v1)

Generator: `sim/make_pilot.py` (version string and settings hash in every clip). Fixed on 2026-12-12; any change is announced.

```
sim/out/pilot_v1/
  _generator.json            generator version, settings, settings_hash, sha256 of pilot_objects.json and pilot_stats.json
  manifest.jsonl             one JSON line per finished clip (see below); rebuilt from the clip folders with --rebuild_manifest
  train/<clip_id>/           1,000 clips, clip_id = train_0000 .. train_0999 (100 objects, 10 clips each)
  val/<clip_id>/             100 clips,   clip_id = val_0000 .. val_0099     (20 other objects, 5 clips each)
    crops_336/NNN.png        50 frames, RGB uint8 336 x 336: white-fill re-aimed object crop (see "Crop" below)
    masks_336/NNN.png        50 frames, uint8 336 x 336: 255 = visible object pixel in the crop, 0 = anything else
    full_518/NNN.png         8 frames (indices in clip.json "full_frames" = 0, 7, 14, 21, 28, 35, 42, 49): whole RGB frame, 518 x 518, no masking
    clip.json                labels (below)
```
NNN = frame index 000..049. A clip folder exists only when complete (written to a temp folder, then renamed).

## clip.json
- `clip_id`, `split` (train | val), `index`, `object` (GSO folder name), `texture_from` (GSO folder whose texture.png is worn; equals `object` when the texture matches), `texture_mismatch` (bool), `seed` (generator seed), `rng_key` ([seed, split code, index]), `generator_version`, `settings_hash`.
- `n_frames` = 50, `fps` = 30, `full_frames` = [0, 7, 14, 21, 28, 35, 42, 49].
- `K_full_518`: 3 x 3 intrinsics of the full 518 x 518 frame (same as G0's full-match arm: HOT3D lens, vertical field of view 98.2 deg).
- `crop`: the evaluation settings used (`mode` object_crop, `fill` white, `crop_size` 518, `crop_fill` 0.8, `crop_zoom` scan, `resize` 336 bicubic).
- `object_extent_m`, `object_scale` (uniform mesh scale applied), `sample_points_obj` (300 mesh points, object frame, metres; for ADD-type metrics).
- `frames`: list of 50, each with
  - `T_cam_obj`: 4 x 4, object-to-ORIGINAL-camera transform at frame k, OpenCV axes (x right, y down, z forward), metres. Same meaning as `T_cam_obj` in data/hot3d_scans/*/gt.json. The camera moves (head camera), so this is the camera of frame k.
  - `V_virtual_from_orig`: 3 x 3 rotation from the original camera of frame k to the re-aimed (virtual) camera that made the crop.
  - `K_336`: 3 x 3 intrinsics of the 336 x 336 crop (virtual camera), continuous pixel convention (top-left pixel centre = (0.5, 0.5)). A point p in original-camera coordinates lands at K_336 V p.
  - `hidden_share`: 1 - visible object pixels / hand-free object pixels in the full frame (same definition as `hand_coverage` in sim and HOT3D gt.json).
  - `turn_deg`: angle of R_rel_cam[k] = R_cam_obj[k] R_cam_obj[0]^T (true turn since frame 0, the scored quantity).
  - `object_px_visible_518`: visible object pixels in the full frame.

- Also present (informational, added while building; nothing above changed): `backdrop_id`, `lights`, `ambient`, `curl`, `light_probe` (object brightness per lighting attempt and the one kept), `timing_s` {render, light_probe, crop, write}, and per frame `crop_note` (set when a frame's object mask was empty and the previous centre was reused).

## Scoring convention (same as track/run_vggt.py)
Truth: R_rel_cam[k] = R_cam_obj[k] R_cam_obj[0]^T. A model that sees the crops returns camera rotations in the virtual cameras; with E_k = R_k R_0^T (re-anchored at frame 0), the prediction in original cameras is R_rel = V_k^T E_k V_0. Equivalently the target for a model working in crop cameras is E_k* = V_k R_rel_cam[k] V_0^T.

## Crop
The full frame is rendered at 518 x 518, then the evaluation code makes the crop: `track/inputs.py` plan_reaim (visible-object masks of all 50 frames, crop 518, fill 0.8, one focal length per clip) and prepare_frame (object_crop, white fill), then the 518 crop is resized to 336 x 336 with PIL bicubic, exactly as VGGT's load_and_preprocess_images_square(target_size=336) did in the 336 x 336 evaluation (tools/colab/res_driver.py). `masks_336` = inputs.resample_labels (nearest neighbour) of the 518 crop labels, object label only. K_336 = diag(336/518, 336/518, 1) K_virtual_518.

## manifest.jsonl (one line per clip)
`clip_id`, `split`, `index`, `object`, `texture_from`, `texture_mismatch`, `turn_deg_49`, `hidden_share_mean`, `object_side_px_median` (sqrt of visible object pixels, full 518 frame), `settings_hash`, `generator_version`, `path` (clip folder relative to sim/out/pilot_v1).
