# Camera-head labels for the pilot

Code: `train/labels.py`. Tests: `train/tests/run_all.py` (round trip below 1e-4 deg).

## What the model sees
The model sees the 50 re-aimed 336 x 336 crops of a clip, white outside the object. The object is the static world. This matches the evaluation (`track/run_vggt.py`, object_crop mode).

## Target
Frame k has true pose `T_cam_obj[k] = [R_k | t_k]` (object to original camera, OpenCV axes). The crop's camera is `V'_k = Rz(a_k) V_k`:
- `V_k` is `V_virtual_from_orig`;
- `a_k` is the in-plane augmentation angle (0 when the augmentation is off);
- `Rz` is a rotation about the optical axis.

VGGT's training normalises a scene so that camera 0 is the world (`normalize_camera_extrinsics_and_points_batch`: `E_k inv(E_0)`), with extrinsic = camera-from-world. With the object as the world, the camera-from-object transform of crop camera k is `[V'_k R_k | V'_k t_k]`. Normalised to camera 0:

```
E_k  = V'_k R_rel[k] V'_0^T,          R_rel[k] = R_k R_0^T   (frame 0: identity)
t'_k = V'_k (t_k - R_rel[k] t_0) / s  (frame 0: zero)
```

These go through VGGT's own `extri_intri_to_pose_encoding`:
- translation (3 numbers);
- quaternion from `mat_to_quat`, real part made non-negative;
- field of view from the crop intrinsics `K_336` at 336 x 336.

Every frame is in the loss, including frames with heavy finger cover. VGGT itself drops frames with fewer than 100 valid depth points; we do not, so the rotation term is present on every frame.

## Translation scale s
VGGT divides by the mean distance from camera 0 to the scene's valid 3D points. Here the valid points are the visible object surface, which is the same static surface in every frame. So s = the mean distance from camera 0 to the 300 `sample_points_obj` of the clip (`|R_0 p + t_0|`). If a clip has no points, s = `|t_0|`.

Two differences from VGGT's own s:
- we average over the whole sampled surface, not only the pixels visible in the chosen frames;
- we do not use depth maps. The difference is a few percent of the camera-to-object distance.

Translation is not scored (rotation is the judged quantity). It is kept so that the head's output stays in VGGT's convention.

## Back to the evaluation
`track/run_vggt.py` `extrinsics_to_R_rel_cam` computes `R_rel = V'_k^T (E_k E_0^T) V'_0`. This inverts the rotation part exactly. With augmentation the evaluation must use `V'` (with roll). Without augmentation, `V' = V`.

Test results, with 20 synthetic clips x 50 frames, random turns up to 180 deg and real re-aim matrices from `track/inputs.reaim_rotation`, going through VGGT's float32 pose encoding and back:
- without in-plane rotation: max error 1.6e-5 deg;
- with independent +-45 deg in-plane rotations per frame: max error 1.7e-5 deg.

## In-plane rotation augmentation
Rotating crop k by angle a about the optical axis is the same as using the camera `Rz(a) V_k`. Its pixels follow `H = K Rz(a) K^-1`:
- the image is resampled with `track/inputs.warp`, the crop maker's own sampler;
- areas outside the old crop are filled white;
- the mask uses nearest-neighbour resampling.

Each frame gets its own angle, frame 0 included; `E_0` stays the identity. A unit test checks that a projected 3D point lands where the warped image puts it (within 1 px).
