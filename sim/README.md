# Turn-to-Scan simulated data (MuJoCo)

A still camera watches a right Shadow Hand (MuJoCo Menagerie) turn a Google Scanned Objects item that is rigidly attached to the palm. Motion is kinematic only: poses are set, then `mj_forward`, then render. No physics or friction.

**Setup (Mac):** `python3.12 -m venv .venv-sim && .venv-sim/bin/pip install mujoco==3.10.0 numpy pillow scipy`, then `.venv-sim/bin/python sim/fetch_assets.py`.
**Linux GPU box:** `pip install mujoco==4.1.0 numpy pillow scipy`. Use the metapackage, because `mujoco-core` alone has no `mujoco.Renderer`. `MUJOCO_GL=egl` is set automatically off macOS. The 4.1 path has not been run yet.

**Make and check a scan** (from the `vggt/` folder):
```
.venv-sim/bin/python sim/make_scan.py --object nips_box --views 8 --turn 30 --curl 1.0 --wrist_share 0.5 --light room --size 518x518 --seed 0 --out sim/out/demo_scan
.venv-sim/bin/python sim/check_scan.py sim/out/demo_scan
```
**Main flags:** `--object` (`nips_box` is richly textured, `white_mug` is plain, `pill_bottle` is near-symmetric, `mario_figure` is an irregular toy, `wooden_sheep` is matte with little texture, `gaming_mouse` is a corded mouse held upright as the nearest thing to a remote), `--views`, `--turn` (degrees between views), `--curl` (0 = open; 1 = each finger joint closes until it touches the object), `--wrist_share` (0..1), `--light room|object`, `--size 518x518|640x480`, `--seed` (gyro bias and noise), `--out`.
**Secondary flags:** `--axis vertical|horizontal`, `--phase` (rotates the grasp about the turn axis; 180 puts the back of the hand toward the camera), `--grip_shift` (slides the object along the turn axis, so less of it sits in the hand), `--grip_depth`, `--grip_spin`, `--cam_dist` (0.4-0.6 m), `--cam_elev`, `--fovy`, `--turn_rate`, `--speed_wobble`, `--wobble_cycles` (0 = the speed dips once per frame interval, so frames are even in time and in rotation; N > 0 = N slow-fast cycles over the whole scan, so frames are even in time but not in rotation), `--hide_hand` (hand posed but not rendered), `--gyro_bias_dps`, `--gyro_noise_dps`, `--hand_look skin|robot`.
**Add an object:** add one line to `OBJECTS` in `scene.py`, then rerun `fetch_assets.py`. An optional third entry such as `("x", 90)` turns the mesh by 90-degree steps first.
**Sweep:** `.venv-sim/bin/python sim/make_sweep.py` builds `sim/out/sweep_v1/` (add `--dry` to print the plan only; reruns skip finished scans).

**Outputs (one folder per scan):**
- `rgb/NNN.png`: RGB frames.
- `mask/NNN.png`: uint8 labels, 0 = background, 1 = hand (including forearm), 2 = object.
- `mask_objfree/NNN.png`: the object silhouette rendered with the hand hidden (255).
- `markers/NNN.png`: 6 marker spheres fixed to the object, rendered alone. Used only by `check_scan.py`.
- `gt.json`: config; MuJoCo version; intrinsics `fx, fy, cx, cy, K`; `cam_from_world`; turn axis in the camera frame; object frame, markers and sample points. Per frame: `t_s`, `turn_deg`, `T_cam_obj` (4x4), `R_rel_cam` (object rotation since frame 0, camera frame), `R_rel_obj` (same, object frame), `objcentric_cam_from_cam0` (camera motion an object-fixed reconstruction should report, frame 0 = identity), `T_cam_forearm`, `wrist_flex_deg`, `hand_coverage` (1 - visible object px / hand-free object px), `forearm_coverage` (the part of it hidden by the forearm or wrist).
- `gyro.csv`: 100 Hz turn rate in rad/s, computed analytically from the true motion, not from MuJoCo sensors. Columns are `t_s`, then `obj_w*` (mount fixed to the object) and `fa_w*` (mount fixed to the forearm, which misses the wrist's share). Measured columns include bias and noise; the `*_true` columns are noise-free. Each mount reports in its own body frame.
- `frame_times.csv`: frame timestamps on the same clock as the gyro, for alignment.
- `contact_sheet.png`: all frames, plus a mask overlay of frame 0.

**Camera convention:** OpenCV, with x right, y down, z forward. `T_cam_obj` maps object-frame points to camera points. The MuJoCo camera frame is converted with `R_wc = cam_xmat @ diag(1,-1,-1)`. Pixel coordinates are continuous: the centre of the top-left pixel is (0.5, 0.5), and `cx = W/2`, `cy = H/2`. Subtract 0.5 for OpenCV integer pixel centres. `fx = fy = (H/2) / tan(fovy/2)`. The object frame uses the OBJ file's axes (turned by `R_obj_from_file` in `gt.json`, identity unless set in `OBJECTS`), with its origin at the mesh bounding-box centre.

**Known limits:**
- **Joint limits are ignored.** A large `wrist_share` times the total turn bends the wrist beyond the Shadow Hand's range (flexion -40 to +28 degrees).
- **The forearm can block the view.** The forearm turns (1 - wrist_share) of the total turn around the object. Past about 180 degrees it swings to the camera side and can block the view. There is no regrasp model.
- **Coverage depends on the turn angle,** because the back of the hand faces the camera near 180 degrees. Per-scan coverage is set mainly by `--phase`, `--grip_shift` and `--curl`.
- **Fingers stop at the object's convex hull,** which fills the mug's opening and the gap inside its handle.
- **The hand is a robot hand,** the Shadow robot hand with skin-coloured materials rather than a human hand mesh.
- **Object lights also light the room.** With `light=object`, the lights move with the object, so the room lighting shifts as well. Room materials glow slightly to dampen this.
- **The gyro model is simple:** constant bias plus white noise only. It has no scale-factor error, misalignment or saturation. The rate ramps up and down in the 0.3 s just outside the first and last frames.
- **What the generator does not produce:** depth and lens distortion. Dense video for choosing views by sensor is `--views 60 --turn 3 --wobble_cycles 2`.
