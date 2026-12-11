"""Turn HOT3D-Clips (clip, object) pairs into scan folders laid out like the simulated scans (sim/README.md),
so track/run_vggt.py, track/fuse.py and track/score.py run on them unchanged. Runs where the clips are (the GPU
runtime); needs opencv, trimesh and hand_tracking_toolkit (facebookresearch, commit 1aed960, installed with
--no-deps).

  python track/hot3d_to_scan.py --tar clip-001849.tar --out_root data/hot3d_scans \
      --models_dir object_models_eval [--sheets] [--selftest]

One scan per qualifying (clip, object): data/hot3d_scans/<clip>_obj<bop>_<name>/
  rgb/NNN.jpg      Aria RGB stream 214-1, every --stride-th clip frame, undistorted to a pinhole camera and
                   turned upright (JPEG q95; files are hard links into _clip_rgb/<clip>/, shared by the
                   clip's objects)
  mask/NNN.png     uint8 labels 0 = background, 2 = object (HOT3D masks_modal, undistorted with nearest
                   neighbour). There is no hand label: HOT3D has no hand masks.
  gt.json          sim layout: intrinsics, object sample points, per frame T_cam_obj, R_rel_cam, turn_deg,
                   hand_coverage, t_s (+ HOT3D extras)
  gyro.csv         SIMULATED 100 Hz gyros computed from the motion-capture poses (not a real sensor): obj_* on the
                   object, fa_* on the wrist of the holding hand, both relative to the camera (see "Gyro")
  gyro_world.csv   the same two gyros relative to the world (head motion not removed), same noise draws
  frame_times.csv  frame, t_s, rgb

What the source files mean (quoted from facebookresearch/hot3d hot3d/clips/README.md, commit af6ff7c):
  cameras.json  "`T_world_from_camera`: `translation_xyz`: Translation from camera to world.
                 `quaternion_wxyz`: Rotation from camera to world."
  objects.json  "`T_world_from_object`: `translation_xyz`: Translation from world to the object.
                 `quaternion_wxyz`: Rotation from world to the object."   (the words "from world to the object"
                 contradict the name; the loader code below settles it: object -> world)
                "`masks_modal`: ... obtained using the SAM2-based approach"; "`masks_amodal`: ... obtained by
                 rendering the 3D object models in the ground-truth poses and removing parts of the masks that
                 are overlapping with the vignette mask"; "`visibilities_modeled`: ... the fraction of the
                 projected surface area that is visible. These visibility scores reflect only occlusions by
                 modeled scene elements and the vignette mask."
  hands.json    the README lists `umetrack_pose.wrist_xform` as a 4x4 matrix; the files and the toolkit read
                 `umetrack_pose.T_world_from_wrist` {quaternion_wxyz, translation_xyz} instead
                 (hand_tracking_toolkit dataset.py decode_hand_pose:
                 `T_world_from_wrist = j[k]["umetrack_pose"]["T_world_from_wrist"]`).
Loader lines that fix each direction:
  camera.py from_json: `T_world_from_camera = math_utils.quat_trans_to_matrix(
        *js["T_world_from_camera"]["quaternion_wxyz"], *js["T_world_from_camera"]["translation_xyz"])`, passed
        as the model's T_world_from_eye; and `world_to_eye`: `math_utils.rotate_points(self.T_world_from_eye.T,
        v - self.T_world_from_eye[:3, 3])`, i.e. p_cam = R^T (p_world - t): the matrix maps camera -> world.
  vis_clips.py: `T = clip_util.se3_from_dict(instance["T_world_from_object"])` then
        `verts_in_w = (T[:3, :3] @ verts_in_m.T + T[:3, 3:]).T`: the matrix maps object (model) -> world.
  math_utils.quat_trans_to_matrix: `T[:3, :3] = Rotation.from_quat(np.array([x, y, z, w])).as_matrix()`
        for arguments (w, x, y, z, ...): quaternions are stored scalar first.
  camera.py docstring: "Right-handed coords following the OpenCV convention: `+X` and `+U` are to the right,
        `+Y` and `+V` are down. `+Z` is in front of camera plane"; window coordinates put "(0.0, 0.0) ... [at]
        the *center* of the pixel at `image[0,0]`".
  vis_clips.py: `image = np.rot90(image, k=3)` under "# Orient the image upright." (a quarter turn clockwise).
Hence T_cam_obj[k] = inv(T_world_from_camera[k]) @ T_world_from_object[k] (here with the upright camera and the
object origin moved to the mesh bounding-box centre, as in the sim).

Undistortion and the upright turn. The fisheye model is the toolkit's (camera.from_json, FISHEYE624). The output
is a pinhole camera of size --size x --size with focal length = the fisheye's focal (focal_scale 1, as in
clip_util.convert_to_pinhole_camera) and the principal point at the exact image centre (size/2 in the sim's
continuous convention). The upright camera is the Aria RGB camera turned about its optical axis:
    p_upright = R_UP @ p_aria,   R_UP = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
so upright pixel (row i, col j) shows what an un-turned pinhole image shows at (row size-1-j, col i), the same
as np.rot90(k=3). Each output pixel centre is cast as a ray, turned back with R_UP^T, and projected with the
fisheye model (cv2.remap, bilinear for RGB, nearest for masks). T_world_from_upright = T_world_from_camera @
[R_UP^T, 0; 0, 1].  --selftest compares one frame with the toolkit's own warp_image + np.rot90.

Gyro (SIMULATED). The object and wrist rotations relative to the camera, R_cam_obj(t) and R_cam_wrist(t), are
fitted with a rotation spline through all 150 clip frames (30 fps) and differentiated (central difference,
1 ms) to body-frame rates at 100 Hz. Relative to the camera because the camera moves here: what the scored
rotation R_rel_cam measures is object relative to camera, so a gyro on the object alone would also need the
headset's own gyro to be comparable; this models that pair with the head rotation removed exactly (only the
object/wrist sensor noise is added). gyro_world.csv keeps the world-frame rates for comparison. Noise: the
sim's model and default magnitudes (sim/make_scan.py parse_args: `--gyro_bias_dps` default 0.5, `--gyro_noise_dps`
default 0.1; model in Scan.write_gyro: constant per-axis bias ~ N(0, bias) and white noise ~ N(0, noise) per
sample, drawn in the order b_obj, b_fa, n_obj, n_fa from default_rng(seed)); seed = crc32(track id).
The wrist gyro goes in the fa_* columns (fuse.py --mount fa reads them). Holding hand = the hand whose UmeTrack
wrist stays closest to the object centre over the used frames; none if that mean distance exceeds
--max_wrist_dist_m (fa_* columns are then NaN). Note the UmeTrack wrist frame turns with the palm, not with the
forearm where a watch sits.

Selection (no hand-picking; every object of every clip is a candidate): the object's largest rotation away from
its frame-0 orientation, relative to the world, over all 150 frames >= --min_rot_deg; its modal mask present in
every used frame with a bounding box short side >= --min_bbox_px in the undistorted image; visibilities_modeled
defined in every used frame; its pose and the camera pose present in all 150 frames. Converter checks gate
the scan: (a) the mesh rendered with the gt pose into the undistorted upright image vs the undistorted
masks_amodal, median IoU over the used frames >= --iou_min; (b) the noise-free object gyro integrated between
frame times (common.integrate_gyro) reproduces the gt relative rotation to < --gyro_tol_deg at every used frame.
"""
import argparse
import csv
import io
import json
import os
import shutil
import sys
import tarfile
import zlib

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation, RotationSpline

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common as C  # noqa: E402

STREAM = "214-1"
R_UP = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
GYRO_RATE = 100.0
GYRO_BIAS_DPS = 0.5   # sim/make_scan.py parse_args default
GYRO_NOISE_DPS = 0.1  # sim/make_scan.py parse_args default
PIXEL_CONVENTION = ("continuous coords: pixel (i,j) spans [i,i+1)x[j,j+1), so the top-left pixel centre is "
                    "(0.5,0.5). For OpenCV integer-centre indexing use cx-0.5, cy-0.5.")
GYRO_COLS = ["t_s", "obj_wx", "obj_wy", "obj_wz", "fa_wx", "fa_wy", "fa_wz",
             "obj_wx_true", "obj_wy_true", "obj_wz_true", "fa_wx_true", "fa_wy_true", "fa_wz_true"]


# ----------------------------------------------------------------------------- small helpers
def se3_from_dict(d):
    """{quaternion_wxyz, translation_xyz} -> 4x4 (float64; scipy wants x, y, z, w)."""
    w, x, y, z = d["quaternion_wxyz"]
    T = np.eye(4)
    T[:3, :3] = Rotation.from_quat([x, y, z, w]).as_matrix()
    T[:3, 3] = d["translation_xyz"]
    return T


def inv_se3(T):
    Ti = np.eye(4)
    Ti[:3, :3] = T[:3, :3].T
    Ti[:3, 3] = -T[:3, :3].T @ T[:3, 3]
    return Ti


def decode_rle(m):
    """Vectorised clip_util.decode_binary_mask_rle: rle = [start_1based, length, start, length, ...]."""
    r = np.asarray(m["rle"], np.int64)
    n = m["height"] * m["width"]
    d = np.zeros(n + 1, np.int32)
    starts = r[0::2] - 1
    np.add.at(d, starts, 1)
    np.add.at(d, starts + r[1::2], -1)
    return (np.cumsum(d[:-1]) > 0).reshape(m["height"], m["width"])


def bbox_xywh(mask):
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    return [int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)]


def track_seed(track_id):
    return zlib.crc32(track_id.encode()) & 0x7FFFFFFF


# ----------------------------------------------------------------------------- camera
def fisheye_from_json(cam_json):
    from hand_tracking_toolkit import camera as htt_camera
    return htt_camera.from_json(cam_json)


def upright_K(size, f):
    return np.array([[f, 0.0, size / 2.0], [0.0, f, size / 2.0], [0.0, 0.0, 1.0]])


def upright_maps(fisheye, size, f):
    """cv2.remap maps (source pixel-centre coords) for the upright pinhole image."""
    jj, ii = np.meshgrid(np.arange(size), np.arange(size))
    d_up = np.stack([(jj + 0.5 - size / 2) / f, (ii + 0.5 - size / 2) / f, np.ones(jj.shape)], -1).reshape(-1, 3)
    d_orig = d_up @ R_UP  # rows: (R_UP^T d)^T = d^T R_UP
    w = fisheye.eye_to_window(d_orig).reshape(size, size, 2)
    return w[..., 0].astype(np.float32), w[..., 1].astype(np.float32)


def remap(img, maps, nearest=False):
    import cv2
    return cv2.remap(img, maps[0], maps[1], cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def selftest_undistort(fisheye, img, size, f, maps):
    """Max abs difference between our upright image and the toolkit's warp_image + np.rot90(k=3) with the same
    pinhole (principal point at the centre: size/2 - 0.5 in the toolkit's pixel-centre convention)."""
    from hand_tracking_toolkit import camera as htt_camera
    from hand_tracking_toolkit.dataset import warp_image
    pin = htt_camera.PinholePlaneCameraModel(width=size, height=size, f=[f, f], c=[size / 2 - 0.5, size / 2 - 0.5],
                                             distort_coeffs=[], T_world_from_eye=fisheye.T_world_from_eye)
    ref = np.rot90(warp_image(src_camera=fisheye, dst_camera=pin, src_image=img), k=3)
    ours = remap(img, maps)
    d = np.abs(ref.astype(int) - ours.astype(int))
    inner = d[8:-8, 8:-8]
    return {"max_abs_diff": int(d.max()), "mean_abs_diff": float(d.mean()), "inner_max_abs_diff": int(inner.max()),
            "share_pixels_diff_gt1": float((d > 1).mean())}


# ----------------------------------------------------------------------------- mesh
def load_mesh(path):
    import trimesh
    m = trimesh.load_mesh(path, process=True, merge_primitives=True, skip_materials=True)
    if hasattr(m, "to_geometry"):
        m = m.to_geometry()
    elif hasattr(m, "dump"):
        m = m.dump(concatenate=True)
    return np.asarray(m.vertices, float), np.asarray(m.faces, np.int64)


def render_silhouette(V_cam, F, K, size):
    """Union of the projected triangles (pixel inside = its centre inside a triangle). V_cam in the camera frame."""
    import cv2
    z = V_cam[:, 2]
    uv = V_cam[:, :2] / np.maximum(z, 1e-9)[:, None] * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]
    pts = np.round((uv - 0.5) * 16).astype(np.int64)  # OpenCV centre convention, 4 fractional bits
    ok = (z[F] > 1e-3).all(1)
    tri = pts[F[ok]]
    lim = 16 * 4 * size
    tri = tri[(np.abs(tri) < lim).all((1, 2))]
    sil = np.zeros((size, size), np.uint8)
    for t in tri.astype(np.int32):
        cv2.fillConvexPoly(sil, t, 1, lineType=cv2.LINE_8, shift=4)
    return sil.astype(bool)


def iou(a, b):
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else float("nan")


# ----------------------------------------------------------------------------- gyro
def body_rates(t_key, R_key, ts, h=1e-3):
    """Body-frame angular rate of a rotation spline through (t_key, R_key), sampled at ts (central differences)."""
    spl = RotationSpline(t_key, Rotation.from_matrix(R_key))
    lo = np.clip(ts - h, t_key[0], t_key[-1])
    hi = np.clip(ts + h, t_key[0], t_key[-1])
    Ra, Rb = spl(lo).as_matrix(), spl(hi).as_matrix()
    return C.log(np.swapaxes(Ra, -1, -2) @ Rb) / (hi - lo)[:, None]


def write_gyro_csv(path, ts, w_obj, w_fa, rng_seed):
    rng = np.random.default_rng(rng_seed)
    b_obj, b_fa = (np.radians(rng.normal(0, GYRO_BIAS_DPS, 3)) for _ in range(2))
    n_obj = np.radians(rng.normal(0, GYRO_NOISE_DPS, w_obj.shape))
    n_fa = np.radians(rng.normal(0, GYRO_NOISE_DPS, w_fa.shape))
    meas_obj, meas_fa = w_obj + b_obj + n_obj, w_fa + b_fa + n_fa
    with open(path, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(GYRO_COLS)
        for i, t in enumerate(ts):
            wr.writerow([f"{t:.4f}"] + [f"{v:.7f}" for v in (*meas_obj[i], *meas_fa[i], *w_obj[i], *w_fa[i])])
    return {"obj": b_obj.tolist(), "fa": b_fa.tolist()}, meas_obj


def path_share(G_a, G_b):
    """Sum of per-interval rotation angles of b over those of a (G_*: per-interval body increments)."""
    a, b = C.angle_deg(G_a), C.angle_deg(G_b)
    return float(b.sum() / a.sum()) if a.sum() > 1e-9 else float("nan"), a, b


# ----------------------------------------------------------------------------- one clip
def read_clip(tar):
    names = set(tar.getnames())
    n = 1 + max(int(x.split(".")[0]) for x in names if x.endswith(".info.json"))
    J = lambda k, s: json.load(tar.extractfile(f"{k:06d}.{s}.json")) if f"{k:06d}.{s}.json" in names else None
    return n, [J(k, "cameras") for k in range(n)], [J(k, "objects") for k in range(n)], \
        [J(k, "hands") for k in range(n)], [J(k, "info") for k in range(n)]


def object_instances(objs):
    """{instance key: (bop_id, name, uid)} over all frames; instances are matched by object_uid."""
    inst = {}
    for fo in objs:
        for bop, lst in (fo or {}).items():
            for x in lst:
                inst.setdefault(x["object_uid"], (int(bop), x["object_name"], x["object_uid"]))
    return inst


def find_instance(fo, uid):
    for lst in (fo or {}).values():
        for x in lst:
            if x["object_uid"] == uid:
                return x
    return None


def convert_clip(tar_path, out_root, models_dir, stride=3, size=1408, min_rot_deg=30.0, min_bbox_px=80,
                 max_wrist_dist_m=0.25, iou_min=0.85, gyro_tol_deg=0.5, sheets=False, selftest=False,
                 split="train_aria"):
    """Convert every object of one clip; returns (rows, info). rows: one dict per candidate (clip, object)."""
    clip = os.path.basename(tar_path).split(".tar")[0]
    tar = tarfile.open(tar_path)
    n, cams, objs, hands, infos = read_clip(tar)
    used = list(range(0, n, stride))
    info = {"clip": clip, "n_frames_clip": n, "used_clip_frames": used}
    # times (stream 214-1 image timestamps)
    t_ns = np.array([inf["image_timestamps_ns"][STREAM] for inf in infos], np.int64)
    t_all = (t_ns - t_ns[0]) / 1e9
    info["frame_dt_ms"] = [float(1e3 * np.diff(t_all).min()), float(1e3 * np.diff(t_all).max())]
    # cameras
    cam_ok = all(c is not None and STREAM in c for c in cams)
    rows = []
    insts = object_instances(objs)
    if not cam_ok:
        for uid, (bop, name, _) in insts.items():
            rows.append({"clip": clip, "track_id": f"{clip}_obj{bop:02d}_{name}", "object_bop_id": bop,
                         "object_name": name, "qualifies": False, "reasons": "camera pose missing in some frame"})
        return rows, info
    calib0 = cams[0][STREAM]["calibration"]
    info["calibration_constant"] = all(c[STREAM]["calibration"] == calib0 for c in cams)
    pp = np.array([c[STREAM]["calibration"]["projection_params"] for c in cams], float)
    info["calib_projection_params_max_abs_diff"] = float(np.abs(pp - pp[0]).max())  # frame 0's model is used
    fish = fisheye_from_json(cams[0][STREAM])
    f = float(fish.f[0])
    K = upright_K(size, f)
    maps = upright_maps(fish, size, f)
    T_w_cam = np.stack([se3_from_dict(c[STREAM]["T_world_from_camera"]) for c in cams])
    T_orig_from_up = np.eye(4)
    T_orig_from_up[:3, :3] = R_UP.T
    T_w_up = T_w_cam @ T_orig_from_up
    T_up_w = np.stack([inv_se3(T) for T in T_w_up])
    info["focal_px"] = f
    info["head_rotation_deg_max"] = float(C.angle_deg(T_w_up[0, :3, :3].T @ T_w_up[:, :3, :3]).max())
    # hands: UmeTrack wrists, present in all frames?
    wrists = {}
    for side in ("left", "right"):
        Ts = []
        for h in hands:
            x = (h or {}).get(side)
            Ts.append(se3_from_dict(x["umetrack_pose"]["T_world_from_wrist"]) if x and "umetrack_pose" in x else None)
        if all(T is not None for T in Ts):
            wrists[side] = np.stack(Ts)
    info["hands_present_all_frames"] = sorted(wrists)
    # images (used frames only), decoded lazily once
    rgb_up, sel_test = None, None
    mesh_cache = {}
    for uid, (bop, name, _) in sorted(insts.items(), key=lambda kv: (kv[1][0], kv[0])):
        same = [u for u, v in insts.items() if v[0] == bop]
        track_id = f"{clip}_obj{bop:02d}_{name}" + (f"_i{sorted(same).index(uid)}" if len(same) > 1 else "")
        row = {"clip": clip, "track_id": track_id, "object_bop_id": bop, "object_name": name, "object_uid": uid}
        reasons = []
        recs = [find_instance(fo, uid) for fo in objs]
        if any(r is None for r in recs):
            reasons.append(f"object pose missing in {sum(r is None for r in recs)} of {n} frames")
            row.update({"qualifies": False, "reasons": "; ".join(reasons)})
            rows.append(row)
            continue
        T_w_obj = np.stack([se3_from_dict(r["T_world_from_object"]) for r in recs])
        rot_world = C.angle_deg(T_w_obj[0, :3, :3].T @ T_w_obj[:, :3, :3])
        row["rot_world_max_deg"] = float(rot_world.max())
        if rot_world.max() < min_rot_deg:
            reasons.append(f"turns {rot_world.max():.1f} deg relative to the world (< {min_rot_deg:g})")
        vis = [r.get("visibilities_modeled", {}).get(STREAM) for r in recs]
        n_vis = int(sum(bool(v is not None and np.isfinite(v)) for v in (vis[k] for k in used)))
        row["frames_with_visibility"] = n_vis
        if n_vis < len(used):
            reasons.append(f"visibility missing in {len(used) - n_vis} of {len(used)} used frames")
        n_modal = sum(STREAM in recs[k].get("masks_modal", {}) for k in used)
        row["frames_with_modal_mask"] = int(n_modal)
        if n_modal < len(used):
            reasons.append(f"modal mask missing in {len(used) - n_modal} of {len(used)} used frames")
        if reasons:  # cheap rejections first; masks are only decoded for survivors
            row.update({"qualifies": False, "reasons": "; ".join(reasons)})
            rows.append(row)
            continue
        modal = [remap(decode_rle(recs[k]["masks_modal"][STREAM]).astype(np.uint8), maps, nearest=True) > 0
                 for k in used]
        boxes = [bbox_xywh(m) for m in modal]
        short = [min(b[2], b[3]) if b else 0 for b in boxes]
        row["bbox_short_min_px"] = int(min(short))
        row["object_px_min"] = int(min(m.sum() for m in modal))
        if min(short) < min_bbox_px:
            nbad = sum(s < min_bbox_px for s in short)
            reasons.append(f"mask box short side < {min_bbox_px} px (or mask empty after undistortion) in {nbad} "
                           f"of {len(used)} used frames (min {min(short)} px)")
        if reasons:
            row.update({"qualifies": False, "reasons": "; ".join(reasons)})
            rows.append(row)
            continue
        # ---------------- geometry
        mesh_path = os.path.join(models_dir, f"obj_{bop:06d}.glb")
        if bop not in mesh_cache:
            mesh_cache[bop] = load_mesh(mesh_path)
        Vm, Fm = mesh_cache[bop]
        lo, hi = Vm.min(0), Vm.max(0)
        c_m = (lo + hi) / 2
        T_shift = np.eye(4)
        T_shift[:3, 3] = c_m
        T_up_obj = T_up_w @ T_w_obj @ T_shift  # all clip frames; object origin = mesh bbox centre
        R_co = T_up_obj[:, :3, :3]
        # ---------------- check (a): rendered mesh vs undistorted amodal mask
        ious = []
        sils = []
        for j, k in enumerate(used):
            am = recs[k].get("masks_amodal", {}).get(STREAM)
            Vc = (Vm - c_m) @ T_up_obj[k, :3, :3].T + T_up_obj[k, :3, 3]
            sil = render_silhouette(Vc, Fm, K, size)
            sils.append(sil)
            if am is None:
                ious.append(float("nan"))
                continue
            amu = remap(decode_rle(am).astype(np.uint8), maps, nearest=True) > 0
            ious.append(iou(sil, amu))
        ious = np.array(ious)
        a_med = float(np.nanmedian(ious)) if np.isfinite(ious).any() else float("nan")
        a_pass = bool(np.isfinite(a_med) and a_med >= iou_min)
        # ---------------- gyro
        ts = np.arange(0.0, t_all[-1] + 1e-9, 1.0 / GYRO_RATE)
        w_obj = body_rates(t_all, R_co, ts)
        w_obj_world = body_rates(t_all, T_w_obj[:, :3, :3], ts)
        # holding hand
        p_obj_w = (T_w_obj @ T_shift)[:, :3, 3]
        dists = {s: float(np.mean(np.linalg.norm(W[used, :3, 3] - p_obj_w[used], axis=1))) for s, W in wrists.items()}
        hold = min(dists, key=dists.get) if dists else None
        hold_reason = None
        if hold is None:
            hold_reason = "no hand tracked in all frames"
        elif dists[hold] > max_wrist_dist_m:
            hold_reason = f"closest wrist averages {100 * dists[hold]:.1f} cm from the object (> {100 * max_wrist_dist_m:g} cm)"
            hold = None
        if hold:
            R_cwr = T_up_w[:, :3, :3] @ wrists[hold][:, :3, :3]
            w_fa = body_rates(t_all, R_cwr, ts)
            w_fa_world = body_rates(t_all, wrists[hold][:, :3, :3], ts)
        else:
            w_fa = np.full_like(w_obj, np.nan)
            w_fa_world = np.full_like(w_obj, np.nan)
        # ---------------- check (b): integrated noise-free object gyro vs gt relative rotation
        t_used = t_all[used]
        b_err = [float(C.angle_between_deg(C.integrate_gyro(ts, w_obj, 0.0, t_used[j]), R_co[0].T @ R_co[k]))
                 for j, k in enumerate(used)]
        b_err_world = [float(C.angle_between_deg(C.integrate_gyro(ts, w_obj_world, 0.0, t_used[j]),
                                                 T_w_obj[0, :3, :3].T @ T_w_obj[k, :3, :3])) for j, k in enumerate(used)]
        b_pass = bool(max(b_err) < gyro_tol_deg)
        wr_err = None
        if hold:
            wr_err = max(float(C.angle_between_deg(C.integrate_gyro(ts, w_fa, 0.0, t_used[j]), R_cwr[0].T @ R_cwr[k]))
                         for j, k in enumerate(used))
        # wrist share (camera-relative; per interval between used frames)
        share = None
        if hold:
            Go = np.stack([R_co[used[j]].T @ R_co[used[j + 1]] for j in range(len(used) - 1)])
            Gw = np.stack([R_cwr[used[j]].T @ R_cwr[used[j + 1]] for j in range(len(used) - 1)])
            s_all, a_o, a_w = path_share(Go, Gw)
            h = len(Go) // 2
            s1, s2 = a_w[:h].sum() / max(a_o[:h].sum(), 1e-9), a_w[h:].sum() / max(a_o[h:].sum(), 1e-9)
            win = 10  # 1 s windows of used-frame intervals
            ws = [float(a_w[i:i + win].sum() / a_o[i:i + win].sum()) for i in range(0, len(a_o) - win + 1, win)
                  if a_o[i:i + win].sum() >= 5.0]
            e_o = float(C.angle_deg(R_co[used[0]].T @ R_co[used[-1]]))
            e_w = float(C.angle_deg(R_cwr[used[0]].T @ R_cwr[used[-1]]))
            share = {"path_share": s_all, "first_half": float(s1), "second_half": float(s2),
                     "halves_rel_diff": float(abs(s1 - s2) / s_all) if s_all > 0 else None,
                     "window_shares_1s": ws, "endpoint_share": e_w / e_o if e_o > 1 else None,
                     "object_path_deg": float(a_o.sum()), "wrist_path_deg": float(a_w.sum()),
                     "definition": "wrist sensor's rotation relative to the camera over the object's, both summed "
                                   "over the intervals between used frames (path_share); 1 s windows with >= 5 deg "
                                   "object turn; endpoint_share = first-to-last-frame angles"}
        row.update({"qualifies": True, "reasons": "", "check_a_iou_median": a_med,
                    "check_a_iou_min": float(np.nanmin(ious)), "check_a_iou_p10": float(np.nanpercentile(ious, 10)),
                    "check_a_pass": a_pass, "check_b_max_err_deg": max(b_err), "check_b_pass": b_pass,
                    "check_b_world_max_err_deg": max(b_err_world), "check_b_wrist_max_err_deg": wr_err,
                    "holding_hand": hold, "holding_hand_reason": hold_reason,
                    "wrist_dist_cm_left": None if "left" not in dists else 100 * dists["left"],
                    "wrist_dist_cm_right": None if "right" not in dists else 100 * dists["right"],
                    "wrist_path_share": None if share is None else share["path_share"],
                    "hidden_mean": float(np.mean([1 - vis[k] for k in used])),
                    "hidden_max": float(np.max([1 - vis[k] for k in used])),
                    "rel_angle_max_deg": float(C.angle_deg(R_co[0].T @ R_co[used]).max()),
                    "head_rotation_max_deg": info["head_rotation_deg_max"]})
        if not (a_pass and b_pass):
            row["reasons"] = "; ".join(x for x in [
                None if a_pass else f"check (a) failed: median IoU {a_med:.3f} < {iou_min}",
                None if b_pass else f"check (b) failed: gyro error {max(b_err):.3f} deg"] if x)
        # ---------------- write the scan (only when both checks pass)
        if not (a_pass and b_pass):
            rows.append(row)
            continue
        if rgb_up is None:
            rgb_dir = os.path.join(out_root, "_clip_rgb", clip)
            os.makedirs(rgb_dir, exist_ok=True)
            rgb_up = []
            for j, k in enumerate(used):
                im = np.asarray(Image.open(io.BytesIO(tar.extractfile(f"{k:06d}.image_{STREAM}.jpg").read())).convert("RGB"))
                if selftest and j == 0:
                    sel_test = selftest_undistort(fish, im, size, f, maps)
                up = remap(im, maps)
                p = os.path.join(rgb_dir, f"{j:03d}.jpg")
                Image.fromarray(up).save(p, quality=95)
                rgb_up.append(p)
        sd = os.path.join(out_root, track_id)
        if os.path.exists(sd):
            shutil.rmtree(sd)
        os.makedirs(os.path.join(sd, "rgb"))
        os.makedirs(os.path.join(sd, "mask"))
        frames = []
        for j, k in enumerate(used):
            os.link(rgb_up[j], os.path.join(sd, "rgb", f"{j:03d}.jpg"))
            lab = np.zeros((size, size), np.uint8)
            lab[modal[j]] = 2
            Image.fromarray(lab).save(os.path.join(sd, "mask", f"{j:03d}.png"))
            T = T_up_obj[k]
            R_rel = R_co[k] @ R_co[used[0]].T
            fr = {"index": j, "clip_frame": k, "t_s": float(t_used[j]), "rgb": f"rgb/{j:03d}.jpg",
                  "mask": f"mask/{j:03d}.png", "T_cam_obj": T.tolist(), "R_rel_cam": R_rel.tolist(),
                  "objcentric_cam_from_cam0": (T @ inv_se3(T_up_obj[used[0]])).tolist(),
                  "turn_deg": float(C.angle_deg(R_rel)), "hand_coverage": float(1.0 - vis[k]),
                  "visibility_modeled": float(vis[k]),
                  "visibility_predicted": recs[k].get("visibilities_predicted", {}).get(STREAM),
                  "object_px": int(modal[j].sum()), "bbox_xywh": boxes[j], "iou_render_vs_amodal": float(ious[j]),
                  "T_cam_world": T_up_w[k].tolist()}
            if hold:
                fr["T_cam_wrist"] = (T_up_w[k] @ wrists[hold][k]).tolist()
            frames.append(fr)
        seed = track_seed(track_id)
        bias, meas_obj = write_gyro_csv(os.path.join(sd, "gyro.csv"), ts, w_obj, w_fa, seed)
        write_gyro_csv(os.path.join(sd, "gyro_world.csv"), ts, w_obj_world, w_fa_world, seed)
        b_noisy_last = float(C.angle_between_deg(C.integrate_gyro(ts, meas_obj, 0.0, t_used[-1]),
                                                 R_co[used[0]].T @ R_co[used[-1]]))
        row["check_b_noisy_last_err_deg"] = b_noisy_last
        with open(os.path.join(sd, "frame_times.csv"), "w", newline="") as fo:
            wr = csv.writer(fo)
            wr.writerow(["frame", "t_s", "rgb"])
            for fr in frames:
                wr.writerow([fr["index"], f"{fr['t_s']:.4f}", fr["rgb"]])
        rng = np.random.default_rng(0)
        idx = rng.choice(len(Vm), size=min(300, len(Vm)), replace=False)
        gt = {
            "generator": "track/hot3d_to_scan.py",
            "source": {"dataset": "HOT3D-Clips (huggingface.co/datasets/bop-benchmark/hot3d)", "split": split,
                       "clip": clip, "stream": STREAM, "object_bop_id": bop, "object_name": name, "object_uid": uid,
                       "sequence_id": infos[0].get("sequence_id"), "participant_id": infos[0].get("participant_id"),
                       "license": "HOT3D: video and object annotations CC BY-SA 4.0, hand annotations CC BY-NC-SA "
                                  "4.0, object models CC BY-SA with a no-sale clause. Research use; do not publish."},
            "config": {"frame_stride": stride, "n_frames": len(used), "image_size_px": size, "focal_px": f,
                       "min_rot_deg": min_rot_deg, "min_bbox_px": min_bbox_px, "max_wrist_dist_m": max_wrist_dist_m,
                       "gyro_rate": GYRO_RATE, "gyro_bias_dps": GYRO_BIAS_DPS, "gyro_noise_dps": GYRO_NOISE_DPS,
                       "seed": seed, "wrist_share": None},
            "image_size": {"width": size, "height": size},
            "intrinsics": {"fx": f, "fy": f, "cx": size / 2, "cy": size / 2, "K": K.tolist(),
                           "pixel_convention": PIXEL_CONVENTION},
            "camera": {"convention": "OpenCV: x right, y down, z forward. Aria RGB camera (stream 214-1) undistorted "
                                     "to a pinhole (focal = fisheye focal, principal point at the image centre) and "
                                     "turned upright: p_upright = R_upright_from_aria @ p_aria (same as np.rot90(k=3) "
                                     "of the image). The camera MOVES (head-mounted); frames[k].T_cam_world gives it.",
                       "R_upright_from_aria": R_UP.tolist(), "moves": True,
                       "head_rotation_max_deg": info["head_rotation_deg_max"]},
            "object": {"key": name, "bop_id": bop, "mesh": f"object_models_eval/obj_{bop:06d}.glb",
                       "frame": "HOT3D model frame with the origin moved to the mesh bounding-box centre "
                                "(p_obj = p_model - bbox_centre_in_model)",
                       "bbox_centre_in_model_m": c_m.tolist(), "extent_m": (hi - lo).tolist(),
                       "sample_points_obj": (Vm[idx] - c_m).tolist()},
            "hand": {"holding_hand": hold, "reason_if_none": hold_reason,
                     "mean_wrist_dist_m": {s: d for s, d in dists.items()},
                     "wrist_frame": "UmeTrack T_world_from_wrist (turns with the palm, not the forearm)",
                     "wrist_share": share},
            "masks": {"mask": "uint8 labels 0=background 2=object (HOT3D masks_modal, SAM2-based, undistorted with "
                              "nearest neighbour); no hand label: HOT3D has no hand masks",
                      "hand_coverage": "1 - visibilities_modeled[214-1]: share of the object's projected surface "
                                       "hidden by anything HOT3D models (hands, other objects, the fisheye "
                                       "vignette); not hands only"},
            "gyro": {"SIMULATED": "computed from motion-capture poses; not a real sensor",
                     "rate_hz": GYRO_RATE, "units": "rad/s, in the mount's own body frame",
                     "reference": "relative to the camera (head rotation removed exactly): gyro.csv; relative to "
                                  "the world: gyro_world.csv (same noise draws)",
                     "mounts": {"obj": "object body frame (origin = mesh bbox centre)",
                                "fa": f"UmeTrack wrist frame of the {hold} hand" if hold else "none (NaN)"},
                     "columns": "obj_*/fa_* = true + bias + white noise; *_true = noise-free rate",
                     "noise_model": "sim/make_scan.py Scan.write_gyro: per-axis constant bias ~ N(0, gyro_bias_dps), "
                                    "white noise ~ N(0, gyro_noise_dps) per sample; seed = crc32(track id)",
                     "bias_rad_s": bias, "noise_std_dps": GYRO_NOISE_DPS,
                     "interpolation": "rotation spline (scipy RotationSpline) through all 150 clip frames, body rate "
                                      "by central difference (1 ms)"},
            "checks": {"a_iou_render_vs_amodal_median": a_med, "a_pass": a_pass, "b_max_err_deg": max(b_err),
                       "b_pass": b_pass, "b_world_max_err_deg": max(b_err_world), "b_wrist_max_err_deg": wr_err,
                       "b_noisy_last_frame_err_deg": b_noisy_last},
            "frames": frames,
        }
        with open(os.path.join(sd, "gt.json"), "w") as fo:
            json.dump(gt, fo, indent=1)
        if sheets:
            contact_sheet(sd, gt, frames, Vm - c_m, sils, os.path.join(out_root, "_sheets", f"{track_id}.jpg"))
        rows.append(row)
    if sel_test is not None:
        info["selftest_undistort"] = sel_test
    return rows, info


# ----------------------------------------------------------------------------- contact sheet
def contact_sheet(sd, gt, frames, P_obj, sils, out_path, n_tiles=12, tile=352):
    import cv2
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    K = np.array(gt["intrinsics"]["K"])
    size = gt["image_size"]["width"]
    s = tile / size
    sel = np.linspace(0, len(frames) - 1, n_tiles).round().astype(int)
    L = 0.5 * max(gt["object"]["extent_m"])
    tiles = []
    for j in sel:
        fr = frames[j]
        im = np.asarray(Image.open(os.path.join(sd, fr["rgb"])).convert("RGB"))
        im = cv2.resize(im, (tile, tile), interpolation=cv2.INTER_AREA)
        lab = np.asarray(Image.open(os.path.join(sd, fr["mask"])))
        for m, col in ((lab == 2, (40, 230, 60)), (sils[j], (255, 220, 0))):
            ms = cv2.resize(m.astype(np.uint8), (tile, tile), interpolation=cv2.INTER_NEAREST)
            cs = cv2.findContours(ms, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
            im = cv2.drawContours(np.ascontiguousarray(im), cs, -1, col, 1, cv2.LINE_AA)
        T = np.array(fr["T_cam_obj"])
        pts = np.array([[0, 0, 0], [L, 0, 0], [0, L, 0], [0, 0, L]]) @ T[:3, :3].T + T[:3, 3]
        uv = (pts[:, :2] / pts[:, 2:3] * [K[0, 0], K[1, 1]] + K[:2, 2]) * s
        o = tuple(int(v) for v in uv[0])
        for a, col in zip(range(1, 4), ((255, 40, 40), (40, 255, 40), (60, 120, 255))):
            cv2.line(im, o, tuple(int(v) for v in uv[a]), col, 2, cv2.LINE_AA)
        im = Image.fromarray(im)
        d = ImageDraw.Draw(im)
        d.rectangle([0, 0, tile, 18], fill=(0, 0, 0))
        d.text((3, 3), f"#{j} t={fr['t_s']:.1f}s rot {fr['turn_deg']:.0f} hid {fr['hand_coverage']:.2f} "
                       f"IoU {fr['iou_render_vs_amodal']:.2f}", fill=(255, 255, 255))
        tiles.append(im)
    cols = 4
    rows = int(np.ceil(len(tiles) / cols))
    sheet = Image.new("RGB", (cols * tile, rows * tile + 22), (255, 255, 255))
    d = ImageDraw.Draw(sheet)
    src = gt["source"]
    d.text((4, 4), f"{src['clip']} {src['object_name']}  green = modal mask, yellow = mesh in gt pose, axes x/y/z = "
                   f"red/green/blue; holding hand {gt['hand']['holding_hand']}", fill=(0, 0, 0))
    for i, t in enumerate(tiles):
        sheet.paste(t, ((i % cols) * tile, 22 + (i // cols) * tile))
    sheet.save(out_path, quality=90)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tar", nargs="+", required=True, help="HOT3D-Clips clip-XXXXXX.tar files")
    p.add_argument("--out_root", required=True)
    p.add_argument("--models_dir", required=True, help="object_models_eval folder (obj_XXXXXX.glb)")
    p.add_argument("--split", default="train_aria")
    p.add_argument("--stride", type=int, default=3, help="use every stride-th clip frame")
    p.add_argument("--size", type=int, default=1408, help="undistorted image side (px)")
    p.add_argument("--min_rot_deg", type=float, default=30.0)
    p.add_argument("--min_bbox_px", type=int, default=80)
    p.add_argument("--max_wrist_dist_m", type=float, default=0.25)
    p.add_argument("--iou_min", type=float, default=0.85)
    p.add_argument("--gyro_tol_deg", type=float, default=0.5)
    p.add_argument("--sheets", action="store_true", help="contact sheet per written scan (out_root/_sheets)")
    p.add_argument("--selftest", action="store_true", help="compare the undistortion with the toolkit's")
    p.add_argument("--rows_out", default=None, help="append the per-object rows here (jsonl)")
    a = p.parse_args(argv)
    for t in a.tar:
        rows, info = convert_clip(t, a.out_root, a.models_dir, a.stride, a.size, a.min_rot_deg, a.min_bbox_px,
                                  a.max_wrist_dist_m, a.iou_min, a.gyro_tol_deg, a.sheets, a.selftest, a.split)
        print(json.dumps(info))
        for r in rows:
            print(json.dumps(r))
        if a.rows_out:
            with open(a.rows_out, "a") as f:
                for r in rows:
                    f.write(json.dumps({**r, "clip_info": info}) + "\n")


if __name__ == "__main__":
    main()
