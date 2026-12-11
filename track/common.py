"""Shared helpers for the tracking code: rotations, scan and prediction files, gyro integration.

numpy + scipy only (no torch), so everything here runs on the Mac and on the GPU box.
"""
import hashlib
import json
import os

import numpy as np
from scipy.spatial.transform import Rotation

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PRED_FORMAT = "track-pred/1"
QUANTITY = "R_rel_cam"
T_QUANTITY = "t_rel_cam"  # optional
TRANSLATION_DEF = ("translation of the same rigid transform as R_rel_cam: an object-fixed point at camera-frame "
                   "position p_0 in frame 0 is at p_k = R_rel_cam[k] p_0 + t_rel_cam[k] in frame k; equals the "
                   "translation block of gt objcentric_cam_from_cam0 up to one scale per file")


# ----------------------------------------------------------------------------- rotations
def hat(v):
    x, y, z = v
    return np.array([[0, -z, y], [z, 0, -x], [-y, x, 0.0]])


def exp(v):
    """Rotation vector(s) (..., 3) -> rotation matrix (..., 3, 3)."""
    v = np.asarray(v, float)
    return Rotation.from_rotvec(v.reshape(-1, 3)).as_matrix().reshape(v.shape[:-1] + (3, 3))


def log(R):
    """Rotation matrix (..., 3, 3) -> rotation vector (..., 3), angle in [0, pi]."""
    R = np.asarray(R, float)
    return Rotation.from_matrix(R.reshape(-1, 3, 3)).as_rotvec().reshape(R.shape[:-2] + (3,))


def angle_deg(R):
    """Geodesic angle of rotation(s) in degrees (accurate near 0, via quaternions)."""
    R = np.asarray(R, float)
    return np.degrees(Rotation.from_matrix(R.reshape(-1, 3, 3)).magnitude()).reshape(R.shape[:-2])


def angle_between_deg(A, B):
    """Geodesic distance between rotations A and B (degrees)."""
    return angle_deg(np.swapaxes(A, -1, -2) @ B)


def jr_inv(phi):
    """Inverse right Jacobian of SO(3) at rotation vector phi."""
    th = np.linalg.norm(phi)
    P = hat(phi)
    if th < 1e-6:
        return np.eye(3) + 0.5 * P + P @ P / 12.0
    return np.eye(3) + 0.5 * P + (1 / th**2 - (1 + np.cos(th)) / (2 * th * np.sin(th))) * P @ P


def nearest_rotation(M):
    U, _, Vt = np.linalg.svd(M)
    d = np.sign(np.linalg.det(U @ Vt))
    return U @ np.diag([1, 1, d]) @ Vt


def is_rotation(R, tol=1e-5):
    R = np.asarray(R, float)
    return R.shape == (3, 3) and np.abs(R @ R.T - np.eye(3)).max() < tol and abs(np.linalg.det(R) - 1) < tol


def rot_between(a, b):
    """Smallest rotation taking unit vector a onto unit vector b (no twist about b)."""
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    v = np.cross(a, b)
    s, c = np.linalg.norm(v), float(a @ b)
    if s < 1e-12:
        if c > 0:
            return np.eye(3)
        p = np.eye(3)[np.argmin(np.abs(a))]
        ax = np.cross(a, p)
        return exp(np.pi * ax / np.linalg.norm(ax))
    return exp(v / s * np.arctan2(s, c))


def random_unit(rng, n=None):
    v = rng.normal(size=(3,) if n is None else (n, 3))
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


# ----------------------------------------------------------------------------- scans
def load_gt(scan_dir):
    with open(os.path.join(scan_dir, "gt.json")) as f:
        return json.load(f)


def scan_id_for(scan_dir, scan_root=None):
    """Scan id = path relative to the scans root (default <project>/sim/out), else the folder name."""
    scan_dir = os.path.abspath(scan_dir)
    root = os.path.abspath(scan_root or os.path.join(PROJECT_ROOT, "sim", "out"))
    rel = os.path.relpath(scan_dir, root)
    return os.path.basename(scan_dir.rstrip("/")) if rel.startswith("..") else rel


def portable_path(path):
    """Path relative to the project root when inside it (so pred files move between machines)."""
    a = os.path.abspath(path)
    rel = os.path.relpath(a, PROJECT_ROOT)
    return a if rel.startswith("..") else rel


def resolve_path(path):
    return path if os.path.isabs(path) else os.path.join(PROJECT_ROOT, path)


def read_frame_times(scan_dir):
    a = np.genfromtxt(os.path.join(scan_dir, "frame_times.csv"), delimiter=",", names=True, dtype=None,
                      encoding="utf-8")
    a = np.atleast_1d(a)
    order = np.argsort(a["frame"])
    return np.asarray(a["t_s"], float)[order]


def read_gyro(scan_dir, mount="obj", noise_free=False):
    """Return (t[n], w[n,3]) in rad/s in the mount's own frame. noise_free=True reads the *_true columns
    (ground truth; only tests may use it)."""
    g = np.genfromtxt(os.path.join(scan_dir, "gyro.csv"), delimiter=",", names=True)
    sfx = "_true" if noise_free else ""
    return np.asarray(g["t_s"], float), np.stack([g[f"{mount}_w{a}{sfx}"] for a in "xyz"], 1)


# ----------------------------------------------------------------------------- gyro integration
def integrate_gyro(t, w, t0, t1, bias=None):
    """Body-frame rotation from time t0 to t1: R(t0)^T R(t1) for a body whose orientation obeys
    dR/dt = R [w - bias]x.  The rate is linearly interpolated at t0, t1 and every sample in between;
    each sub-interval uses the midpoint rate (average of its two end rates) through the exponential map:
    R = prod_i exp((w_i + w_{i+1})/2 * dt_i)."""
    if bias is None:
        bias = np.zeros(3)
    if t1 < t0:
        return integrate_gyro(t, w, t1, t0, bias).T
    inner = t[(t > t0) & (t < t1)]
    ts = np.concatenate([[t0], inner, [t1]])
    ws = np.stack([np.interp(ts, t, w[:, i]) for i in range(3)], 1) - bias
    steps = 0.5 * (ws[1:] + ws[:-1]) * np.diff(ts)[:, None]
    R = np.eye(3)
    for M in exp(steps):
        R = R @ M
    return R


def gyro_increments(t, w, frame_times, bias=None):
    """Delta_k = body rotation from frame k to frame k+1 (k = 0..N-2)."""
    return np.stack([integrate_gyro(t, w, frame_times[k], frame_times[k + 1], bias)
                     for k in range(len(frame_times) - 1)])


def chain(increments):
    """Cumulative G_0k = Delta_0 ... Delta_{k-1}, with G_00 = I."""
    G = [np.eye(3)]
    for D in increments:
        G.append(G[-1] @ D)
    return np.stack(G)


# ----------------------------------------------------------------------------- prediction files
def settings_key(settings):
    return json.dumps(settings, sort_keys=True, separators=(",", ":"))


def settings_hash(settings):
    return hashlib.sha1(settings_key(settings).encode()).hexdigest()[:10]


def write_pred(path, *, scan_dir, scan_id, method, settings, R_rel_cam, confidence=None, extras=None,
               meta=None, t_rel_cam=None, translation_units=None):
    """Write one pred.json. R_rel_cam: list of N rotations (or None for a frame the method could not
    estimate), frame k = estimated object rotation since frame 0, camera frame. Optional t_rel_cam: list of
    N 3-vectors (or None per frame), the translation of the same rigid transform (see TRANSLATION_DEF),
    in `translation_units` (one unknown scale per file for VGGT)."""
    frames = []
    for k, R in enumerate(R_rel_cam):
        if R is not None:
            R = np.asarray(R, float)
            if not is_rotation(R, 1e-4):
                raise ValueError(f"frame {k}: not a rotation matrix")
            R = nearest_rotation(R)
        fr = {"index": k, QUANTITY: None if R is None else R.tolist(),
              "confidence": None if confidence is None or confidence[k] is None else float(confidence[k])}
        if t_rel_cam is not None:
            fr[T_QUANTITY] = None if t_rel_cam[k] is None else np.asarray(t_rel_cam[k], float).tolist()
        if extras is not None and extras[k]:
            fr["extra"] = extras[k]
        frames.append(fr)
    doc = {"format": PRED_FORMAT, "quantity": QUANTITY,
           "quantity_definition": "object rotation since frame 0 in the (still) camera frame, OpenCV axes; "
                                  "maps camera-frame vectors fixed on the object at frame 0 to frame k; "
                                  "equals the rotation block of gt objcentric_cam_from_cam0",
           "scan_id": scan_id, "scan_dir": portable_path(scan_dir), "method": method, "settings": settings,
           "settings_hash": settings_hash(settings), "n_frames": len(frames), "frames": frames,
           "meta": meta or {}}
    if t_rel_cam is not None:
        doc["translation"] = {"quantity": T_QUANTITY, "definition": TRANSLATION_DEF,
                              "units": translation_units or "unknown (one scale per file)"}
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump(doc, f, indent=1, default=_json_default)
    return path


def read_pred(path):
    with open(path) as f:
        doc = json.load(f)
    if doc.get("format") != PRED_FORMAT or doc.get("quantity") != QUANTITY:
        raise ValueError(f"{path}: not a {PRED_FORMAT} file with quantity {QUANTITY}")
    return doc


def pred_rotations(doc):
    """(N,3,3) array with NaN for missing frames, and (N,) confidence array (NaN if absent)."""
    n = doc["n_frames"]
    R = np.full((n, 3, 3), np.nan)
    c = np.full(n, np.nan)
    for fr in doc["frames"]:
        if fr.get(QUANTITY) is not None:
            R[fr["index"]] = fr[QUANTITY]
        if fr.get("confidence") is not None:
            c[fr["index"]] = fr["confidence"]
    return R, c


def pred_translations(doc):
    """(N,3) array with NaN for missing frames, or None when the file has no translation."""
    if "translation" not in doc:
        return None
    t = np.full((doc["n_frames"], 3), np.nan)
    for fr in doc["frames"]:
        if fr.get(T_QUANTITY) is not None:
            t[fr["index"]] = fr[T_QUANTITY]
    return t


def _json_default(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    raise TypeError(type(o))


def dump_json(obj, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, default=_json_default)
