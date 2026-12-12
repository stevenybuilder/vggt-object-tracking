"""R1-pilot training clips: generator (format: sim/PILOT_FORMAT.md).

  .venv-sim/bin/python sim/make_pilot.py objects                 # once: draw + fetch + load-test the 120 GSO objects
  .venv-sim/bin/python sim/make_pilot.py backgrounds [--fetch all|used:N|none]   # once: fix the photo list; fetch
  .venv-sim/bin/python sim/make_pilot.py render [--shard i/N] [--only train_0000 val_0003] [--debug_dir D]
  .venv-sim/bin/python sim/make_pilot.py manifest                # rebuild manifest.jsonl from the clip folders

G0's full-match arm (sim/make_g0.py arm E) with the pilot's draws: per clip, from rng([seed, split code, index]):
camera-relative object rotation R_rel_cam[k] = exp(theta_k n_k) (axis n_0 uniform on the sphere, drifting smoothly;
theta at frames 10/20/30/40/49 drawn through a Gaussian copula from HOT3D dev quantiles and rank correlations, PCHIP in
between, so turn since frame 0 is exactly theta_k); head-camera rotation and translation the same way; object direction
and distance in the camera the same way; object side in px and distance from HOT3D per-track quantiles (mesh scaled
uniformly to give that side); uniform random object orientation at frame 0; palm placed on the object side that faces
away from the camera on average over the clip; random curl, lights, photo background; 30 % of clips wear another
object's texture. Rendering: MuJoCo (make_scan.Scan, --path motion), then the evaluation crop code (track/inputs.py)
at 518, then PIL bicubic to 336 (as res_driver.py's 336 x 336 run). Only sim/pilot_stats.json comes from HOT3D."""
import os
import sys

os.environ.setdefault("MUJOCO_GL", "cgl" if sys.platform == "darwin" else "egl")
import argparse
import contextlib
import hashlib
import io
import json
import shutil
import subprocess
import time

import numpy as np
from PIL import Image
from scipy.interpolate import PchipInterpolator
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation as Rot
from scipy.stats import norm

SIM = os.path.dirname(os.path.abspath(__file__))
P = os.path.dirname(SIM)
sys.path[:0] = [SIM, os.path.join(P, "track")]
import scene as S  # noqa: E402

VERSION = "pilot_v1.0"
OUT = os.path.join(SIM, "out", "pilot_v1")
OBJ_FILE = os.path.join(SIM, "pilot_objects.json")
BG_FILE = os.path.join(SIM, "pilot_backgrounds.json")
STATS_FILE = os.path.join(SIM, "pilot_stats.json")
ATTR_FILE = os.path.join(SIM, "PILOT_GSO_ATTRIBUTION.txt")
BG_DIR = os.path.join(S.ASSETS, "backdrops_pilot")
SPLITS = {"train": (0, 1000, 100), "val": (1, 100, 20)}   # code, clips, objects
SEED = 20261212
KN = [0, 10, 20, 30, 40, 49]
N_FRAMES, FPS, SIZE, CROP = 50, 30.0, 518, 336
HOT3D_FOCAL, HOT3D_PX = 609.8469848632812, 1408          # data/hot3d_scans intrinsics; G0 arm E used this lens
FOVY = float(np.degrees(2 * np.arctan((HOT3D_PX / 2) / HOT3D_FOCAL)))
FOCAL = (SIZE / 2) / np.tan(np.radians(FOVY) / 2)
FULL_FRAMES = [int(round(x)) for x in np.linspace(0, N_FRAMES - 1, 8)]
PROBE_FRAMES = [0, 24, 49]
SETTINGS = {"version": VERSION, "n_frames": N_FRAMES, "fps": FPS, "size": SIZE, "fovy_deg": FOVY, "crop_out": CROP,
            "crop": {"mode": "object_crop", "fill": "white", "crop_size": 518, "crop_fill": 0.8, "crop_zoom": "scan",
                     "resize": "PIL bicubic 518 -> 336"},
            "texture_mismatch_p": 0.3, "curl": [0.3, 1.0], "grip_shift_m": 0.01, "palm_jitter_deg": 60,
            "extent_clamp_m": [0.04, 0.30], "max_off_axis_deg": 42.0, "turn_cap_deg": 179.5,
            "lights": {"n": [1, 3], "dist_m": [0.6, 1.5], "key": [0.8, 1.9], "fill": [0.25, 0.8],
                       "ambient": [0.4, 0.8], "max_diffuse": 2.5, "max_ambient": 1.0},
            "axis_gamma_object": 1.7, "axis_gamma_head": 1.2,
            "cam_elev_deg": 10.0, "wrist_share": 0.5, "full_frames": FULL_FRAMES, "seed": SEED}
EXCLUDE = ["cheez", "domino", "sugar", "soup", "mustard", "french", "starkist", "tuna", "jell", "pudding", "gelatin",
           "spam", "potted", "master_chef", "maxwell", "clorox", "bleach", "scrub", "windex", "pitcher", "rubik",
           "duplo", "drill", "padlock", "clamp", "scissor", "marker", "spatula", "skillet", "parmesan", "bbq",
           "barbecue", "ranch", "tomato_sauce", "juice", "milk", "ycb", "hot3d"]
CATS = [("shoe", ["shoe", "sneaker", "boot", "slipper", "sandal", "runner", "loafer", "moccasin", "oxford", "clog",
                  "mens_", "womens_", "trainer", "reebok", "asics", "adipure", "samba", "tieks", "ghost_",
                  "glycerin", "pureconnect", "d_rose", "nike", "saucony", "sperry", "crocs", "court_", "11pro",
                  "tory_burch", "reef_"]),
        ("toy / figure", ["toy", "figure", "lego", "puzzle", "doll", "plush", "animal", "dinosaur", "truck", "car_",
                          "train", "block", "game", "playset", "fisher_price", "sorting", "stacking", "schleich",
                          "vtech", "dino", "airplane", "boat", "helicopter", "elephant", "pony", "wiggle", "rescue",
                          "baby_car", "spongebob", "nintendo", "mosaic", "jungle", "ladybug", "twist_shape"]),
        ("bottle / jar / can", ["bottle", "jar", "_can", "can_", "spray", "tube", "lotion", "shampoo", "vitamin",
                                "supplement", "pill", "capsule", "tablet", "_ct", "softgel", "creatine", "krill",
                                "lactoferrin", "isorich", "perricone", "perricoen", "pomegranate"]),
        ("kitchen / tableware", ["mug", "cup", "bowl", "plate", "pan", "pot", "kettle", "dish", "utensil", "tray",
                                 "container", "lid", "teapot", "glass"]),
        ("electronics", ["mouse", "keyboard", "headphone", "camera", "phone", "speaker", "charger", "cable",
                         "remote", "router", "printer", "ink", "toner", "cartridge", "hdmi", "usb"]),
        ("box / package", ["box", "pack", "cereal", "candy", "snack", "bar", "kit", "set", "case", "carton", "bag",
                           "book", "dvd", "cd_", "box"])]


def category(name):
    n = name.lower()
    for c, kws in CATS:
        if any(k in n for k in kws):
            return c
    return "other"


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def settings_hash():
    d = dict(SETTINGS, objects_sha256=sha(OBJ_FILE), stats_sha256=sha(STATS_FILE),
             backgrounds_sha256=sha(BG_FILE) if os.path.exists(BG_FILE) else None)
    return hashlib.sha1(json.dumps(d, sort_keys=True).encode()).hexdigest()[:10], d


# ------------------------------------------------------------------------------------------------ object list
def gso_git():
    return os.path.join(S.ASSETS, "gso")


def catalogue():
    r = subprocess.run(["git", "ls-tree", "--name-only", "HEAD", "models/"], cwd=gso_git(), capture_output=True,
                       text=True, check=True)
    return sorted(os.path.basename(x) for x in r.stdout.split())


def load_test(name):
    """None if the mesh and texture load in MuJoCo and the mesh is a usable solid, else the reason."""
    import mujoco
    d = os.path.join(S.GSO_DIR, name)
    for f in ("model.obj", "texture.png"):
        if not os.path.exists(os.path.join(d, f)):
            return f"missing {f}"
    try:
        v = S.read_obj_vertices(os.path.join(d, "model.obj"))
        ext = v.max(0) - v.min(0)
        if len(v) < 50 or ext.min() < 0.003 or ext.max() > 1.0:
            return f"extent {np.round(ext, 4).tolist()} m or {len(v)} vertices"
        xml = (f'<mujoco><asset><texture name="t" type="2d" file="{d}/texture.png"/><material name="m" texture="t"/>'
               f'<mesh name="o" file="{d}/model.obj"/></asset><worldbody><geom type="mesh" mesh="o" material="m"/>'
               f'</worldbody></mujoco>')
        mujoco.MjModel.from_xml_string(xml)
    except Exception as ex:
        return repr(ex)[:200]
    return None


def cmd_objects(o):
    import fetch_assets as FA
    names = catalogue()
    excl = [n for n in names if any(k in n.lower() for k in EXCLUDE)]
    pool = [n for n in names if n not in excl]
    order = [pool[i] for i in np.random.default_rng(o.seed).permutation(len(pool))]
    need = sum(v[2] for v in SPLITS.values())
    chosen, failed, start = [], [], 0
    while len(chosen) < need:
        cand = order[start:start + need - len(chosen) + 20]
        start += len(cand)
        with contextlib.redirect_stdout(io.StringIO()):
            FA.main(extra=cand + chosen)
        for n in cand:
            why = load_test(n)
            (failed.append({"name": n, "reason": why}) if why else chosen.append(n))
            if len(chosen) == need:
                break
    v = S.read_obj_vertices
    rec = lambda n: {"name": n, "category": category(n),
                     "extent_m": np.round(np.ptp(v(os.path.join(S.GSO_DIR, n, "model.obj")), 0), 4).tolist()}
    tr, va = [rec(n) for n in chosen[:SPLITS["train"][2]]], [rec(n) for n in chosen[SPLITS["train"][2]:]]
    mix = lambda L: {c: sum(1 for x in L if x["category"] == c) for c in sorted({x["category"] for x in L})}
    doc = {"rule": f"GSO catalogue (kevinzakka/mujoco_scanned_objects, {len(names)} models) minus names containing any "
                   f"of the exclusion keywords (products of YCB / HO-3D / DexYCB / HOT3D / HO-Cap); seeded permutation "
                   f"(numpy default_rng({o.seed})); first {SPLITS['train'][2]} that load = train, next "
                   f"{SPLITS['val'][2]} = val. Category = name keyword (the mirror has no GSO metadata).",
           "seed": o.seed, "catalogue_size": len(names), "exclusion_keywords": EXCLUDE, "excluded_by_keyword": excl,
           "failed_load": failed, "category_mix": {"train": mix(tr), "val": mix(va)}, "train": tr, "val": va,
           "licence": "Google Scanned Objects, CC BY 4.0 (see sim/PILOT_GSO_ATTRIBUTION.txt)"}
    json.dump(doc, open(OBJ_FILE, "w"), indent=1)
    with open(ATTR_FILE, "w") as f:
        f.write("Object meshes and textures used for the R1-pilot training and validation clips come from Google Scanned\n"
                "Objects (Downs et al., 'Google Scanned Objects: A High-Quality Dataset of 3D Scanned Household Items',\n"
                "ICRA 2022), licensed CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/), via the MuJoCo conversion\n"
                "at https://github.com/kevinzakka/mujoco_scanned_objects. Changes: meshes scaled uniformly; 30 % of clips\n"
                "put one object's texture on another object's mesh.\n\nObjects:\n")
        for sp in ("train", "val"):
            for x in doc[sp]:
                f.write(f"{sp}\t{x['name']}\thttps://app.gazebosim.org/GoogleResearch/fuel/models/{x['name']}\n")
    print(json.dumps({"excluded": len(excl), "failed": failed, "mix": doc["category_mix"]}, indent=1))


# ------------------------------------------------------------------------------------------------ backgrounds
def cmd_backgrounds(o):
    sys.path.insert(0, os.path.join(P, "tools", "colab"))
    import g0_backgrounds as GB
    if not os.path.exists(BG_FILE):
        assets = json.loads(GB.get("https://api.polyhaven.com/assets?t=hdris&c=indoor"))
        ids = sorted(k for k, v in assets.items() if "indoor" in v.get("categories", []))
        pick = np.random.default_rng(o.seed).permutation(ids)[:50].tolist()
        json.dump({"source": "Poly Haven indoor panoramas, CC0 1.0 (https://polyhaven.com/license); seeded draw "
                             f"numpy default_rng({o.seed}) from {len(ids)} listed", "train": sorted(pick[:40]),
                   "val": sorted(pick[40:]), "names": {k: assets[k].get("name", "") for k in pick}},
                  open(BG_FILE, "w"), indent=1)
    bg = json.load(open(BG_FILE))
    if o.fetch == "none":
        return
    want = bg["train"] + bg["val"]
    if o.fetch.startswith("used:"):  # only the photos the listed clips use, e.g. used:train_0000,val_0001
        want = sorted({plan_clip(c.rsplit("_", 1)[0], int(c.rsplit("_", 1)[1]))["backdrop_id"]
                       for c in o.fetch[5:].split(",")})
    os.makedirs(BG_DIR, exist_ok=True)
    for aid in want:
        cube = os.path.join(BG_DIR, f"{aid}_cube.png")
        if os.path.exists(cube):
            continue
        tm = json.loads(GB.get(f"https://api.polyhaven.com/files/{aid}"))["tonemapped"]
        raw = GB.get(tm["url"], timeout=600)
        if tm.get("md5") and hashlib.md5(raw).hexdigest() != tm["md5"]:
            raise SystemExit(f"md5 mismatch {aid}")
        im = Image.open(io.BytesIO(raw))
        im.draft("RGB", (4096, 2048))
        eq = np.asarray(im.convert("RGB").resize((4096, 2048), Image.BICUBIC))
        Image.fromarray(GB.cube_cross(eq, 768)).save(cube + ".part.png")
        os.replace(cube + ".part.png", cube)
        print(f"[bg] {aid} ({len(raw) / 1e6:.1f} MB)", flush=True)


# ------------------------------------------------------------------------------------------------ plan (draws only)
_CACHE = {}


def stats():
    if "st" not in _CACHE:
        _CACHE["st"] = json.load(open(STATS_FILE))
        _CACHE["obj"] = json.load(open(OBJ_FILE))
        _CACHE["bg"] = json.load(open(BG_FILE))
    return _CACHE["st"], _CACHE["obj"], _CACHE["bg"]


def unit(v):
    return np.asarray(v, float) / np.linalg.norm(v)


def perp(rng, n):
    return unit(np.cross(n, unit(rng.standard_normal(3))))


def knots(rng, st, grid):
    """Values at frames 10/20/30/40/49 from per-knot quantiles, Gaussian copula with the HOT3D rank correlations."""
    rho = 2 * np.sin(np.pi * np.asarray(st["rank_corr"]) / 6)
    w, v = np.linalg.eigh(rho)
    L = v @ np.diag(np.sqrt(np.clip(w, 1e-6, None)))
    u = norm.cdf((L @ rng.standard_normal(5)) / np.sqrt((L ** 2).sum(1)))
    return np.array([np.interp(u[j], grid, st["quantiles"][j]) for j in range(5)])


def curve(vals, v0=0.0):
    return PchipInterpolator(KN, np.r_[v0, vals])(np.arange(N_FRAMES))


def drifting_axis(rng, n0, drift_deg):
    m = perp(rng, n0)
    s = np.arange(N_FRAMES) / (N_FRAMES - 1)
    s = s * s * (3 - 2 * s)
    return [Rot.from_rotvec(np.radians(drift_deg) * x * m).apply(n0) for x in s]


def biased_axis(rng, z, gamma):
    """Unit axis whose component along z is scaled by gamma before normalising (gamma = 1: uniform on the sphere;
    > 1: closer to z, so more of the turn is in-plane when z is the viewing direction)."""
    z = unit(z)
    e1 = perp(rng, z)
    u = rng.standard_normal(3)
    return unit(u[0] * e1 + u[1] * np.cross(z, e1) + gamma * u[2] * z)


def rot_path(rng, theta_deg, drift_deg, n0=None):
    ns = drifting_axis(rng, unit(rng.standard_normal(3)) if n0 is None else n0, drift_deg)
    return np.array([Rot.from_rotvec(np.radians(t) * n).as_matrix() for t, n in zip(theta_deg, ns)])


def all_clips():
    return [(sp, i) for sp in SPLITS for i in range(SPLITS[sp][1])]


def clip_id(sp, i):
    return f"{sp}_{i:04d}"


def side_unit(verts, R, d):
    """Equivalent side (sqrt of silhouette area, px) of the mesh at unit scale: convex hull of the projection."""
    p = verts @ R.T
    return FOCAL / d * np.sqrt(ConvexHull(p[:, :2]).volume)


def plan_clip(sp, i, seed=SEED):
    st, objs, bgs = stats()
    G = st["grid"]
    code, n, nobj = SPLITS[sp]
    rng = np.random.default_rng([seed, code, i])
    olist = [x["name"] for x in objs[sp]]
    obj = olist[i % nobj]
    tex = obj
    if rng.random() < SETTINGS["texture_mismatch_p"]:
        tex = [x for x in olist if x != obj][rng.integers(nobj - 1)]
    # object rotation relative to the camera (the scored quantity)
    a0 = np.radians(np.interp(rng.random(), G, st["off_axis_frame0_deg"]["quantiles"]))
    az = rng.uniform(0, 2 * np.pi)
    u0 = np.array([np.sin(a0) * np.cos(az), np.sin(a0) * np.sin(az), np.cos(a0)])
    th = np.clip(curve(knots(rng, st["turn_deg"], G)), 0, SETTINGS["turn_cap_deg"])
    R_rel = rot_path(rng, th, np.interp(rng.random(), G, st["axis_drift_deg"]["quantiles"]),
                     biased_axis(rng, u0, SETTINGS["axis_gamma_object"]))   # axis relative to the viewing direction
    # head camera: rotation and translation of camera k in camera 0
    hr = np.clip(curve(knots(rng, st["head_rot_deg"], G)), 0, 179.0)
    R_h = rot_path(rng, hr, np.interp(rng.random(), G, st["axis_drift_deg"]["quantiles"]),
                   biased_axis(rng, [0, 0, 1.0], SETTINGS["axis_gamma_head"]))  # relative to the optical axis
    tm = np.clip(curve(knots(rng, st["head_trans_m"], G)), 0, None)
    t_h = np.array([m * u for m, u in zip(tm, drifting_axis(rng, unit(rng.standard_normal(3)), rng.uniform(0, 90)))])
    # where the object is seen: direction and distance in camera k
    beta = np.clip(curve(knots(rng, st["object_dir_change_deg"], G)), 0, None)
    m = perp(rng, u0)
    us = np.array([Rot.from_rotvec(np.radians(b) * m).apply(u0) for b in beta])
    off = np.degrees(np.arccos(np.clip(us[:, 2], -1, 1)))
    shrink = 1.0
    if off.max() > SETTINGS["max_off_axis_deg"]:   # keep the object inside the frame: shrink its image motion
        for shrink in np.linspace(1, 0, 41):
            us = np.array([Rot.from_rotvec(np.radians(b * shrink) * m).apply(u0) for b in beta])
            if np.degrees(np.arccos(np.clip(us[:, 2], -1, 1))).max() <= SETTINGS["max_off_axis_deg"]:
                break
    ratio = np.clip(curve(knots(rng, st["distance_ratio"], G), 1.0), 0.3, 3.5)
    rho = 2 * np.sin(np.pi * st["distance_m"]["rank_corr_with_side"] / 6)
    z1, z2 = rng.standard_normal(2)
    u_s, u_d = norm.cdf(z1), norm.cdf(rho * z1 + np.sqrt(1 - rho ** 2) * z2)
    side = float(np.interp(u_s, G, st["object_side_px"]["per_track_median_quantiles"]))
    dmed = float(np.interp(u_d, G, st["distance_m"]["per_track_median_quantiles"]))
    d = dmed / np.median(ratio) * ratio
    # frame-0 object orientation (uniform), per-frame orientation in camera k, mesh scale for the side
    R0 = Rot.random(random_state=int(rng.integers(2**31))).as_matrix()
    R_co = np.einsum("kij,jl->kil", R_rel, R0)
    verts = S.read_obj_vertices(os.path.join(S.GSO_DIR, obj, "model.obj"))
    verts = verts - (verts.min(0) + verts.max(0)) / 2
    vs = verts[np.linspace(0, len(verts) - 1, min(3000, len(verts))).astype(int)]
    su = np.array([side_unit(vs, R_co[k], d[k]) for k in range(0, N_FRAMES, 7)])
    scale = side / np.median(su)
    ext = np.ptp(verts, 0)
    lo, hi = SETTINGS["extent_clamp_m"]
    s_cl = float(np.clip(scale, lo / ext.max(), hi / ext.max()))
    d = d * s_cl / scale            # keep the side in px if the size was clamped
    # palm on the side facing away from the camera on average (object -> palm direction, object frame)
    away = unit(sum(R_co[k].T @ us[k] for k in range(N_FRAMES)))
    away = Rot.from_rotvec(np.radians(rng.uniform(0, SETTINGS["palm_jitter_deg"])) * perp(rng, away)).apply(away)
    x_row = perp(rng, away)
    R_g = np.stack([x_row, away, np.cross(x_row, away)])
    # path file for make_scan (all relative to camera 0, OpenCV axes; world = camera 0)
    p_w = np.array([t_h[k] + R_h[k] @ (d[k] * us[k]) for k in range(N_FRAMES)])
    frames = [{"R_obj_c0": (R_h[k] @ R_rel[k]).tolist(), "dp_obj_c0": (p_w[k] - p_w[0]).tolist(),
               "R_c0_ck": R_h[k].tolist(), "t_c0_ck": t_h[k].tolist()} for k in range(N_FRAMES)]
    e = np.radians(SETTINGS["cam_elev_deg"])
    f_ = np.array([0, np.cos(e), -np.sin(e)])
    r_ = unit(np.cross(f_, [0, 0, 1.0]))
    R_s = np.stack([r_, -np.cross(r_, f_), f_], 1) @ S.rot_between(u0, [0, 0, 1])
    palm_R0 = R_s @ R0 @ R_g.T
    lights, ambient = draw_lights(rng)
    bl = bgs[sp]
    return {"clip_id": clip_id(sp, i), "split": sp, "index": i, "seed": seed, "rng_key": [seed, code, i],
            "object": obj, "texture_from": tex, "texture_mismatch": tex != obj, "category": category(obj),
            "R_rel_cam_cmd": R_rel, "turn_deg_cmd": th, "head_rot_deg_cmd": hr, "head_trans_m_cmd": tm, "R_c0_ck_cmd": R_h,
            "object_dir": us, "distance_m": d, "dir_shrink": float(shrink), "R0_cam_obj": R0,
            "side_target_px": side, "side_est_px": float(np.median(su) * scale),
            "scale": s_cl, "scale_clamped": bool(abs(s_cl - scale) > 1e-12), "extent_m": (ext * s_cl).tolist(),
            "grip_R": R_g, "palm_R0": palm_R0, "curl": float(rng.uniform(*SETTINGS["curl"])),
            "grip_shift": float(rng.uniform(-1, 1) * SETTINGS["grip_shift_m"]),
            "lights": lights, "ambient": ambient, "backdrop_id": bl[int(rng.integers(len(bl)))],
            "path": {"source": {"generator": VERSION, "motion": "drawn from summary statistics"},
                     "d0_m": float(d[0]), "u0_cam": us[0].tolist(), "frames": frames}}


def draw_lights(rng, mult=1.0):
    """Always 3 lights (unused ones dark) so a probe can change them in place; offsets from the object centre."""
    L = SETTINGS["lights"]
    n = int(rng.integers(L["n"][0], L["n"][1] + 1))
    out = []
    for j in range(3):
        v = unit(rng.standard_normal(3))
        v[2] = abs(v[2]) + 0.1
        off = unit(v) * rng.uniform(*L["dist_m"])
        dif = min(L["max_diffuse"], rng.uniform(*(L["key"] if j == 0 else L["fill"])) * mult) if j < n else 0.0
        out.append(([float(f"{x:.9g}") for x in off], float(f"{dif:.9g}"), j == 0))
    return out, float(f"{min(L['max_ambient'], rng.uniform(*L['ambient']) * mult):.9g}")


def obj_luma(rgb, lab):
    from scipy.ndimage import binary_erosion
    m = binary_erosion(lab == 2, iterations=1)
    if m.sum() < 20:
        return None
    a = rgb.astype(float)
    return float((0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2])[m].mean())


def settle_lights(pl, tmp):
    """Probe the object's brightness (mean luminance of its pixels, frames 0/24/49, median) with the drawn lights. If it
    falls outside HOT3D's per-track p5-p95, re-draw lights and ambient (seeded per attempt; brighter if too dark,
    dimmer if too bright) up to 8 times and keep the first attempt inside, else the closest. Returns pl updated."""
    import make_scan as M
    import mujoco
    lo, hi = stats()[0]["object_tone"]["brightness_p5_p95_per_track"]
    probe = dict(pl, path=dict(pl["path"], frames=[pl["path"]["frames"][k] for k in PROBE_FRAMES]))
    sc = M.Scan(make_cfg(probe, tmp))
    sc.schedule(); sc.pose(0); sc.close_hand()
    m, r = sc.model, mujoco.Renderer(sc.model, SIZE, SIZE)
    c = sc.rig.center

    def bright(lights, amb):
        for j, (off, dif, _) in enumerate(lights):
            m.light_pos[j] = c + np.array(off)
            m.light_dir[j] = -unit(off)
            m.light_diffuse[j] = dif
        m.vis.headlight.ambient[:] = amb
        ys = []
        for k in range(len(PROBE_FRAMES)):
            sc.pose(k)
            r.update_scene(sc.data, camera="cam")
            rgb = r.render().copy()
            r.scene.flags[mujoco.mjtRndFlag.mjRND_SKYBOX] = 0
            r.enable_segmentation_rendering()
            sg = r.render().copy()
            r.disable_segmentation_rendering()
            r.scene.flags[mujoco.mjtRndFlag.mjRND_SKYBOX] = 1
            lab = np.where((sg[..., 1] == M.GEOM) & (sg[..., 0] >= 0), sc.geom_label[np.clip(sg[..., 0], 0, None)], 0)
            y = obj_luma(rgb, lab)
            if y is not None:
                ys.append(y)
        return float(np.median(ys)) if ys else None

    tries = [(pl["lights"], pl["ambient"], bright(pl["lights"], pl["ambient"]))]
    b0 = tries[0][2]
    if b0 is not None and not lo <= b0 <= hi:
        for j in range(1, 9):
            mult = (1 + 0.4 * j) if b0 < lo else 1 / (1 + 0.4 * j)
            li, am = draw_lights(np.random.default_rng(pl["rng_key"] + [7, j]), mult)
            tries.append((li, am, bright(li, am)))
            if tries[-1][2] is not None and lo <= tries[-1][2] <= hi:
                break
    r.close()
    gap = lambda b: np.inf if b is None else max(lo - b, 0, b - hi)
    best = min(range(len(tries)), key=lambda t: (gap(tries[t][2]), t))
    os.remove(os.path.join(tmp, "_path.json"))
    return dict(pl, lights=tries[best][0], ambient=tries[best][1],
                light_probe={"range": [lo, hi], "attempts": [t[2] for t in tries], "kept": best})


# ------------------------------------------------------------------------------------------------ render
def make_cfg(pl, tmp, marker_r=None):
    import make_scan as M
    S.OBJECTS.setdefault(pl["object"], (pl["object"], "pilot"))
    pth = os.path.join(tmp, "_path.json")
    json.dump(pl["path"], open(pth, "w"))
    argv = ["--object", pl["object"], "--size", f"{SIZE}x{SIZE}", "--fovy", str(FOVY), "--cam_dist", str(pl["path"]["d0_m"]),
            "--cam_elev", str(SETTINGS["cam_elev_deg"]), "--path", pth, "--fps", str(FPS), "--gyro_rate", "300",
            "--curl", str(pl["curl"]), f"--grip_shift={pl['grip_shift']!r}",  # '=' form: argparse reads -5e-05 as a flag "--wrist_share", str(SETTINGS["wrist_share"]),
            "--seed", str(pl["index"]), "--backdrop", os.path.join(BG_DIR, f"{pl['backdrop_id']}_cube.png"),
            "--marker_r", str(marker_r or 0.004), "--out", tmp]
    cfg = M.parse_args(argv)
    cfg.grip_R, cfg.palm_R0 = pl["grip_R"].tolist(), pl["palm_R0"].tolist()
    cfg.obj_scale, cfg.texture_from = pl["scale"], pl["texture_from"]
    cfg.lights, cfg.ambient = pl["lights"], pl["ambient"]
    return cfg


def render_full(pl, tmp, debug_dir=None):
    """Full 518 frames in memory: rgb, labels (0 bg, 1 hand, 2 object), hidden share, T_cam_obj."""
    import make_scan as M
    import mujoco
    if debug_dir:  # full scan folder (markers, gyro, gt.json) so sim/check_scan.py and the evaluation code can read it
        os.makedirs(debug_dir, exist_ok=True)
        cfg = make_cfg(pl, debug_dir, marker_r=max(0.004, 4.0 * pl["path"]["d0_m"] / FOCAL))
        with contextlib.redirect_stdout(io.StringIO()):
            M.Scan(cfg).run()
        gt = json.load(open(os.path.join(debug_dir, "gt.json")))
        rgbs = [np.asarray(Image.open(os.path.join(debug_dir, f["rgb"])).convert("RGB")) for f in gt["frames"]]
        labs = [np.asarray(Image.open(os.path.join(debug_dir, f["mask"]))) for f in gt["frames"]]
        return rgbs, labs, [f["hand_coverage"] for f in gt["frames"]], [np.array(f["T_cam_obj"]) for f in gt["frames"]]
    cfg = make_cfg(pl, tmp)
    sc = M.Scan(cfg)
    sc.schedule(); sc.pose(0); sc.close_hand()
    r = mujoco.Renderer(sc.model, SIZE, SIZE)
    opt_all, opt_nohand = mujoco.MjvOption(), mujoco.MjvOption()
    opt_nohand.geomgroup[2] = 0

    def seg(opt):  # as make_scan.Scan.run
        r.update_scene(sc.data, camera="cam", scene_option=opt)
        r.scene.flags[mujoco.mjtRndFlag.mjRND_SKYBOX] = 0
        r.enable_segmentation_rendering()
        s = r.render().copy()
        r.disable_segmentation_rendering()
        r.scene.flags[mujoco.mjtRndFlag.mjRND_SKYBOX] = 1
        isg = (s[..., 1] == M.GEOM) & (s[..., 0] >= 0)
        lab = np.zeros(s.shape[:2], np.uint8)
        lab[isg] = sc.geom_label[s[..., 0][isg]]
        return lab

    rgbs, labs, hid, Ts = [], [], [], []
    for k in range(N_FRAMES):
        sc.pose(k)
        r.update_scene(sc.data, camera="cam", scene_option=opt_all)
        rgbs.append(r.render().copy())
        lab, free = seg(opt_all), seg(opt_nohand) == 2
        labs.append(lab)
        nf, nv = int(free.sum()), int((lab == 2).sum())
        hid.append(float(1 - nv / nf) if nf else None)
        Ts.append(sc.cam_from_world() @ sc.world_T(sc.obj_body))
    r.close()
    return rgbs, labs, hid, Ts


def crop_clip(rgbs, labs):
    """The evaluation crop (run_vggt.prepare_scan, object_crop, white, 518, fill 0.8, zoom scan) + 336 resize."""
    import inputs as I
    K = np.array([[FOCAL, 0, SIZE / 2], [0, FOCAL, SIZE / 2], [0, 0, 1.0]])
    c = SETTINGS["crop"]
    Vs, Kvs, notes = I.plan_reaim(K, [lab == 2 for lab in labs], c["crop_size"], c["crop_fill"], c["crop_zoom"])
    A = np.diag([CROP / c["crop_size"], CROP / c["crop_size"], 1.0])
    out = []
    for k in range(len(rgbs)):
        seg = {"object": labs[k] == 2, "hand": labs[k] == 1}
        im, lw, Kimg, V, H, col = I.prepare_frame(rgbs[k], seg, K, c["mode"], c["fill"], Vs[k], Kvs[k], c["crop_size"])
        im336 = np.asarray(Image.fromarray(im).convert("RGB").resize((CROP, CROP), Image.Resampling.BICUBIC))
        lab336 = I.resample_labels(lw, A, (CROP, CROP))
        out.append((im336, lab336, V, A @ Kimg, notes[k]))
    return K, out


def ang(R):
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def render_clip(pl, debug_dir=None):
    root = os.path.join(OUT, pl["split"])
    final = os.path.join(root, pl["clip_id"])
    tmp = os.path.join(root, f".tmp_{pl['clip_id']}_{os.getpid()}")
    shutil.rmtree(tmp, ignore_errors=True)
    for sub in ("crops_336", "masks_336", "full_518"):
        os.makedirs(os.path.join(tmp, sub))
    t0 = time.time()
    pl = settle_lights(pl, tmp)
    t_probe = time.time() - t0
    rgbs, labs, hid, Ts = render_full(pl, tmp, debug_dir)
    t1 = time.time()
    K, crops = crop_clip(rgbs, labs)
    t2 = time.time()
    R0 = Ts[0][:3, :3]
    frames = []
    for k, (im, lab, V, K336, note) in enumerate(crops):
        Image.fromarray(im).save(os.path.join(tmp, "crops_336", f"{k:03d}.png"))
        Image.fromarray(((lab == 2) * 255).astype(np.uint8)).save(os.path.join(tmp, "masks_336", f"{k:03d}.png"))
        if k in FULL_FRAMES:
            Image.fromarray(rgbs[k]).save(os.path.join(tmp, "full_518", f"{k:03d}.png"))
        frames.append({"index": k, "T_cam_obj": Ts[k].tolist(), "V_virtual_from_orig": V.tolist(), "K_336": K336.tolist(),
                       "hidden_share": hid[k], "turn_deg": ang(Ts[k][:3, :3] @ R0.T),
                       "object_px_visible_518": int((labs[k] == 2).sum()), "crop_note": note or None})
    t3 = time.time()
    h, _ = settings_hash()
    rng = np.random.default_rng(0)
    verts = S.read_obj_vertices(os.path.join(S.GSO_DIR, pl["object"], "model.obj")) * pl["scale"]
    verts = verts - (verts.min(0) + verts.max(0)) / 2
    side = np.sqrt([f["object_px_visible_518"] for f in frames])
    hs = [f["hidden_share"] for f in frames if f["hidden_share"] is not None]
    doc = {"clip_id": pl["clip_id"], "split": pl["split"], "index": pl["index"], "object": pl["object"],
           "texture_from": pl["texture_from"], "texture_mismatch": pl["texture_mismatch"], "seed": pl["seed"],
           "rng_key": pl["rng_key"], "generator_version": VERSION, "settings_hash": h, "n_frames": N_FRAMES, "fps": FPS,
           "full_frames": FULL_FRAMES, "K_full_518": K.tolist(), "crop": SETTINGS["crop"], "object_scale": pl["scale"],
           "object_extent_m": pl["extent_m"], "backdrop_id": pl["backdrop_id"], "lights": pl["lights"],
           "ambient": pl["ambient"], "curl": pl["curl"], "light_probe": pl["light_probe"],
           "sample_points_obj": verts[rng.choice(len(verts), min(300, len(verts)), replace=False)].tolist(),
           "timing_s": {"render": t1 - t0, "light_probe": t_probe, "crop": t2 - t1, "write": t3 - t2}, "frames": frames}
    json.dump(doc, open(os.path.join(tmp, "clip.json"), "w"))
    os.remove(os.path.join(tmp, "_path.json")) if os.path.exists(os.path.join(tmp, "_path.json")) else None
    if os.path.exists(final):
        shutil.rmtree(final)
    os.rename(tmp, final)
    line = {"clip_id": pl["clip_id"], "split": pl["split"], "index": pl["index"], "object": pl["object"],
            "texture_from": pl["texture_from"], "texture_mismatch": pl["texture_mismatch"],
            "turn_deg_49": frames[-1]["turn_deg"], "hidden_share_mean": float(np.mean(hs)) if hs else None,
            "object_side_px_median": float(np.median(side)), "settings_hash": h, "generator_version": VERSION,
            "path": os.path.join(pl["split"], pl["clip_id"])}
    append_manifest(line)
    return line, doc["timing_s"]


def append_manifest(line):
    import fcntl
    with open(os.path.join(OUT, "manifest.jsonl"), "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.write(json.dumps(line) + "\n")
        f.flush()
        fcntl.flock(f, fcntl.LOCK_UN)


def cmd_manifest(o=None):
    lines = []
    for sp, i in all_clips():
        cj = os.path.join(OUT, sp, clip_id(sp, i), "clip.json")
        if os.path.exists(cj):
            d = json.load(open(cj))
            fr = d["frames"]
            hs = [f["hidden_share"] for f in fr if f["hidden_share"] is not None]
            lines.append({"clip_id": d["clip_id"], "split": sp, "index": i, "object": d["object"],
                          "texture_from": d["texture_from"], "texture_mismatch": d["texture_mismatch"],
                          "turn_deg_49": fr[-1]["turn_deg"], "hidden_share_mean": float(np.mean(hs)) if hs else None,
                          "object_side_px_median": float(np.median(np.sqrt([f["object_px_visible_518"] for f in fr]))),
                          "settings_hash": d["settings_hash"], "generator_version": d["generator_version"],
                          "path": os.path.join(sp, d["clip_id"])})
    tmp = os.path.join(OUT, "manifest.jsonl.tmp")
    open(tmp, "w").write("".join(json.dumps(x) + "\n" for x in lines))
    os.replace(tmp, os.path.join(OUT, "manifest.jsonl"))
    print(f"manifest: {len(lines)} clips")


def cmd_render(o):
    os.makedirs(OUT, exist_ok=True)
    h, d = settings_hash()
    gj = os.path.join(OUT, "_generator.json")
    if not os.path.exists(gj):
        json.dump({"generator_version": VERSION, "settings_hash": h, "settings": d}, open(gj + ".tmp", "w"), indent=1)
        os.replace(gj + ".tmp", gj)
    elif json.load(open(gj))["settings_hash"] != h:
        raise SystemExit(f"settings changed ({h} != {gj}); use a new output folder")
    si, sn = (int(x) for x in o.shard.split("/"))
    skip = set(json.load(open(o.skip_file))) if o.skip_file and os.path.exists(o.skip_file) else set()
    todo = [c for g, c in enumerate(all_clips()) if g % sn == si]
    if o.only:
        todo = [c for c in all_clips() if clip_id(*c) in o.only]
    for sp, i in todo:
        cid = clip_id(sp, i)
        if cid in skip or os.path.exists(os.path.join(OUT, sp, cid, "clip.json")):
            continue
        if (o.deadline_epoch and time.time() > o.deadline_epoch) or (o.stop_file and os.path.exists(o.stop_file)):
            print(f"[pilot] stop before {cid}", flush=True)
            return
        try:
            pl = plan_clip(sp, i, o.seed)
            line, tm = render_clip(pl, os.path.join(o.debug_dir, cid) if o.debug_dir else None)
            print(f"[pilot {time.strftime('%H:%M:%S')}] {cid} {pl['object'][:30]} turn49 {line['turn_deg_49']:.0f} side "
                  f"{line['object_side_px_median']:.0f} hidden {line['hidden_share_mean']:.2f} render {tm['render']:.1f} "
                  f"crop {tm['crop']:.1f} write {tm['write']:.1f} s", flush=True)
        except Exception as ex:
            import traceback
            open(os.path.join(OUT, f"_failures_{si}of{sn}.jsonl"), "a").write(json.dumps(
                {"clip_id": cid, "error": repr(ex)[:300], "trace": traceback.format_exc()[-1500:]}) + "\n")
            print(f"[pilot] FAIL {cid}: {ex!r}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["objects", "backgrounds", "render", "manifest"])
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--fetch", default="none", help="backgrounds: all | none | used:train:0,val:1")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--skip_file", default=None, help="JSON list of clip ids to skip (already on the Mac)")
    ap.add_argument("--debug_dir", default=None, help="also keep a full scan folder per clip here")
    ap.add_argument("--deadline_epoch", type=float, default=None)
    ap.add_argument("--stop_file", default=None)
    o = ap.parse_args()
    {"objects": cmd_objects, "backgrounds": cmd_backgrounds, "render": cmd_render, "manifest": cmd_manifest}[o.cmd](o)


if __name__ == "__main__":
    main()
