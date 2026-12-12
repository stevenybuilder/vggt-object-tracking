"""Training-free 2D roll baseline for the R1-pilot evaluation (ledger R1-pilot, CHANGED 2026-12-12 17:17 ET; lit/
tick_014_roll_reading.md, EXPERIMENT DECISIONS, "2D twist swap-in"). CPU only; needs OpenCV (cv2 with SIFT).

In-plane angle a_k between crop 0 and crop k (336 x 336 crops and their object masks):
  1. SIFT keypoints inside each crop's object mask, Lowe ratio 0.8 (crop 0 -> crop k), RANSAC 2D similarity
     (cv2.estimateAffinePartial2D, 3 px, OpenCV RNG seeded): a_k = atan2(M[1,0], M[0,0]) when it has >= 10 inliers and
     a scale within 0.5-2;
  2. otherwise the change of the mask's principal axis (second moments), folded into [-90, 90), when both masks are
     elongated (major / minor axis >= 1.5);
  3. otherwise no estimate: the swap keeps VGGT's own twist; the stand-alone score on rendered clips counts it as 0.
Sign: pixels x right, y down; the camera roll Rz(+a) moves image content from +x toward +y (labels.roll_homography),
so the similarity angle is +twist. Checked on the rendered val clips (`sim` below) and by the synthetic test in
tests/run_all.py.
Swap: E = V[k] R_rel[k] R_rel[0]^T V[0]^T = Swing * Rz(twist) -> Swing * Rz(a_k) (evaluate.swap_twist, as
lit/tick_014_diag/recal.py), written back as R_rel[k] = V[k]^T E' V[0]. The written pred.json (track-pred/1) drops
VGGT's translation, which belonged to the unswapped rotation.
Drop rule (ledger): if the swapped prediction's median roll error on HOT3D-dev roll frames is > 15 deg, it is reported
and dropped.

  python train/roll2d.py swap --crops DIR --pred pred.json --V clip.json|raw_outputs_slim.npz --out pred_roll2d.json
        DIR holds crops_336/NNN.png and masks_336/NNN.png (sim/PILOT_FORMAT.md); writes the estimates beside --out
  python train/roll2d.py sim [--data_root sim/out/pilot_v1 --split val]      estimate alone vs truth, rendered clips
  python train/roll2d.py hot3d --run_eval train/runs/stock/eval              runtime, after evaluate.py --what hot3d:
        rebuilds each dev track's 336 crops + masks with the evaluation's crop code (V checked against the run's
        stored V), estimates once (cached in train/runs/_roll2d_hot3d/<track>/), swaps into the run's HOT3D
        predictions; writes <run_eval>/hot3d_roll2d/{<track>/pred.json, per_frame.jsonl, summary.json}.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [HERE, os.path.join(ROOT, "track")]

SETTINGS = {"features": "SIFT (OpenCV) inside the object mask", "lowe_ratio": 0.8, "fit": "RANSAC 2D similarity",
            "ransac_px": 3.0, "min_inliers": 10, "scale_range": [0.5, 2.0], "fallback": "mask principal axis",
            "axis_min_elongation": 1.5, "crop": 336}
DROP_DEG = 15.0
PLAN = os.path.join(ROOT, "track", "results_g0b", "roll_removed", "_plan", "angles.json")  # the 83 dev tracks
CACHE = os.path.join(ROOT, "train", "runs", "_roll2d_hot3d")


# ----------------------------------------------------------------------------- estimate
def _cv():
    try:
        import cv2
    except ImportError as e:
        raise SystemExit("roll2d needs OpenCV: pip install 'opencv-python-headless<4.12'") from e
    return cv2


def features(cv2, sift, img, mask):
    g = cv2.cvtColor(np.ascontiguousarray(img), cv2.COLOR_RGB2GRAY)
    kp, des = sift.detectAndCompute(g, mask.astype(np.uint8) * 255)
    return np.float32([k.pt for k in kp]).reshape(-1, 2), des


def sift_angle(cv2, f0, fk):
    """(angle deg or None, RANSAC inliers) of the similarity taking crop-0 keypoints to crop-k keypoints."""
    (p0, d0), (pk, dk) = f0, fk
    if d0 is None or dk is None or len(p0) < 2 or len(pk) < 2:
        return None, 0
    good = [m[0] for m in cv2.BFMatcher(cv2.NORM_L2).knnMatch(d0, dk, k=2)
            if len(m) == 2 and m[0].distance < SETTINGS["lowe_ratio"] * m[1].distance]
    if len(good) < SETTINGS["min_inliers"]:
        return None, 0
    a = p0[[g.queryIdx for g in good]]
    b = pk[[g.trainIdx for g in good]]
    cv2.setRNGSeed(0)
    M, inl = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC, ransacReprojThreshold=SETTINGS["ransac_px"],
                                         maxIters=2000, confidence=0.995)
    if M is None:
        return None, 0
    n, s = int(inl.sum()), float(np.hypot(M[0, 0], M[1, 0]))
    if n < SETTINGS["min_inliers"] or not SETTINGS["scale_range"][0] <= s <= SETTINGS["scale_range"][1]:
        return None, n
    return float(np.degrees(np.arctan2(M[1, 0], M[0, 0]))), n


def mask_axis(mask):
    """(principal-axis angle deg from +x toward +y, major / minor axis length) of a binary mask."""
    ys, xs = np.nonzero(mask)
    if len(xs) < 10:
        return None, 1.0
    x, y = xs - xs.mean(), ys - ys.mean()
    cxx, cyy, cxy = np.mean(x * x), np.mean(y * y), np.mean(x * y)
    d = np.sqrt(((cxx - cyy) / 2) ** 2 + cxy ** 2)
    l1, l2 = (cxx + cyy) / 2 + d, (cxx + cyy) / 2 - d
    return float(0.5 * np.degrees(np.arctan2(2 * cxy, cxx - cyy))), float(np.sqrt(l1 / max(l2, 1e-9)))


def axis_angle(m0, mk):
    (t0, e0), (tk, ek) = mask_axis(m0), mask_axis(mk)
    if t0 is None or tk is None or min(e0, ek) < SETTINGS["axis_min_elongation"]:
        return None
    return float((tk - t0 + 90) % 180 - 90)


def estimate(crops, masks):
    """Per frame {"frame", "angle" (deg, None = no estimate), "source" (frame0 | sift | axis | none), "inliers"}."""
    cv2 = _cv()
    sift = cv2.SIFT_create()
    f0 = features(cv2, sift, crops[0], masks[0])
    out = [{"frame": 0, "angle": 0.0, "source": "frame0", "inliers": 0}]
    for k in range(1, len(crops)):
        a, n = sift_angle(cv2, f0, features(cv2, sift, crops[k], masks[k]))
        src = "sift"
        if a is None:
            a = axis_angle(masks[0], masks[k])
            src = "none" if a is None else "axis"
        out.append({"frame": k, "angle": a, "source": src, "inliers": n})
    return out


def load_dir(d):
    n = len(glob.glob(os.path.join(d, "crops_336", "*.png")))
    assert n and n == len(glob.glob(os.path.join(d, "masks_336", "*.png"))), f"{d}: crops_336 / masks_336 missing"
    crops = [np.asarray(Image.open(os.path.join(d, "crops_336", f"{k:03d}.png")).convert("RGB")) for k in range(n)]
    masks = [np.asarray(Image.open(os.path.join(d, "masks_336", f"{k:03d}.png")).convert("L")) > 0 for k in range(n)]
    return crops, masks


def load_V(p):
    if p.endswith(".npz"):
        return np.load(p)["V_virtual_from_orig"]
    return np.array([f["V_virtual_from_orig"] for f in json.load(open(p))["frames"]], float)


# ----------------------------------------------------------------------------- swap
def swap(pred_path, V, est, out_path):
    """Write pred_path with each frame's twist (re-aimed camera) replaced by the 2D angle, swing kept."""
    import common as C
    import evaluate as EV
    doc = json.load(open(pred_path))
    R = np.array([f["R_rel_cam"] for f in doc["frames"]], float)
    assert len(R) == len(V) == len(est), (len(R), len(V), len(est))
    for k, f in enumerate(doc["frames"]):
        E = V[k] @ R[k] @ R[0].T @ V[0].T
        a = est[k]["angle"]
        f["R_rel_cam"] = (V[k].T @ (E if k == 0 or a is None else EV.swap_twist(E, a)) @ V[0]).tolist()
        f.pop("t_rel_cam", None)
    doc.pop("translation", None)
    doc["method"] = doc.get("method", "vggt") + "+roll2d"
    doc["settings"] = dict(doc.get("settings") or {}, roll2d=SETTINGS)
    doc["settings_hash"] = C.settings_hash(doc["settings"])
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    json.dump(doc, open(out_path, "w"), indent=1)
    return out_path


# ----------------------------------------------------------------------------- HOT3D crops (runtime)
def hot3d_crops(scan_dir, out_dir, V_ref):
    """The evaluation's 336 crops and object masks of one scan: run_vggt.prepare_scan in object_crop mode (white fill,
    crop 518, fill 0.8, zoom scan, the scan's own masks), then PIL bicubic 518 -> 336 as VGGT's square loader in
    tools/colab/res_driver.py, masks by inputs.resample_labels (as sim/make_pilot.crop_clip). V must equal V_ref."""
    import common as C
    import inputs as I
    gt = C.load_gt(scan_dir)
    F = gt["frames"]
    K = np.array(gt["intrinsics"]["K"], float)
    seg = I.SimMaskSegmenter(scan_dir, F)
    segs = [seg(k) for k in range(len(F))]
    Vs, Kvs, _ = I.plan_reaim(K, [s["object"] for s in segs], 518, 0.8, "scan")
    dV = float(np.abs(np.array(Vs) - V_ref).max())
    assert dV < 1e-6, f"{scan_dir}: recomputed V differs from the run's stored V by {dV:.1e}"
    A = np.diag([336 / 518, 336 / 518, 1.0])
    tmp = out_dir.rstrip("/") + f".tmp{os.getpid()}"
    for sub in ("crops_336", "masks_336"):
        os.makedirs(os.path.join(tmp, sub), exist_ok=True)
    for k, f in enumerate(F):
        rgb = np.asarray(Image.open(os.path.join(scan_dir, f["rgb"])).convert("RGB"))
        im, lw, _, _, _, _ = I.prepare_frame(rgb, segs[k], K, "object_crop", "white", Vs[k], Kvs[k], 518)
        Image.fromarray(im).convert("RGB").resize((336, 336), Image.Resampling.BICUBIC).save(
            os.path.join(tmp, "crops_336", f"{k:03d}.png"))
        lab = I.resample_labels(lw, A, (336, 336))
        Image.fromarray(((lab == 2) * 255).astype(np.uint8)).save(os.path.join(tmp, "masks_336", f"{k:03d}.png"))
    os.makedirs(os.path.dirname(out_dir.rstrip("/")), exist_ok=True)
    os.replace(tmp, out_dir)
    return dV


def cmd_hot3d(run_eval, cache=CACHE, scans=os.path.join(ROOT, "data", "hot3d_scans"), tracks=None):
    import common as C
    import evaluate as EV
    pred_root = os.path.join(run_eval, "hot3d_336", "336x336")
    if tracks is None:
        tracks = json.load(open(PLAN))["tracks"] if os.path.exists(PLAN) else sorted(os.listdir(pred_root))
    out = os.path.join(run_eval, "hot3d_roll2d")
    base, items, est_all = [], [], {}
    for t in tracks:
        fd = os.path.join(pred_root, t)
        if not os.path.exists(os.path.join(fd, "pred.json")):
            print(f"roll2d: no prediction for {t}, skipped", flush=True)
            continue
        V = np.load(os.path.join(fd, "raw_outputs_slim.npz"))["V_virtual_from_orig"]
        cd, scan = os.path.join(cache, t), os.path.join(scans, t)
        ep = os.path.join(cd, "estimates.json")
        if os.path.exists(ep):
            z = json.load(open(ep))
            assert np.abs(np.array(z["V"]) - V).max() < 1e-6, f"{t}: cached crops were made with another V"
            est = z["frames"]
        else:
            if not os.path.isdir(os.path.join(cd, "crops_336")):
                hot3d_crops(scan, cd, V)
            est = estimate(*load_dir(cd))
            json.dump({"track": t, "settings": SETTINGS, "V": V.tolist(), "frames": est}, open(ep, "w"))
        est_all[t] = est
        rec = C.load_gt(scan)["source"].get("sequence_id")
        base.append((os.path.join(fd, "pred.json"), scan, V, rec))
        items.append((swap(os.path.join(fd, "pred.json"), V, est, os.path.join(out, t, "pred.json")), scan, V, rec))
        print(f"roll2d {t}: " + ", ".join(f"{s} {sum(e['source'] == s for e in est[1:])}" for s in ("sift", "axis", "none")),
              flush=True)
    s = hot3d_summary(EV, base, items, est_all, out)
    print(json.dumps(s, indent=1))
    return s


def _alone(EV, rows, angle):
    """The 2D estimate scored on its own: twist = angle(row), no estimate = exactly 0 (no sign, never same sign)."""
    out = EV.swapped(rows, lambda r: 0.0 if angle(r) is None else angle(r))
    for r, o in zip(rows, out):
        if angle(r) is None:
            o["give"] = 0.0
    return out


def hot3d_summary(EV, base, items, est_all, out):
    """The roll rule's numbers for the run, its 2D swap (from the written files) and the 2D estimate alone."""
    rows0 = EV.collect(base)
    sw = EV.summarise(items, os.path.join(out, "per_frame.jsonl"))
    rows = [json.loads(l) for l in open(os.path.join(out, "per_frame.jsonl"))]
    lut = {(t, e["frame"]): e for t, est in est_all.items() for e in est}
    chk = EV.swapped(rows0, lambda r: lut[(r["track"], r["frame"])]["angle"])
    dg = max(abs(EV.wrap(a["give"] - b["give"])) for a, b in zip(rows, chk))
    assert dg < 1e-6, f"written files disagree with the in-memory swap by {dg:.1e} deg"
    alone = _alone(EV, rows0, lambda r: lut[(r["track"], r["frame"])]["angle"])
    src = [lut[(r["track"], r["frame"])]["source"] for r in rows]
    a = EV.roll_arrays(rows)
    s = {"tracks": len(items), "settings": SETTINGS, "run": EV.roll_summary(rows0), "swap": sw["roll"],
         "estimate_alone": EV.roll_stats(EV.roll_arrays(alone)),
         "sources_all_frames": {x: src.count(x) for x in ("sift", "axis", "none")},
         "sources_roll_frames": {x: int(np.sum(a["roll"] & (np.array(src) == x))) for x in ("sift", "axis", "none")},
         "drop_rule": f"dropped if the swap's median roll error on roll frames > {DROP_DEG} deg"}
    s["dropped"] = bool(s["swap"]["roll_err"] > DROP_DEG)
    json.dump(s, open(os.path.join(out, "summary.json"), "w"), indent=1)
    return s


# ----------------------------------------------------------------------------- rendered clips (Mac)
def cmd_sim(data_root, split="val", clips=None, write=True):
    """The 2D estimate alone against the true twist on rendered clips (no VGGT prediction needed)."""
    import data as D
    import evaluate as EV
    dirs = D.list_clips(data_root, split)[:clips]
    truth, src, ang = [], [], []
    for d in dirs:
        c = D.Clip(d)
        est = estimate([c.crop(k) for k in range(c.n)], [c.mask(k) for k in range(c.n)])
        R = c.T[:, :3, :3]
        for k in range(1, c.n):
            Rt = R[k] @ R[0].T
            Et = c.V[k] @ Rt @ c.V[0].T  # the true swing is kept below: only the roll entries are meaningful
            truth.append(EV.frame_row(Et, Et, EV.ang(Rt), track=c.id, frame=k, group=c.id, obj=c.id))
            src.append(est[k]["source"])
            ang.append(est[k]["angle"])
    lut = {(r["track"], r["frame"]): x for r, x in zip(truth, ang)}
    rows = _alone(EV, truth, lambda r: lut[(r["track"], r["frame"])])
    a = EV.roll_arrays(rows)
    src = np.array(src)
    flip = EV.roll_arrays(EV.swapped(rows, lambda r: -r["give"]))
    out = {"clips": len(dirs), "frames": len(rows), "settings": SETTINGS,
           "estimate_alone": EV.roll_stats(a),
           "estimate_alone_by_source": {x: EV.roll_stats(a, np.where(src == x)[0]) for x in ("sift", "axis", "none")},
           "sign_flipped_roll_err": EV.roll_stats(flip)["roll_err"],
           "sources_all_frames": {x: int(np.sum(src == x)) for x in ("sift", "axis", "none")},
           "sources_roll_frames": {x: int(np.sum(a["roll"] & (src == x))) for x in ("sift", "axis", "none")},
           "per_clip": {c: EV.roll_stats(a, np.where(np.array([r["track"] for r in rows]) == c)[0])
                        for c in sorted({r["track"] for r in rows})}}
    if write:
        os.makedirs(os.path.join(data_root, "_checks"), exist_ok=True)
        json.dump(out, open(os.path.join(data_root, "_checks", f"roll2d_{split}.json"), "w"), indent=1)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    s1 = sp.add_parser("swap")
    s1.add_argument("--crops", required=True)
    s1.add_argument("--pred", required=True)
    s1.add_argument("--V", required=True)
    s1.add_argument("--out", required=True)
    s2 = sp.add_parser("sim")
    s2.add_argument("--data_root", default=os.path.join(ROOT, "sim", "out", "pilot_v1"))
    s2.add_argument("--split", default="val")
    s2.add_argument("--clips", type=int)
    s3 = sp.add_parser("hot3d")
    s3.add_argument("--run_eval", required=True)
    s3.add_argument("--cache", default=CACHE)
    a = ap.parse_args(argv)
    if a.cmd == "swap":
        est = estimate(*load_dir(a.crops))
        swap(a.pred, load_V(a.V), est, a.out)
        json.dump({"settings": SETTINGS, "frames": est}, open(os.path.splitext(a.out)[0] + "_estimates.json", "w"))
        print(f"wrote {a.out}")
    elif a.cmd == "sim":
        o = cmd_sim(a.data_root, a.split, a.clips)
        print(json.dumps({k: v for k, v in o.items() if k not in ("per_clip", "settings")}, indent=1))
    else:
        cmd_hot3d(a.run_eval, a.cache)


if __name__ == "__main__":
    main()
