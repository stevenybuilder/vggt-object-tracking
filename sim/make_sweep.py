"""Generate the simulated sweep: sim/out/sweep_v1/ (one folder per scan, same layout as make_scan.py).

  .venv-sim/bin/python sim/make_sweep.py --dry   # print the plan and scan count, render nothing
  .venv-sim/bin/python sim/make_sweep.py         # search grips (cached), render missing scans, check, summarise

Resumable: a scan whose folder already has gt.json is not rendered again. The grip search is cached
in <out>/_search/ (delete that folder to search again).

Sets (defaults everywhere else: 8 views, 30 deg per view, wrist_share 0.5, room light, 518x518, vertical axis):
  occlusion       per object, scan-average hand coverage aimed at 0/15/30/45/60 %, gyro seeds 0 and 1
  turn_and_views  per object, low (15 %) and middle (30 %) coverage, turn 15/30/60 deg x 4/8/16 views,
                  combinations whose total turn exceeds MAX_TOTAL_TURN skipped
  clip            per object, 15/30/45 % coverage, 60 frames at 3 deg per frame on average, frames even in
                  time but not in rotation (speed cycles twice over the clip)
  lighting        per object, middle coverage, light fixed to the room / to the object
  wrist_share     per object, middle coverage, wrist_share 0.2 and 0.8
Coverage targets are reached by searching --curl, --grip_shift and --phase per object (low-resolution
segmentation renders), preferring the grip closest to a reference grip. The 0 % level hides the hand.
"""
import argparse
import contextlib
import csv
import io
import json
import os
import shutil
import sys
import time

SIM = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SIM)
import make_scan as M  # noqa: E402  (sets MUJOCO_GL)
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import scene as S  # noqa: E402
import check_scan as C  # noqa: E402

OUT = os.path.join(SIM, "out", "sweep_v1")
OBJECTS = ["nips_box", "white_mug", "pill_bottle", "mario_figure", "wooden_sheep", "gaming_mouse"]
DEFAULT = {"views": 8, "turn": 30.0, "wrist_share": 0.5, "light": "room", "size": "518x518", "axis": "vertical"}
LEVELS = [0, 15, 30, 45, 60]                 # occlusion set targets, % scan-average hand coverage
TV_LEVELS = {"low": 15, "middle": 30}         # turn_and_views set
CLIP_LEVELS = [15, 30, 45]
MIDDLE = 30
TURNS, VIEWS = [15, 30, 60], [4, 8, 16]
# Largest total turn the scene supports without the forearm covering the object: measured at the neutral
# grip (curl 1, shift 0, phase 0, wrist_share 0.5), the forearm hides <= 1 % of every object at 180 deg
# and up to 17 % (mug) at 210 deg. Re-measured on every full run (see measure_turn_limit).
MAX_TOTAL_TURN = 180.0
FA_CAP_SUPPORTED = 0.01   # worst-frame forearm coverage allowed when searching grips for <= 180 deg scans
CLIP = {"views": 60, "turn": 3.0, "wobble_cycles": 2, "speed_wobble": 0.6}

# grip search grid
CURLS = [0.25, 0.5, 0.75, 1.0]
SHIFTS = [-0.04, -0.02, 0.0, 0.02, 0.04]     # kept only if |shift| <= object height / 2 - 1.5 cm
PHASES = list(range(-180, 180, 15))
PROBE_RES = 128
TOL = 0.015
NEUTRAL = {"curl": 1.0, "grip_shift": 0.0, "phase": 0.0}
GEOMS = {  # search geometry -> views, turn, wobble_cycles, frame step used in the search
    "v8_t30": (8, 30.0, 0, 1), "v4_t15": (4, 15.0, 0, 1), "v8_t15": (8, 15.0, 0, 1),
    "v4_t30": (4, 30.0, 0, 1), "v4_t60": (4, 60.0, 0, 1), "clip": (CLIP["views"], CLIP["turn"], CLIP["wobble_cycles"], 3),
}
SETTING_KEYS = ["object", "views", "turn", "curl", "wrist_share", "light", "size", "seed", "axis", "grip_depth",
             "grip_shift", "grip_spin", "phase", "cam_dist", "cam_elev", "fovy", "turn_rate", "speed_wobble",
             "wobble_cycles", "gyro_rate", "gyro_bias_dps", "gyro_noise_dps", "hand_look", "hide_hand"]
GEOM_ID = int(mujoco.mjtObj.mjOBJ_GEOM)


def geom_key(views, turn):
    return f"v{views}_t{int(turn)}"


# ------------------------------------------------------------------ coverage probe
class Prober:
    """Low-resolution segmentation renders of one (object, curl, grip_shift) grasp; phase, views, turn
    and wrist_share are changed in place. Same coverage definitions as make_scan.py."""
    free_cache = {}

    def __init__(self, obj, curl, shift, res=PROBE_RES):
        self.cfg = M.parse_args(["--object", obj, "--curl", str(curl), "--grip_shift", str(shift),
                                 "--wrist_share", "0.5", "--size", f"{res}x{res}", "--out", os.devnull])
        sc = self.sc = M.Scan(self.cfg)
        sc.schedule(); sc.pose_frame(0.0); sc.close_hand()
        self.r = mujoco.Renderer(sc.model, res, res)
        self.o_all, self.o_no = mujoco.MjvOption(), mujoco.MjvOption()
        self.o_no.geomgroup[2] = 0
        self.key = (obj, res)

    def close(self):
        self.r.close()

    def _seg(self, opt):
        self.r.update_scene(self.sc.data, camera="cam", scene_option=opt)
        self.r.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0  # shadows do not change segmentation
        self.r.enable_segmentation_rendering()
        s = self.r.render()
        self.r.disable_segmentation_rendering()
        return np.where((s[..., 1] == GEOM_ID) & (s[..., 0] >= 0), s[..., 0], -1)

    def run(self, phase, views, turn, wrist_share=0.5, wobble_cycles=0, step=1):
        c, sc = self.cfg, self.sc
        c.phase, c.views, c.turn, c.wrist_share, c.wobble_cycles = float(phase), views, float(turn), wrist_share, wobble_cycles
        sc.rig = S.Rig(c, sc.verts)
        sc.schedule()
        ks = sorted(set(range(0, views, step)) | {views - 1})
        cov, fa = [], []
        for k in ks:
            sc.pose_frame(sc.frame_theta(k))
            fk = self.key + (tuple(np.round(sc.data.xmat[sc.obj_body], 6)),)
            if fk not in self.free_cache:
                self.free_cache[fk] = self._seg(self.o_no) == sc.obj_geom
            free = self.free_cache[fk]
            a = self._seg(self.o_all)
            n_free = free.sum()
            cov.append(1 - (a == sc.obj_geom).sum() / n_free)
            fa.append((free & (a >= 0) & sc.forearm_geom[np.clip(a, 0, None)]).sum() / n_free)
        return np.array(cov), np.array(fa)


def shifts_for(obj):
    verts = S.read_obj_vertices(os.path.join(S.GSO_DIR, S.OBJECTS[obj][0], "model.obj")) @ S.mesh_rot(obj).T
    h = np.ptp(verts[:, 2])
    return [s for s in SHIFTS if abs(s) <= h / 2 - 0.015]


def grid_search(obj, path):
    """Mean / worst-frame coverage for every grid grasp, phase and search geometry. Cached as JSON."""
    if os.path.exists(path):
        return json.load(open(path))
    rows, t0 = [], time.time()
    for curl in CURLS:
        for shift in shifts_for(obj):
            p = Prober(obj, curl, shift)
            for g, (views, turn, wc, step) in GEOMS.items():
                for ph in PHASES:
                    cov, fa = p.run(ph, views, turn, 0.5, wc, step)
                    rows.append({"geom": g, "curl": curl, "grip_shift": shift, "phase": float(ph),
                                 "cov_mean": float(cov.mean()), "cov_min": float(cov.min()), "cov_max": float(cov.max()),
                                 "fa_max": float(fa.max())})
            p.close()
    Prober.free_cache.clear()
    print(f"[sweep] grid search {obj}: {len(rows)} grasps in {time.time() - t0:.0f} s")
    json.dump(rows, open(path, "w"))
    return rows


def wrap180(a):
    return (a + 180.0) % 360.0 - 180.0


def grip_dist(r, ref):
    return abs(wrap180(r["phase"] - ref["phase"])) / 15 + abs(r["grip_shift"] - ref["grip_shift"]) / 0.02 \
        + abs(r["curl"] - ref["curl"]) / 0.25


def select(rows, geom, target, fa_cap, ref):
    """Grasp within TOL of the target closest to the reference grip; else the closest to the target."""
    ok = [r for r in rows if r["geom"] == geom and r["fa_max"] <= fa_cap + 1e-9]
    near = [r for r in ok if abs(r["cov_mean"] - target) <= TOL]
    if near:
        return min(near, key=lambda r: (grip_dist(r, ref), abs(r["cov_mean"] - target)))
    return min(ok, key=lambda r: (abs(r["cov_mean"] - target), grip_dist(r, ref)))


def refine(obj, best, geom, target, fa_cap):
    """Finer phase / curl steps around a grasp that missed the target by more than 0.01."""
    if abs(best["cov_mean"] - target) <= 0.01:
        return best
    views, turn, wc, step = GEOMS[geom]
    cands = [best]
    for curl in sorted({min(1.0, max(0.0, best["curl"] + d)) for d in (-0.125, 0.0, 0.125)}):
        p = Prober(obj, curl, best["grip_shift"])
        for dph in (-10, -5, 0, 5, 10):
            cov, fa = p.run(best["phase"] + dph, views, turn, 0.5, wc, step)
            if fa.max() <= fa_cap + 1e-9:
                cands.append(dict(best, curl=curl, phase=float(wrap180(best["phase"] + dph)), cov_mean=float(cov.mean()),
                                  cov_min=float(cov.min()), cov_max=float(cov.max()), fa_max=float(fa.max()), refined=True))
        p.close()
    return min(cands, key=lambda r: abs(r["cov_mean"] - target))


def measure_turn_limit():
    """Worst-frame forearm coverage at the neutral grip for each object and total turn (2-view probe)."""
    out = {}
    for obj in OBJECTS:
        p = Prober(obj, NEUTRAL["curl"], NEUTRAL["grip_shift"])
        out[obj] = {}
        for T in (165, 180, 195, 210, 225):
            _, fa = p.run(0.0, 2, T)
            out[obj][str(T)] = round(float(fa.max()), 4)
        p.close()
    return out


def search_all(search_dir):
    os.makedirs(search_dir, exist_ok=True)
    path = os.path.join(search_dir, "grips.json")
    if os.path.exists(path):
        return json.load(open(path))
    limit = measure_turn_limit()
    supported = min(max([int(T) for T, fa in d.items() if fa <= FA_CAP_SUPPORTED] or [0]) for d in limit.values())
    if supported < MAX_TOTAL_TURN:
        sys.exit(f"measured turn limit {supported} deg < MAX_TOTAL_TURN {MAX_TOTAL_TURN}: {limit}")
    grips = {"forearm_vs_total_turn_neutral_grip": limit, "max_total_turn_supported": supported,
             "fa_cap_supported": FA_CAP_SUPPORTED, "tolerance": TOL, "probe_res": PROBE_RES, "objects": {}}
    for obj in OBJECTS:
        rows = grid_search(obj, os.path.join(search_dir, f"grid_{obj}.json"))
        neutral_fa = next(r["fa_max"] for r in rows if r["geom"] == "v8_t30" and r["curl"] == 1.0
                          and r["grip_shift"] == 0.0 and r["phase"] == 0.0)
        cap_default = max(FA_CAP_SUPPORTED, neutral_fa)  # 210 deg scans: no worse than the neutral grip
        g = grips["objects"][obj] = {"fa_cap_default_turn": cap_default, "occlusion": {}, "turn_and_views": {}, "clip": {}}
        for lvl in LEVELS[1:]:
            g["occlusion"][str(lvl)] = refine(obj, select(rows, "v8_t30", lvl / 100, cap_default, NEUTRAL),
                                              "v8_t30", lvl / 100, cap_default)
        for name, lvl in TV_LEVELS.items():
            ref = g["occlusion"][str(lvl)]
            for turn in TURNS:
                for views in VIEWS:
                    gk = geom_key(views, turn)
                    if turn * (views - 1) <= MAX_TOTAL_TURN:
                        g["turn_and_views"][f"{name}_{gk}"] = refine(
                            obj, select(rows, gk, lvl / 100, FA_CAP_SUPPORTED, ref), gk, lvl / 100, FA_CAP_SUPPORTED)
        for lvl in CLIP_LEVELS:
            g["clip"][str(lvl)] = refine(obj, select(rows, "clip", lvl / 100, FA_CAP_SUPPORTED, g["occlusion"][str(lvl)]),
                                         "clip", lvl / 100, FA_CAP_SUPPORTED)
        print(f"[sweep] grips {obj}: " + ", ".join(f"{k}%->{v['cov_mean']:.3f}" for k, v in g["occlusion"].items()))
    json.dump(grips, open(path, "w"), indent=1)
    return grips


# ------------------------------------------------------------------ plan
def grip_args(gr):
    return {"curl": gr["curl"], "grip_shift": gr["grip_shift"], "phase": gr["phase"]}


def build_plan(grips):
    """List of scans: scan_id, set, object, level, target, make_scan args, search estimate, notes."""
    plan, skipped = [], []
    hidden = {"curl": 1.0, "grip_shift": 0.0, "phase": 0.0, "hide_hand": True}
    for obj in OBJECTS:
        go = (grips or {}).get("objects", {}).get(obj)
        pick = lambda part, key: go[part][key] if go else None  # noqa: E731

        def add(sid, set_name, level, target, args, est, notes=""):
            a = dict(DEFAULT, object=obj, seed=0)
            a.update(args)
            if est is not None and "hide_hand" not in args:
                a.update(grip_args(est))
            plan.append({"scan_id": sid, "set": set_name, "object": obj, "level": level, "target": target,
                         "args": a, "est": est, "notes": notes})

        for lvl in LEVELS:
            for seed in (0, 1):
                args = dict(hidden) if lvl == 0 else {}
                args["seed"] = seed
                add(f"occlusion_{obj}_cov{lvl:02d}_seed{seed}", "occlusion", f"{lvl}%", lvl / 100, args,
                    None if lvl == 0 else pick("occlusion", str(lvl)),
                    "hand hidden (posed, not rendered)" if lvl == 0 else "")
        for name, lvl in TV_LEVELS.items():
            for turn in TURNS:
                for views in VIEWS:
                    total = turn * (views - 1)
                    if total > MAX_TOTAL_TURN:
                        skipped.append((obj, name, turn, views, total))
                        continue
                    gk = geom_key(views, turn)
                    add(f"turnviews_{obj}_{name}_turn{turn:02d}_views{views:02d}", "turn_and_views", name, lvl / 100,
                        {"views": views, "turn": float(turn)}, pick("turn_and_views", f"{name}_{gk}"))
        for lvl in CLIP_LEVELS:
            add(f"clip_{obj}_cov{lvl:02d}", "clip", f"{lvl}%", lvl / 100,
                {"views": CLIP["views"], "turn": CLIP["turn"], "wobble_cycles": CLIP["wobble_cycles"],
                 "speed_wobble": CLIP["speed_wobble"]}, pick("clip", str(lvl)))
        mid = pick("occlusion", str(MIDDLE))
        for light in ("room", "object"):
            add(f"lighting_{obj}_{light}", "lighting", f"{MIDDLE}%", MIDDLE / 100, {"light": light}, mid,
                f"same settings as occlusion_{obj}_cov{MIDDLE}_seed0" if light == "room" else "")
        for ws in (0.2, 0.8):
            add(f"wrist_{obj}_share{int(ws * 100):02d}", "wrist_share", f"{MIDDLE}%", MIDDLE / 100,
                {"wrist_share": ws}, mid, "grip searched at wrist_share 0.5; joint limits ignored" if ws == 0.8 else
                "grip searched at wrist_share 0.5")
    return plan, skipped


def argv_for(a, out):
    argv = []
    for k, v in a.items():
        if k == "hide_hand":
            argv += ["--hide_hand"] if v else []
        else:
            argv += [f"--{k}", str(v)]
    return argv + ["--out", out]


def est_mb(p):
    return p["args"]["views"] * 0.32 + 2.3


# ------------------------------------------------------------------ outputs
def run_checks(scan):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        try:
            rc = C.main(scan)
        except Exception as e:  # a crash counts as a failure of every check
            print(f"(a) FAIL error {e!r}\n(b) FAIL\n(c) FAIL")
            rc = 1
    lines = {ln[:3]: ln for ln in buf.getvalue().splitlines() if ln[:3] in ("(a)", "(b)", "(c)")}
    res = {k: ("PASS" if lines.get(k, "").startswith(f"{k} PASS") else "FAIL") for k in ("(a)", "(b)", "(c)")}
    return res, lines, rc == 0


def scan_stats(gt):
    cov = np.array([f["hand_coverage"] for f in gt["frames"]], float)
    fa = np.array([f.get("forearm_coverage", 0.0) for f in gt["frames"]], float)
    return {"cov_mean": cov.mean(), "cov_min": cov.min(), "cov_max": cov.max(), "fa_max": fa.max(),
            "total_turn_deg": gt["frames"][-1]["turn_deg"], "frames": len(gt["frames"])}


def write_outputs(plan, skipped, grips, check_rows):
    man = os.path.join(OUT, "manifest.csv")
    cols = ["scan_id", "set", "object", "texture", "level", "target_coverage", "achieved_coverage_mean",
            "coverage_min_frame", "coverage_max_frame", "forearm_coverage_max_frame", "total_turn_deg", "frames",
            "search_estimate_coverage"] + SETTING_KEYS + ["notes"]
    stats = {}
    with open(man, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for p in plan:
            gt = json.load(open(os.path.join(OUT, p["scan_id"], "gt.json")))
            st = stats[p["scan_id"]] = scan_stats(gt)
            cfg = gt["config"]
            notes = p["notes"]
            searched = p["set"] in ("occlusion", "turn_and_views", "clip") and p["target"] > 0
            if searched and abs(st["cov_mean"] - p["target"]) > 0.02:
                notes = "; ".join(x for x in [notes, "target missed by more than 2 points (closest grip under the "
                                              "forearm limit)"] if x)
            est = "" if p["est"] is None or p["set"] == "wrist_share" else f"{p['est']['cov_mean']:.4f}"
            w.writerow([p["scan_id"], p["set"], p["object"], S.OBJECTS[p["object"]][1], p["level"], p["target"],
                        f"{st['cov_mean']:.4f}", f"{st['cov_min']:.4f}", f"{st['cov_max']:.4f}", f"{st['fa_max']:.4f}",
                        f"{st['total_turn_deg']:.1f}", st["frames"],
                        est]
                       + [cfg.get(k, "") for k in SETTING_KEYS] + [notes])
    with open(os.path.join(OUT, "checks.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["scan_id", "a_camera_projection", "b_object_gyro", "c_forearm_gyro", "all_pass",
                    "a_detail", "b_detail", "c_detail"])
        for r in check_rows:
            w.writerow(r)
    # manifest notes: skipped combinations
    lim = grips["forearm_vs_total_turn_neutral_grip"]
    sk = sorted({(t, v, tot) for _, _, t, v, tot in skipped})
    notes_txt = [
        "# Manifest notes (sweep_v1)", "",
        f"Turn and view-count set: combinations whose total turn (turn per view x (views - 1)) exceeds "
        f"{MAX_TOTAL_TURN:.0f} deg are skipped. Past that the forearm swings in front of the object. "
        "Worst-frame share of the object hidden by the forearm at the neutral grip (curl 1, no shift, phase 0, "
        "wrist_share 0.5), by total turn:", "",
        "| object | " + " | ".join(f"{T} deg" for T in lim[OBJECTS[0]]) + " |",
        "|---|" + "---|" * len(lim[OBJECTS[0]])]
    notes_txt += [f"| {o} | " + " | ".join(f"{100 * v:.1f}%" for v in lim[o].values()) + " |" for o in OBJECTS]
    notes_txt += ["", "Skipped combinations (each skipped for every object, at both low and middle coverage):", ""]
    notes_txt += [f"- turn {t} deg x {v} views = {tot:.0f} deg total" for t, v, tot in sk]
    notes_txt += ["", f"That is {len(skipped)} skipped scans ({len(sk)} combinations x {len(TV_LEVELS)} levels x "
                  f"{len(OBJECTS)} objects). Note 30 deg x 8 views (210 deg) is the default used by the occlusion, "
                  "lighting and wrist-share sets; there the forearm can cover part of the object in the last frames "
                  "(see forearm_coverage_max_frame and per-frame forearm_coverage in gt.json)."]
    open(os.path.join(OUT, "manifest_notes.md"), "w").write("\n".join(notes_txt) + "\n")
    write_summary(plan, stats, grips, sk)
    return stats


def write_summary(plan, stats, grips, sk):
    L = ["# Coverage: target against achieved", "",
         "Scan-average hand coverage (share of the object's hand-free silhouette hidden by the hand or forearm), "
         "from the full-resolution renders. The 0 % level hides the hand. Grips (curl, grip shift in cm, phase in deg) "
         "were found by searching per object; both gyro seeds render identical images.", "",
         "## Occlusion set (8 views x 30 deg)", "",
         "| object | " + " | ".join(f"{l} %" for l in LEVELS) + " |", "|---|" + "---|" * len(LEVELS)]
    for obj in OBJECTS:
        cells = []
        for lvl in LEVELS:
            p = next(q for q in plan if q["set"] == "occlusion" and q["object"] == obj and q["level"] == f"{lvl}%")
            st, a = stats[p["scan_id"]], p["args"]
            cells.append(f"{100 * st['cov_mean']:.1f}" + ("" if lvl == 0 else
                         f" ({a['curl']:g}, {100 * a['grip_shift']:g}, {a['phase']:g})"))
        L.append(f"| {obj} | " + " | ".join(cells) + " |")
    L += ["", "Worst-frame forearm share in these scans (the default 210 deg turn passes the 180 deg limit): "
          + ", ".join(f"{obj} up to {100 * max(stats[q['scan_id']]['fa_max'] for q in plan if q['set'] == 'occlusion' and q['object'] == obj):.1f} %"
                      for obj in OBJECTS) + ".", ""]
    combos = sorted({q["scan_id"].split("_turn")[1] for q in plan if q["set"] == "turn_and_views"})
    L += ["## Turn and view-count set (grip searched per combination)", "", "| object | level | " + " | ".join(
        c.replace("_views", " deg x ") + " views" for c in combos) + " |"]
    L.append("|---|---|" + "---|" * len(combos))
    for obj in OBJECTS:
        for name, lvl in TV_LEVELS.items():
            cells = [f"{100 * stats[f'turnviews_{obj}_{name}_turn{c}']['cov_mean']:.1f}" for c in combos]
            L.append(f"| {obj} | {name} ({lvl} %) | " + " | ".join(cells) + " |")
    L += ["", "## Continuous clips (60 frames, 3 deg per frame on average)", "",
          "| object | " + " | ".join(f"{l} %" for l in CLIP_LEVELS) + " |", "|---|" + "---|" * len(CLIP_LEVELS)]
    for obj in OBJECTS:
        L.append(f"| {obj} | " + " | ".join(f"{100 * stats[f'clip_{obj}_cov{l:02d}']['cov_mean']:.1f}" for l in CLIP_LEVELS) + " |")
    L += ["", f"## Lighting and wrist-share sets (middle grip, target {MIDDLE} %)", "",
          "| object | room light | object light | wrist share 0.2 | wrist share 0.8 |", "|---|---|---|---|---|"]
    for obj in OBJECTS:
        ids = [f"lighting_{obj}_room", f"lighting_{obj}_object", f"wrist_{obj}_share20", f"wrist_{obj}_share80"]
        L.append(f"| {obj} | " + " | ".join(f"{100 * stats[i]['cov_mean']:.1f}" for i in ids) + " |")
    L += ["", "## Skipped turn and view-count combinations", "",
          f"Total turn above {MAX_TOTAL_TURN:.0f} deg (forearm in front of the object), skipped for every object and "
          "both levels:", ""] + [f"- {t} deg x {v} views = {tot:.0f} deg" for t, v, tot in sk]
    open(os.path.join(OUT, "coverage_summary.md"), "w").write("\n".join(L) + "\n")


SHEET_PICK = {"occlusion": lambda o: f"occlusion_{o}_cov{MIDDLE}_seed0",
              "turn_and_views": lambda o: f"turnviews_{o}_middle_turn15_views08",
              "clip": lambda o: f"clip_{o}_cov{MIDDLE}",
              "lighting": lambda o: f"lighting_{o}_object",
              "wrist_share": lambda o: f"wrist_{o}_share80"}


def write_sheets():
    d = os.path.join(OUT, "_sheets")
    os.makedirs(d, exist_ok=True)
    for set_name, f in SHEET_PICK.items():
        for obj in OBJECTS:
            src = os.path.join(OUT, f(obj), "contact_sheet.png")
            dst = os.path.join(d, f"{set_name}__{f(obj)}.png")
            if os.path.exists(dst):
                os.remove(dst)
            os.link(src, dst)  # hard link: no extra disk


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry", action="store_true", help="print the plan and count only")
    a = ap.parse_args()
    search_dir = os.path.join(OUT, "_search")
    gp = os.path.join(search_dir, "grips.json")
    grips = json.load(open(gp)) if os.path.exists(gp) else None
    plan, skipped = build_plan(grips)
    need_mb = sum(est_mb(p) for p in plan if not os.path.exists(os.path.join(OUT, p["scan_id"], "gt.json")))
    free_gb = shutil.disk_usage(os.path.dirname(OUT)).free / 1e9
    if a.dry:
        print(f"{'scan_id':48s} {'set':15s} target  curl  shift  phase  views turn  light  ws   seed hide")
        for p in plan:
            g = p["args"]
            grip = (f"{g['curl']:5.3g} {g['grip_shift']:6.3g} {g['phase']:6.4g}" if "curl" in g
                    else "  (grip searched on the first full run)")
            print(f"{p['scan_id']:48s} {p['set']:15s} {p['target']:5.2f} {grip} {g['views']:5d} {g['turn']:4g} "
                  f"{g['light']:6s} {g['wrist_share']:4.2g} {g['seed']:4d} {int(g.get('hide_hand', False)):4d}")
        counts = {}
        for p in plan:
            counts[p["set"]] = counts.get(p["set"], 0) + 1
        print("\nscans per set:", counts, "total", len(plan))
        print("skipped turn/view combinations (total turn > %g deg):" % MAX_TOTAL_TURN,
              sorted({(t, v, tot) for _, _, t, v, tot in skipped}), f"-> {len(skipped)} scans not made")
        print(f"still to render: ~{need_mb / 1e3:.2f} GB; free now {free_gb:.1f} GB")
        return
    if free_gb - need_mb / 1e3 < 10:
        sys.exit(f"stop: the sweep needs ~{need_mb / 1e3:.1f} GB and would leave {free_gb - need_mb / 1e3:.1f} GB free (< 10 GB)")
    os.makedirs(OUT, exist_ok=True)
    grips = search_all(search_dir)
    plan, skipped = build_plan(grips)
    t0 = time.time()
    for i, p in enumerate(plan):
        out = os.path.join(OUT, p["scan_id"])
        if os.path.exists(os.path.join(out, "gt.json")):
            continue
        if os.path.exists(out):
            shutil.rmtree(out)  # partial folder from an interrupted run
        with contextlib.redirect_stdout(io.StringIO()):
            M.Scan(M.parse_args(argv_for(p["args"], out))).run()
        print(f"[sweep] {i + 1}/{len(plan)} {p['scan_id']} ({time.time() - t0:.0f} s)", flush=True)
    check_rows = []
    for p in plan:
        res, lines, ok = run_checks(os.path.join(OUT, p["scan_id"]))
        check_rows.append([p["scan_id"], res["(a)"], res["(b)"], res["(c)"], "PASS" if ok else "FAIL",
                           lines.get("(a)", ""), lines.get("(b)", ""), lines.get("(c)", "")])
    write_outputs(plan, skipped, grips, check_rows)
    write_sheets()
    n = {k: sum(r[i] == "PASS" for r in check_rows) for i, k in [(1, "a"), (2, "b"), (3, "c"), (4, "all")]}
    print(f"[sweep] {len(plan)} scans; checks passed: {n}")


if __name__ == "__main__":
    main()
