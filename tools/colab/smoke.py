"""Runtime: one-scan smoke test of the real VGGT call (snack box, 0 % and 15 % hand coverage), all four modes,
then score and print diagnostics: loader check, decode-port check, frame-0 offset, per-frame predicted vs true
turn angle and axis, scored rotation / position error."""
import glob, json, os, subprocess, sys
import numpy as np
ROOT = "/content/vggt_run"
os.chdir(ROOT)
env = dict(os.environ, HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HUB_OFFLINE="1", PYTHONUNBUFFERED="1", MUJOCO_GL="egl")
D = "sim/out/sweep_v1_mj41"
scans = [f"{D}/occlusion_nips_box_cov00_seed0", f"{D}/occlusion_nips_box_cov15_seed0"]
OUTR = "track/smoke"


def run(cmd):
    print("+", " ".join(cmd), flush=True)
    r = subprocess.run(cmd, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    print(r.stdout[-6000:], flush=True)
    if r.returncode:
        raise SystemExit(f"rc {r.returncode}")


run([sys.executable, "track/run_vggt.py", "--scan", *scans, "--scan_root", D, "--modes", "raw", "object",
     "object_hand", "object_crop", "--weights", "weights/VGGT-1B", "--out_root", OUTR])
preds = sorted(glob.glob(f"{OUTR}/*/*/pred.json"))
preds = [p for p in preds if "/_warmup/" not in p]
run([sys.executable, "track/score.py", "--pred", *preds, "--out", f"{OUTR}/smoke_scores.jsonl",
     "--summary_json", f"{OUTR}/smoke_summary.json"])
sys.path.insert(0, "track")
import common as C
lines = [json.loads(s) for s in open(f"{OUTR}/smoke_scores.jsonl")]
rep = []
for p in preds:
    doc = json.load(open(p))
    gt = C.load_gt(os.path.join(ROOT, doc["scan_dir"]))
    R, _ = C.pred_rotations(doc)
    Rh = R @ R[0].T
    Rt = np.array([f["R_rel_cam"] for f in gt["frames"]])
    ax_t = np.array(gt["turn_axis_cam"])
    per = []
    for k in range(1, len(R)):
        v = C.log(Rh[k]); a = np.degrees(np.linalg.norm(v))
        vt = C.log(Rt[k]); at = np.degrees(np.linalg.norm(vt))
        cosax = float(v @ vt / (np.linalg.norm(v) * np.linalg.norm(vt) + 1e-12))
        per.append({"k": k, "true_deg": round(at, 2), "pred_deg": round(float(a), 2),
                    "axis_cos_vs_true": round(cosax, 3),
                    "err_deg": round(next(x["err_deg"] for x in lines if x["pred_file"].endswith(p) and x["frame"] == k), 2)})
    m = doc["meta"]
    rep.append({"pred": p, "checks": m["checks"], "frame0_offset_deg": m["frame0_extrinsic_offset_deg"],
                "model_wall_s": m["timing"]["model_wall_s"], "peak_gpu_mem_mib": m["timing"]["peak_gpu_mem_mib"],
                "model_info": m["model_info"], "frames": per,
                "fov_pred_vs_input": [(round(f["extra"]["fov_w_deg_pred"], 2), round(f["extra"]["fov_w_deg_input"], 2))
                                      for f in doc["frames"][:2]],
                "pos_err_mm": [None if x["pos_err_mm"] is None else round(x["pos_err_mm"], 2) for x in lines
                               if x["pred_file"].endswith(p)],
                "add_mm": [None if x["add_mm"] is None else round(x["add_mm"], 2) for x in lines if x["pred_file"].endswith(p)],
                "scale": next(x["pos_scale_m_per_unit"] for x in lines if x["pred_file"].endswith(p))})
json.dump(rep, open(f"{OUTR}/smoke_analysis.json", "w"), indent=1)
for r in rep:
    print("\n==", r["pred"])
    print("  checks", r["checks"], "frame0 offset deg", round(r["frame0_offset_deg"], 3),
          "wall", round(r["model_wall_s"], 3), "peak MiB", round(r["peak_gpu_mem_mib"]))
    print("  fov pred/input (first frames)", r["fov_pred_vs_input"], "scale m/unit", r["scale"])
    for f in r["frames"]:
        print("   ", f)
    print("  pos_err_mm", r["pos_err_mm"]); print("  add_mm", r["add_mm"])
print("SMOKE DONE", flush=True)
