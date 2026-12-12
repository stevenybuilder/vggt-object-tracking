"""Extra scores for the test split (re-aimed crop): symmetry-aware error, in-plane (roll) vs in-depth split, per object,
object-balanced medians, and position baselines. Stored records only. argv[1] = HOT3D object_models_eval/models_info.json."""
import glob, json, os, sys, collections
import numpy as np
P = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))); info = json.load(open(sys.argv[1]))
def ang(R): return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))
def tw(R): return np.degrees(np.arctan2(R[1, 0] - R[0, 1], R[0, 0] + R[1, 1])), np.degrees(np.arccos(np.clip(R[2, 2], -1, 1)))
rows = []
for npz in sorted(glob.glob(f"{P}/track/results_hot3d_test/object_crop/*/vggt_object_crop_white/raw_outputs_slim.npz")):
    tid = npz.split("/")[-3]; oid = str(int(tid.split("_obj")[1][:2])); o = tid.split("_", 2)[-1]; v = info[oid]
    syms = [np.eye(3)] + [np.array(m).reshape(4, 4)[:3, :3] for m in v.get("symmetries_discrete", [])]
    cont = [np.array(c["axis"], float) for c in v.get("symmetries_continuous", [])]
    V = np.load(npz)["V_virtual_from_orig"]; G = json.load(open(f"{P}/data/hot3d_scans_test/{tid}/gt.json")); F = G["frames"]
    rec = G["source"].get("recording") or G["source"].get("sequence_id")
    Pr = json.load(open(os.path.join(os.path.dirname(npz), "pred.json")))["frames"]; R0 = np.array(F[0]["T_cam_obj"])[:3, :3]
    for k in range(1, len(F)):
        Rk = np.array(F[k]["T_cam_obj"])[:3, :3]; Rt = Rk @ R0.T; Rp = np.array(Pr[k]["R_rel_cam"])
        Re = Rk.T @ Rp @ R0; Rn = Rk.T @ R0
        es = min(ang(S.T @ Re) for S in syms); ns = min(ang(S.T @ Rn) for S in syms)
        if cont:
            a = cont[0] / np.linalg.norm(cont[0])
            es = min(es, float(np.degrees(np.arccos(np.clip(a @ (Re @ a), -1, 1))))); ns = min(ns, float(np.degrees(np.arccos(np.clip(a @ (Rn @ a), -1, 1)))))
        tn, sn = tw(V[k] @ Rt @ V[0].T); tg, sg = tw(V[k] @ Rp @ V[0].T)
        rows.append((o, rec, ang(Rp @ Rt.T), ang(Rt), es, ns, tn, sn, tg, sg))
o = np.array([r[0] for r in rows]); rec = np.array([r[1] for r in rows]); a = np.array([r[2:] for r in rows], float)
print(f"tracks/frames/recordings/objects: {len(set(glob.glob(P+'/track/results_hot3d_test/object_crop/*')))} {len(a)} {len(set(rec))} {len(set(o))}")
print(f"pooled: err {np.median(a[:,0]):.1f}, norot {np.median(a[:,1]):.1f}, >30 {100*np.mean(a[:,0]>30):.1f}% | sym-aware err {np.median(a[:,2]):.1f}, norot {np.median(a[:,3]):.1f}, >30 {100*np.mean(a[:,2]>30):.1f}%, ratio {np.median(a[:,2])/np.median(a[:,3]):.2f}")
m = a[:, 1] > 15; r = m & (np.abs(a[:, 4]) > 10)
def rr(mask): return np.median(a[mask, 6] / a[mask, 4]) if mask.sum() else float("nan")
print(f"roll (need>15: {m.sum()}): roll need/give {np.median(np.abs(a[m,4])):.1f}/{np.median(np.abs(a[m,6])):.1f}; in-depth need/give {np.median(a[m,5]):.1f}/{np.median(a[m,7]):.1f}; roll ratio {rr(r):.2f} (n={r.sum()}), same sign {np.mean(np.sign(a[r,4])==np.sign(a[r,6])):.2f}")
sh = np.abs(a[:, 4]) / (np.abs(a[:, 4]) + a[:, 5])
print("err by roll share:", " / ".join(f"{np.median(a[m&(sh>=lo)&(sh<hi),0]):.1f} (n={int((m&(sh>=lo)&(sh<hi)).sum())})" for lo, hi in [(0,.25),(.25,.5),(.5,.75),(.75,1.01)]))
print("per object: frames share err norot ratio sym-err rollratio")
pe, pn, pr_, prat = [], [], [], []
for ob in sorted(set(o), key=lambda x: -np.sum(o == x)):
    s = o == ob; e = np.median(a[s, 0]); n = np.median(a[s, 1]); q = rr(s & r)
    pe.append(e); pn.append(n); prat.append(e / n); pr_.append(q)
    print(f"  {ob:22s} {s.sum():5d} {s.mean():.3f} {e:6.1f} {n:6.1f} {e/n:5.2f} {np.median(a[s,2]):6.1f} {q:6.2f}")
print(f"object-balanced: median of per-object err {np.median(pe):.1f}, norot {np.median(pn):.1f}, per-object ratio median {np.median(prat):.2f}, roll ratio {np.nanmedian(pr_):.2f}")
rng = np.random.default_rng(0); recs = sorted(set(rec)); idx = {x: np.where(rec == x)[0] for x in recs}; bs = []
for _ in range(2000):
    ii = np.concatenate([idx[x] for x in rng.choice(recs, len(recs))]); b = a[ii]; q = (b[:, 1] > 15) & (np.abs(b[:, 4]) > 10)
    bs.append((np.median(b[q, 6] / b[q, 4]), np.median(b[:, 2])))
bs = np.array(bs); print(f"recording bootstrap: roll ratio [{np.percentile(bs[:,0],2.5):.2f}, {np.percentile(bs[:,0],97.5):.2f}], sym-aware err [{np.percentile(bs[:,1],2.5):.1f}, {np.percentile(bs[:,1],97.5):.1f}]")
# Position: VGGT (one fitted scale per track, as score.py position_errors) vs no motion vs the object's box alone
# (direction from the box centre; range from frame 0, or from frame 0 scaled by box size).
for mode, sub in [("raw", "vggt_raw"), ("object", "vggt_object_white"), ("object_crop", "vggt_object_crop_white")]:
    e, nm, b0, bz = [], [], [], []
    for p in sorted(glob.glob(f"{P}/track/results_hot3d_test/{mode}/*/{sub}/pred.json")):
        tid = p.split("/")[-3]; G = json.load(open(f"{P}/data/hot3d_scans_test/{tid}/gt.json")); F = G["frames"]; Pr = json.load(open(p))["frames"]; K = G["intrinsics"]
        pc = np.array([f["T_cam_obj"] for f in F], float)[:, :3, 3]; R = np.array([f["R_rel_cam"] for f in Pr], float); t = np.array([f["t_rel_cam"] for f in Pr], float)
        Rh = np.einsum("kij,lj->kil", R, R[0]); th = t - np.einsum("kij,j->ki", Rh, t[0]); q = np.einsum("kij,j->ki", Rh, pc[0])
        s = np.sum(th[1:] * (pc - q)[1:]) / np.sum(th[1:] ** 2)
        e += list(np.linalg.norm(q + s * th - pc, axis=1)[1:]); nm += list(np.linalg.norm(pc - pc[0], axis=1)[1:])
        c = np.array([[f["bbox_xywh"][0] + f["bbox_xywh"][2] / 2, f["bbox_xywh"][1] + f["bbox_xywh"][3] / 2] for f in F], float)
        ray = np.stack([(c[:, 0] - K["cx"]) / K["fx"], (c[:, 1] - K["cy"]) / K["fy"], np.ones(len(c))], 1); ray /= np.linalg.norm(ray, axis=1, keepdims=True)
        sz = np.sqrt(np.array([f["bbox_xywh"][2] * f["bbox_xywh"][3] for f in F], float)); r0 = np.linalg.norm(pc[0])
        b0 += list(np.linalg.norm(ray * r0 - pc, axis=1)[1:]); bz += list(np.linalg.norm(ray * (r0 * sz[0] / np.maximum(sz, 1))[:, None] - pc, axis=1)[1:])
    print(f"position {mode}: VGGT {100*np.median(e):.2f} cm, no motion {100*np.median(nm):.2f}, box direction + frame-0 range {100*np.median(b0):.2f}, box direction + box-size range {100*np.median(bz):.2f}")
