"""Per-call GPU memory and wall time of the VGGT run, from _runtime_logs/timings.jsonl (one line per scan and mode).
  .venv-sim/bin/python track/results_vggt/_scripts/timing_table.py"""
import json, os
import numpy as np
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
T = [json.loads(s) for s in open(os.path.join(R, "_runtime_logs", "timings.jsonl"))]
seen = {}
for t in T:
    seen[(t["scan_id"], t["mode"])] = t  # last record wins if a call was repeated
T = list(seen.values())
print(f"{len(T)} calls; loader max diff over all calls {max(t['checks']['preprocess_replica_max_abs_diff'] for t in T)}; "
      f"frame-0 offset deg max {max(t['frame0_offset_deg'] for t in T):.4f}, median "
      f"{np.median([t['frame0_offset_deg'] for t in T]):.4f}; decode port max extrinsic diff "
      f"{max(t['checks']['decode_port_max_abs_diff_extrinsic'] for t in T):.2e}")
print("| input mode | frames | calls | model s median (max) | total s median (max) | peak GPU MiB (max) | reserved MiB (max) |")
print("|---|---|---|---|---|---|---|")
for mode in ["raw", "object", "object_hand", "object_crop"]:
    for n in sorted({t["n_frames"] for t in T}):
        g = [t for t in T if t["mode"] == mode and t["n_frames"] == n]
        if not g:
            continue
        a = lambda k: np.array([t[k] for t in g], float)  # noqa: E731
        print(f"| {mode} | {n} | {len(g)} | {np.median(a('model_wall_s')):.2f} ({a('model_wall_s').max():.2f}) | "
              f"{np.median(a('total_s')):.2f} ({a('total_s').max():.2f}) | {a('peak_gpu_mem_mib').max():.0f} | "
              f"{a('peak_gpu_reserved_mib').max():.0f} |")
tot = sum(t["total_s"] for t in T)
print(f"sum of per-call total wall time: {tot / 60:.1f} min; of model time: {sum(t['model_wall_s'] for t in T) / 60:.1f} min")
