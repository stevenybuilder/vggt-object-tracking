"""Compare the MuJoCo 3.10 sweep (sim/out/sweep_v1, Mac) with the MuJoCo 4.1 sweep (sim/out/sweep_v1_mj41, Colab L4).

  .venv-sim/bin/python track/results_vggt/_scripts/compare_mj310_mj41.py

gt.json: every numeric leaf compared; max |diff| reported per field (list indices collapsed). Skipped:
config.out (output path), mujoco_version, timing_ms_per_frame (wall-clock). gyro.csv and frame_times.csv
compared numerically. Pixels: rgb / mask / mask_objfree / markers of every frame of one scan per object.
Writes track/results_vggt/compare_mj310_mj41.json.
"""
import csv, json, os, re
import numpy as np
from PIL import Image

P = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
A, B = os.path.join(P, "sim/out/sweep_v1"), os.path.join(P, "sim/out/sweep_v1_mj41")
SKIP = {"config.out", "mujoco_version"}
SKIP_PREFIX = ("timing_ms_per_frame",)
PIX_SCANS = [f"occlusion_{o}_cov30_seed0" for o in
             ["nips_box", "white_mug", "pill_bottle", "mario_figure", "wooden_sheep", "gaming_mouse"]]


def walk(a, b, path, out, strs):
    if path in SKIP or path.startswith(SKIP_PREFIX):
        return
    if isinstance(a, dict):
        if set(a) != set(b):
            strs.append((path, "keys differ", sorted(set(a) ^ set(b))))
        for k in a:
            if k in b:
                walk(a[k], b[k], f"{path}.{k}" if path else k, out, strs)
    elif isinstance(a, list):
        if len(a) != len(b):
            strs.append((path, "length", (len(a), len(b))))
            return
        for x, y in zip(a, b):
            walk(x, y, path + "[]", out, strs)
    elif isinstance(a, bool) or a is None or isinstance(a, str):
        if a != b:
            strs.append((path, a, b))
    elif isinstance(a, (int, float)):
        d = abs(float(a) - float(b))
        out[path] = max(out.get(path, 0.0), d)


def main():
    scans = sorted(d for d in os.listdir(A) if os.path.isfile(os.path.join(A, d, "gt.json")))
    scans_b = sorted(d for d in os.listdir(B) if os.path.isfile(os.path.join(B, d, "gt.json")))
    assert scans == scans_b, (set(scans) ^ set(scans_b))
    field_max, str_diffs, gyro_max, ft_max, versions = {}, [], 0.0, 0.0, set()
    per_scan_max = {}
    for s in scans:
        ga, gb = (json.load(open(os.path.join(r, s, "gt.json"))) for r in (A, B))
        versions.add((ga["mujoco_version"], gb["mujoco_version"]))
        fm, sd = {}, []
        walk(ga, gb, "", fm, sd)
        for k, v in fm.items():
            field_max[k] = max(field_max.get(k, 0.0), v)
        per_scan_max[s] = max(fm.values()) if fm else 0.0
        str_diffs += [(s,) + x for x in sd]
        for fn in ("gyro.csv", "frame_times.csv"):
            ra, rb = (list(csv.reader(open(os.path.join(r, s, fn)))) for r in (A, B))
            assert ra[0] == rb[0] and len(ra) == len(rb)
            num = lambda rows: np.array([[float(x) for x in r if not x.startswith("rgb/")] for r in rows[1:]])
            d = float(np.abs(num(ra) - num(rb)).max())
            if fn == "gyro.csv":
                gyro_max = max(gyro_max, d)
            else:
                ft_max = max(ft_max, d)
    render_fields = [k for k in field_max if re.search(r"object_px_|hand_coverage|forearm_coverage", k)]
    geom_fields = {k: v for k, v in field_max.items() if k not in render_fields}
    pix = {}
    for s in PIX_SCANS:
        ga = json.load(open(os.path.join(A, s, "gt.json")))
        r = {"frames": len(ga["frames"]), "rgb_mean_abs": [], "rgb_max_abs": 0, "rgb_px_any_diff": [],
             "rgb_px_diff_gt8": [], "mask_px_diff": [], "mask_objfree_px_diff": [], "markers_px_diff": []}
        for fr in ga["frames"]:
            ia, ib = (np.asarray(Image.open(os.path.join(R, s, fr["rgb"])).convert("RGB"), np.int16) for R in (A, B))
            d = np.abs(ia - ib)
            r["rgb_mean_abs"].append(float(d.mean()))
            r["rgb_max_abs"] = max(r["rgb_max_abs"], int(d.max()))
            r["rgb_px_any_diff"].append(float((d.max(-1) > 0).mean()))
            r["rgb_px_diff_gt8"].append(float((d.max(-1) > 8).mean()))
            for key in ("mask", "mask_objfree", "markers"):
                ma, mb = (np.asarray(Image.open(os.path.join(R, s, fr[key]))) for R in (A, B))
                r[f"{key}_px_diff"].append(float((ma != mb).mean()))
        pix[s] = {"frames": r["frames"], "rgb_mean_abs_diff_0_255": float(np.mean(r["rgb_mean_abs"])),
                  "rgb_max_abs_diff_0_255": r["rgb_max_abs"],
                  "rgb_share_px_any_diff": float(np.mean(r["rgb_px_any_diff"])),
                  "rgb_share_px_diff_gt8": float(np.mean(r["rgb_px_diff_gt8"])),
                  "rgb_share_px_any_diff_worst_frame": float(np.max(r["rgb_px_any_diff"])),
                  "mask_share_px_diff": float(np.mean(r["mask_px_diff"])),
                  "mask_share_px_diff_worst_frame": float(np.max(r["mask_px_diff"])),
                  "mask_objfree_share_px_diff": float(np.mean(r["mask_objfree_px_diff"])),
                  "markers_share_px_diff": float(np.mean(r["markers_px_diff"]))}
    ca, cb = (list(csv.DictReader(open(os.path.join(R, "checks.csv")))) for R in (A, B))
    res = {"n_scans": len(scans), "mujoco_versions": sorted(versions),
           "gt_json_numeric_max_abs_diff_excluding_render_counts": max(geom_fields.values()),
           "gt_json_worst_geometry_fields": sorted(geom_fields.items(), key=lambda kv: -kv[1])[:8],
           "gt_json_render_derived_fields_max_abs_diff": {k: field_max[k] for k in render_fields},
           "gt_json_nonnumeric_differences": str_diffs[:20], "n_nonnumeric_differences": len(str_diffs),
           "gyro_csv_max_abs_diff": gyro_max, "frame_times_csv_max_abs_diff": ft_max,
           "checks_all_pass_310": sum(r["all_pass"] == "PASS" for r in ca),
           "checks_all_pass_41": sum(r["all_pass"] == "PASS" for r in cb),
           "pixels": pix}
    out = os.path.join(P, "track/results_vggt/compare_mj310_mj41.json")
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "pixels"}, indent=1))
    for s, v in pix.items():
        print(s, {k: (round(x, 6) if isinstance(x, float) else x) for k, x in v.items()})


if __name__ == "__main__":
    main()
