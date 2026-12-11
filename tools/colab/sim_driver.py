"""Runtime-side (Colab) driver: render the 150-scan sweep on MuJoCo 4.1 with make_sweep's own functions,
in batches; after each batch, run the three checks on its scans and write a tar + sha256 into _xfer/sim
so the Mac can pull it. Resumable: finished batches (tar + .sha256 present) and finished scans (gt.json
present, as in make_sweep.main) are skipped. Tracked code is not modified; only MS.OUT is pointed at the
new folder."""
import contextlib, hashlib, io, json, multiprocessing as mp, os, shutil, subprocess, sys, tarfile, time
os.environ["MUJOCO_GL"] = "egl"
ROOT = "/content/vggt_run"
sys.path.insert(0, os.path.join(ROOT, "sim"))
OUT = os.path.join(ROOT, "sim", "out", "sweep_v1_mj41")
SEARCH = os.path.join(ROOT, "sim", "out", "sweep_v1", "_search")   # uploaded grip cache (from the Mac)
XF = os.path.join(ROOT, "_xfer", "sim")
BATCH = 10
WORKERS = 6


def render_one(job):
    import make_sweep as MS, make_scan as M
    sid, args = job
    out = os.path.join(OUT, sid)
    if os.path.exists(os.path.join(out, "gt.json")):
        return sid, 0.0, "exists"
    if os.path.exists(out):
        shutil.rmtree(out)
    t0 = time.time()
    with contextlib.redirect_stdout(io.StringIO()):
        M.Scan(M.parse_args(MS.argv_for(args, out))).run()
    return sid, time.time() - t0, "rendered"


def check_one(sid):
    import make_sweep as MS
    res, lines, ok = MS.run_checks(os.path.join(OUT, sid))
    return [sid, res["(a)"], res["(b)"], res["(c)"], "PASS" if ok else "FAIL",
            lines.get("(a)", ""), lines.get("(b)", ""), lines.get("(c)", "")]


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    import make_sweep as MS, mujoco
    MS.OUT = OUT
    os.makedirs(XF, exist_ok=True)
    os.makedirs(os.path.join(OUT, "_search"), exist_ok=True)
    shutil.copy(os.path.join(SEARCH, "grips.json"), os.path.join(OUT, "_search", "grips.json"))
    grips = MS.search_all(SEARCH)
    plan, skipped = MS.build_plan(grips)
    print(f"[sim] mujoco {mujoco.__version__} plan {len(plan)} scans, {len(skipped)} skipped combos", flush=True)
    json.dump([p["scan_id"] for p in plan], open(os.path.join(XF, "plan_ids.json"), "w"))
    ctx = mp.get_context("spawn")
    t_all = time.time()
    with ctx.Pool(WORKERS) as pool:
        for b in range(0, len(plan), BATCH):
            bi = b // BATCH
            tar = os.path.join(XF, f"sim_batch_{bi:02d}.tar")
            if os.path.exists(tar + ".sha256"):
                continue
            jobs = [(p["scan_id"], p["args"]) for p in plan[b:b + BATCH]]
            t0 = time.time()
            rend = pool.map(render_one, jobs, chunksize=1)
            rows = pool.map(check_one, [j[0] for j in jobs], chunksize=1)
            json.dump({"render": rend, "checks": rows}, open(os.path.join(XF, f"sim_batch_{bi:02d}.json"), "w"))
            with tarfile.open(tar + ".part", "w") as tf:
                for sid, _ in jobs:
                    tf.add(os.path.join(OUT, sid), arcname=sid)
            os.replace(tar + ".part", tar)
            open(tar + ".sha256", "w").write(sha(tar))
            npass = sum(r[4] == "PASS" for r in rows)
            print(f"[sim] batch {bi:02d}: {len(jobs)} scans, checks pass {npass}/{len(jobs)}, "
                  f"{time.time() - t0:.0f} s (total {time.time() - t_all:.0f} s) tar {os.path.getsize(tar) / 1e6:.1f} MB",
                  flush=True)
    rows = []
    for bi in range((len(plan) + BATCH - 1) // BATCH):
        rows += json.load(open(os.path.join(XF, f"sim_batch_{bi:02d}.json")))["checks"]
    order = {p["scan_id"]: i for i, p in enumerate(plan)}
    rows.sort(key=lambda r: order[r[0]])
    MS.write_outputs(plan, skipped, grips, rows)
    MS.write_sheets()
    tar = os.path.join(XF, "sim_top.tar")
    with tarfile.open(tar + ".part", "w") as tf:
        for n in ("manifest.csv", "checks.csv", "manifest_notes.md", "coverage_summary.md", "_sheets", "_search"):
            tf.add(os.path.join(OUT, n), arcname=n)
        for bi in range((len(plan) + BATCH - 1) // BATCH):
            tf.add(os.path.join(XF, f"sim_batch_{bi:02d}.json"), arcname=f"_runtime_logs/sim_batch_{bi:02d}.json")
    os.replace(tar + ".part", tar)
    open(tar + ".sha256", "w").write(sha(tar))
    n = {k: sum(r[i] == "PASS" for r in rows) for i, k in [(1, "a"), (2, "b"), (3, "c"), (4, "all")]}
    print(f"[sim] DONE {len(plan)} scans; checks passed: {n}; total {time.time() - t_all:.0f} s", flush=True)
    open(os.path.join(XF, "DONE"), "w").write("ok\n")


if __name__ == "__main__":
    main()
