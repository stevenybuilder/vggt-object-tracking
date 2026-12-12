"""Runtime: re-run sim/check_scan.py on already rendered G0 clips (reads saved files only) and update their
_check.txt and _render.json; then remove the listed batch tars so the next driver run writes them again.

  python3 tools/colab/g0_recheck.py <clip_index> [...] --batches 0 [...]

Used once: the first smoke clips were checked with the version of check (a) that did not skip marker sightings
hidden behind a nearer marker (larger markers for small, far objects overlap more often)."""
import contextlib, io, json, os, sys
ROOT = "/content/vggt_run"
os.chdir(ROOT)
sys.path.insert(0, os.path.join(ROOT, "sim"))
import check_scan as CK  # noqa: E402

a = sys.argv[1:]
k = a.index("--batches")
clips, batches = [int(x) for x in a[:k]], [int(x) for x in a[k + 1:]]
plan = json.load(open("sim/out/g0/_plan/plan.json"))["plan"]
for p in plan:
    if p["clip_index"] not in clips:
        continue
    sd = os.path.join("sim/out/g0", p["arm"], p["clip_id"])
    rj = os.path.join(sd, "_render.json")
    r = json.load(open(rj))
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = CK.main(sd)
    open(os.path.join(sd, "_check.txt"), "w").write(buf.getvalue())
    lines = buf.getvalue().splitlines()
    r["first_check"] = {k2: r[k2] for k2 in ("check_rc", "check_a", "check_b", "check_c")}
    r.update(check_rc=rc, check_a=next(l for l in lines if l.startswith("(a)")),
             check_b=next(l for l in lines if l.startswith("(b)")), check_c=next(l for l in lines if l.startswith("(c)")),
             recheck_note="re-checked after the check (a) fix (sightings behind a nearer marker skipped)")
    json.dump(r, open(rj, "w"), indent=1)
    print(p["arm"], p["clip_id"], "rc", rc, r["check_a"][:120], flush=True)
for b in batches:
    for ext in (".tar.gz", ".tar.gz.sha256"):
        f = f"_xfer/g0/batch_{b:03d}{ext}"
        if os.path.exists(f):
            os.remove(f)
            print("removed", f)
