"""Run every test that works without a GPU.

  .venv-sim/bin/python track/tests/run_all.py            # all, including the stand-in tests (see README)
  .venv-sim/bin/python track/tests/run_all.py --quick    # skip the stand-in tests
  .venv-sim/bin/python track/tests/run_all.py --no_clip  # skip only the long-clip stand-in rows

Stand-in tests: object gyro and forearm gyro on the demo scan (50 seeds), and both on one 60-frame clip
from sim/out/sweep_v1 (CLIP_SEEDS seeds; the same object as the demo scan when that clip exists).
"""
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import test_dry_run  # noqa: E402
import test_fuse_synthetic_standin  # noqa: E402
import test_math  # noqa: E402
import test_reaim  # noqa: E402
import common as C  # noqa: E402

CLIP_SEEDS = 10


def long_clip(n_frames=60):
    """A 60-frame scan under sim/out/sweep_v1: clip_nips_box_cov45 (the demo scan's object) if present,
    else the first in name order; None if there is none."""
    root = os.path.join(C.PROJECT_ROOT, "sim", "out", "sweep_v1")
    names = sorted(os.listdir(root)) if os.path.isdir(root) else []
    names = sorted(names, key=lambda n: n != "clip_nips_box_cov45")
    for n in names:
        d = os.path.join(root, n)
        if os.path.isfile(os.path.join(d, "gt.json")) and os.path.isfile(os.path.join(d, "gyro.csv")) \
                and len(C.load_gt(d)["frames"]) == n_frames:
            return d
    return None

if __name__ == "__main__":
    quick = "--quick" in sys.argv
    for name, mod in (("math", test_math), ("re-aimed crop", test_reaim), ("dry run", test_dry_run)):
        t0 = time.time()
        print(f"\n=== {name}")
        mod.main()
        print(f"=== {name}: {time.time() - t0:.1f} s")
    print("\n=== delayed rotation replay")
    subprocess.run([sys.executable, os.path.join(HERE, "test_replay_rotations.py")], check=True)
    # injects stand-ins for torch and vggt into sys.modules, so it gets its own process
    print("\n=== real-model code path with stand-in torch")
    subprocess.run([sys.executable, os.path.join(HERE, "test_model_glue.py")], check=True)
    if not quick:
        print("\n=== SYNTHETIC stand-in fusion test")
        test_fuse_synthetic_standin.main([])
        print("\n=== SYNTHETIC stand-in fusion test, forearm gyro")
        test_fuse_synthetic_standin.main(["--mount", "fa"])
        clip = None if "--no_clip" in sys.argv else long_clip()
        if clip is None:
            print("\n=== long clip: skipped (--no_clip, or no 60-frame scan under sim/out/sweep_v1)")
        for mount in (("obj", "fa") if clip else ()):
            t0 = time.time()
            print(f"\n=== SYNTHETIC stand-in fusion test, long clip {C.scan_id_for(clip)}, gyro {mount}")
            test_fuse_synthetic_standin.main(["--scan", clip, "--seeds", str(CLIP_SEEDS), "--mount", mount])
            print(f"=== long clip, gyro {mount}: {time.time() - t0:.1f} s")
