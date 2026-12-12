"""Runtime: one-script setup for pilot_render_driver.py, run from the project root on the runtime (code already
unpacked there: sim/*.py, sim/pilot_*.json, sim/pilot_stats.json, track/inputs.py, tools/colab/{guard,g0_backgrounds,
pilot_render_driver}.py). Idempotent.

  python3 tools/colab/pilot_render_setup.py [--deadline-min 120] [--workers N]

  1. MuJoCo 4.1.0 (metapackage; mujoco-core alone has no Renderer) + scipy/pillow; EGL render smoke test
  2. Shadow Hand + the 120 pilot objects (sim/fetch_assets.py, sparse git), all load-tested
  3. the 50 Poly Haven photos of sim/pilot_backgrounds.json -> cube maps (sim/make_pilot.py backgrounds --fetch all)
  4. one clip rendered and timed (train_0000; kept, the driver skips it)
  5. writes _xfer/pilot_render/cfg.json and prints the guard command that starts the job (it does not start it)"""
import argparse, json, os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
XF = os.path.join(ROOT, "_xfer", "pilot_render")


def run(c, env=None):
    print("+", " ".join(c), flush=True)
    r = subprocess.run(c, cwd=ROOT, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env)
    print(r.stdout[-2500:], flush=True)
    if r.returncode:
        raise SystemExit(f"FAILED rc={r.returncode}: {' '.join(c)}")
    return r.stdout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--deadline-min", type=float, default=120)
    ap.add_argument("--workers", type=int, default=0, help="0 = number of CPU cores")
    o = ap.parse_args()
    env = dict(os.environ, MUJOCO_GL="egl")
    try:
        import mujoco
        ok = mujoco.__version__ == "4.1.0"
    except ImportError:
        ok = False
    if not ok:
        run([sys.executable, "-m", "pip", "install", "-q", "mujoco==4.1.0", "scipy", "pillow"])
    run([sys.executable, "-c", "import mujoco;m=mujoco.MjModel.from_xml_string('<mujoco><worldbody><geom size=\".1\"/>"
         "</worldbody></mujoco>');r=mujoco.Renderer(m,64,64);r.update_scene(mujoco.MjData(m));print('EGL ok',"
         "mujoco.__version__,r.render().shape)"], env)
    run([sys.executable, "sim/fetch_assets.py"])
    run([sys.executable, "-c", "import sys;sys.path.insert(0,'sim');import make_pilot as MP,json;d=json.load(open(MP.OBJ_FILE));"
         "bad={o['name']:MP.load_test(o['name']) for s in ('train','val') for o in d[s]};bad={k:v for k,v in bad.items() if v};"
         "print('objects',sum(len(d[s]) for s in ('train','val')),'failed',bad);assert not bad"], env)
    run([sys.executable, "sim/make_pilot.py", "backgrounds", "--fetch", "all"], env)
    t0 = time.time()
    run([sys.executable, "sim/make_pilot.py", "render", "--only", "train_0000"], env)
    one = time.time() - t0
    os.makedirs(XF, exist_ok=True)
    nw = o.workers or os.cpu_count()
    cfg = {"deadline_epoch": time.time() + o.deadline_min * 60, "workers": nw, "setup_one_clip_s": one}
    json.dump(cfg, open(os.path.join(XF, "cfg.json"), "w"), indent=1)
    print(f"one clip {one:.1f} s (one process incl. start-up); {nw} workers; rough wall for 1,100 clips "
          f"{1100 * one / nw / 60:.0f} min if per-worker speed holds", flush=True)
    print("START (not run by this script):\n"
          f"  mkdir -p {ROOT}/_logs && setsid nohup {sys.executable} tools/colab/guard.py --name pilot_render "
          f"--deadline-min {o.deadline_min + 10:.0f} --min-disk-gb 10 --root {ROOT} -- {sys.executable} "
          f"tools/colab/pilot_render_driver.py > {ROOT}/_logs/guard_pilot_render.log 2>&1 &", flush=True)


if __name__ == "__main__":
    main()
