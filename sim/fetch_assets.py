"""Fetch the Shadow Hand (MuJoCo Menagerie) and the registered Google Scanned Objects.

  python sim/fetch_assets.py

Sparse git checkouts into sim/assets/; only model.obj, model.xml and texture.png per
object are downloaded (no collision parts). Safe to re-run; adds newly registered objects.
"""
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scene as S  # noqa: E402

MENAGERIE = "https://github.com/google-deepmind/mujoco_menagerie.git"
GSO = "https://github.com/kevinzakka/mujoco_scanned_objects.git"


def run(*cmd, cwd=None):
    print("+", " ".join(cmd))
    subprocess.run(cmd, cwd=cwd, check=True)


def pilot_names():
    """GSO folders of the R1-pilot object list (sim/pilot_objects.json), so a rerun keeps them checked out."""
    f = os.path.join(S.SIM_DIR, "pilot_objects.json")
    if not os.path.exists(f):
        return []
    import json
    d = json.load(open(f))
    return [o["name"] for sp in ("train", "val") for o in d[sp]]


def main(extra=()):
    os.makedirs(S.ASSETS, exist_ok=True)
    men = os.path.join(S.ASSETS, "menagerie")
    if not os.path.exists(os.path.join(S.HAND_DIR, "right_hand.xml")):
        run("git", "clone", "--depth", "1", "--filter=blob:none", "--sparse", MENAGERIE, men)
        run("git", "sparse-checkout", "set", "shadow_hand", cwd=men)
    gso = os.path.join(S.ASSETS, "gso")
    if not os.path.exists(os.path.join(gso, ".git")):
        run("git", "clone", "--depth", "1", "--filter=blob:none", "--no-checkout", GSO, gso)
        run("git", "sparse-checkout", "init", "--no-cone", cwd=gso)
    pats = ["/LICENSE", "/README.md"] + [f"/models/{name}/{f}" for name, *_ in S.OBJECTS.values()
                                         for f in ("model.obj", "model.xml", "texture.png")]
    pats += [f"/models/{n}/{f}" for n in sorted(set(pilot_names()) | set(extra)) for f in ("model.obj", "texture.png")]
    with open(os.path.join(gso, ".git", "info", "sparse-checkout"), "w") as f:
        f.write("\n".join(pats) + "\n")
    run("git", "checkout", "-q", "HEAD", cwd=gso)
    run("git", "sparse-checkout", "reapply", cwd=gso)
    missing = [k for k, (n, *_) in S.OBJECTS.items() if not os.path.exists(os.path.join(S.GSO_DIR, n, "model.obj"))]
    print("missing objects:", missing or "none")
    S.ensure_room_assets()


if __name__ == "__main__":
    main()
