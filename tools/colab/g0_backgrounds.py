"""Runtime: fetch CC0 indoor panoramas from Poly Haven (public API, no account; generic User-Agent, no personal
details) and turn each into a 3 x 4 cube-cross PNG for MuJoCo's skybox (sim/scene.py --backdrop).

  python3 tools/colab/g0_backgrounds.py [--n 10] [--face 768]

Writes sim/assets/backdrops/<id>_cube.png and sim/assets/backdrops/backgrounds_manifest.csv (asset id, name,
source page, download URL, licence, md5 from the API and as downloaded, sha256 of the cube PNG). Resumable."""
import argparse, csv, hashlib, io, json, os, sys, time, urllib.request
import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
ROOT = "/content/vggt_run"
OUT = os.path.join(ROOT, "sim", "assets", "backdrops")
UA = {"User-Agent": "vggt-sim-research/1.0"}
LICENCE = "CC0 1.0 (Poly Haven asset licence, https://polyhaven.com/license)"


def get(url, timeout=120):
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout) as r:
        return r.read()


def face_dirs(face, n):
    """Unit directions (cube space, OpenGL cube-map convention, y up) of an n x n face, rows top to bottom."""
    F, R, D = {"+x": ((1, 0, 0), (0, 0, -1), (0, -1, 0)), "-x": ((-1, 0, 0), (0, 0, 1), (0, -1, 0)),
               "+y": ((0, 1, 0), (1, 0, 0), (0, 0, 1)), "-y": ((0, -1, 0), (1, 0, 0), (0, 0, -1)),
               "+z": ((0, 0, 1), (1, 0, 0), (0, -1, 0)), "-z": ((0, 0, -1), (-1, 0, 0), (0, -1, 0))}[face]
    u = (np.arange(n) + 0.5) / n * 2 - 1
    uu, vv = np.meshgrid(u, u)
    d = np.array(F)[None, None] + uu[..., None] * np.array(R)[None, None] + vv[..., None] * np.array(D)[None, None]
    return d / np.linalg.norm(d, axis=-1, keepdims=True)


def cube_cross(eq, n):
    """Equirectangular (H x 2H, top = up) -> MuJoCo skybox cross, gridlayout '.U..LFRB.D..' (3 rows x 4 cols).
    MuJoCo draws the skybox turned so cube +y is world +z: world = (x, -z, y)."""
    H, W = eq.shape[:2]
    out = np.full((3 * n, 4 * n, 3), 0, np.uint8)
    slots = {"+y": (0, 1), "-x": (1, 0), "+z": (1, 1), "+x": (1, 2), "-z": (1, 3), "-y": (2, 1)}
    for face, (r, c) in slots.items():
        d = face_dirs(face, n)
        wx, wy, wz = d[..., 0], -d[..., 2], d[..., 1]
        lon, lat = np.arctan2(wy, wx), np.arcsin(np.clip(wz, -1, 1))
        x = ((lon / (2 * np.pi) + 0.5) * W).astype(int) % W
        y = np.clip(((0.5 - lat / np.pi) * H).astype(int), 0, H - 1)
        out[r * n:(r + 1) * n, c * n:(c + 1) * n] = eq[y, x]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--face", type=int, default=768)
    o = ap.parse_args()
    os.makedirs(os.path.join(OUT, "raw"), exist_ok=True)
    man = os.path.join(OUT, "backgrounds_manifest.csv")
    assets = json.loads(get("https://api.polyhaven.com/assets?t=hdris&c=indoor"))
    ids = sorted(k for k, v in assets.items() if "indoor" in v.get("categories", []))
    print(f"[bg] {len(ids)} indoor panoramas listed", flush=True)
    pick = sorted(np.random.default_rng(0).choice(ids, o.n, replace=False).tolist())
    rows = []
    for aid in pick:
        files = json.loads(get(f"https://api.polyhaven.com/files/{aid}"))
        tm = files["tonemapped"]
        raw = os.path.join(OUT, "raw", f"{aid}.jpg")
        if not os.path.exists(raw):
            t0 = time.time()
            data = get(tm["url"], timeout=600)
            open(raw + ".part", "wb").write(data)
            os.replace(raw + ".part", raw)
            print(f"[bg] {aid}: {len(data) / 1e6:.1f} MB in {time.time() - t0:.0f} s", flush=True)
        md5 = hashlib.md5(open(raw, "rb").read()).hexdigest()
        cube = os.path.join(OUT, f"{aid}_cube.png")
        if not os.path.exists(cube):
            im = Image.open(raw)
            im.draft("RGB", (4096, 2048))
            eq = np.asarray(im.convert("RGB").resize((4096, 2048), Image.BICUBIC))
            Image.fromarray(cube_cross(eq, o.face)).save(cube + ".part.png")
            os.replace(cube + ".part.png", cube)
        rows.append({"asset_id": aid, "name": assets[aid].get("name", ""),
                     "authors": "; ".join(sorted((assets[aid].get("authors") or {}).keys())),
                     "source_page": f"https://polyhaven.com/a/{aid}", "download_url": tm["url"], "licence": LICENCE,
                     "md5_api": tm.get("md5", ""), "md5_downloaded": md5, "md5_match": md5 == tm.get("md5"),
                     "cube_png": os.path.relpath(cube, ROOT),
                     "cube_png_sha256": hashlib.sha256(open(cube, "rb").read()).hexdigest()})
    with open(man, "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    bad = [r["asset_id"] for r in rows if not r["md5_match"]]
    print(f"[bg] DONE {len(rows)} backgrounds; md5 mismatches: {bad or 'none'}", flush=True)
    if bad:
        sys.exit(1)


if __name__ == "__main__":
    main()
