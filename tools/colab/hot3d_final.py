"""Runtime: after the HOT3D VGGT run. Picks 12 tracks at random (random.Random(0).sample over the tracks VGGT ran,
in listing order) and writes to _xfer/hot3d_final/:
  final.tar.gz          their contact sheets, all logs, the listing metadata
  fig_<track>.tar       full rgb + mask of each of the 12 (for figures), one tar per track
each with a .sha256, then DONE. Arcnames are project-relative."""
import glob, hashlib, json, os, random, tarfile
ROOT = "/content/vggt_run"
os.chdir(ROOT)
XF = "_xfer/hot3d_final"
os.makedirs(XF, exist_ok=True)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


tracks = json.load(open("_xfer/hot3d/tracks_done.json"))["tracks"]
figs = random.Random(0).sample(tracks, 12)
json.dump({"seed": 0, "tracks": figs, "from_n_tracks": len(tracks)}, open(f"{XF}/figure_tracks.json", "w"), indent=1)
out = f"{XF}/final.tar.gz"
with tarfile.open(out + ".part", "w:gz") as tf:
    for t in figs:
        tf.add(f"data/hot3d_scans/_sheets/{t}.jpg", arcname=f"track/results_hot3d/contact_sheets/{t}.jpg")
    tf.add(f"{XF}/figure_tracks.json", arcname="track/results_hot3d/contact_sheets/figure_tracks.json")
    for p in ["_logs/hot3d_convert_driver.log", "_logs/hot3d_vggt_driver.log", "_logs/hot3d_vggt_driver_pilot.log", "_logs/hot3d_vggt_driver_run1.log", "_xfer/hot3d/DONE_pilot", "hot3d/convert_errors.log",
              "_xfer/hot3d/timings.jsonl", "_xfer/hot3d/failures.json", "_xfer/hot3d/tracks_done.json",
              "_xfer/hot3d/DONE", "hot3d/meta/object_models_eval_listing.json", "hot3d/meta/clip_splits.json"]:
        if os.path.exists(p):
            tf.add(p, arcname=f"track/results_hot3d/_runtime_logs/final/{os.path.basename(p)}")
    listing = json.load(open("hot3d/meta/train_aria_listing.json"))
    json.dump([x["path"] for x in listing], open(f"{XF}/train_aria_listing_paths.json", "w"))
    tf.add(f"{XF}/train_aria_listing_paths.json", arcname="track/results_hot3d/_runtime_logs/final/train_aria_listing_paths.json")
os.replace(out + ".part", out)
open(out + ".sha256", "w").write(sha(out))
for t in figs:
    p = f"{XF}/fig_{t}.tar"
    if os.path.exists(p + ".sha256"):
        continue
    with tarfile.open(p + ".part", "w") as tf:
        for sub in ("rgb", "mask"):
            for f in sorted(glob.glob(f"data/hot3d_scans/{t}/{sub}/*")):
                tf.add(os.path.realpath(f), arcname=f)
    os.replace(p + ".part", p)
    open(p + ".sha256", "w").write(sha(p))
open(f"{XF}/DONE", "w").write("ok")
print("final written", figs)
