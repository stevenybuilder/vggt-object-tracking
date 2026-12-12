"""Freeze the HOT3D test split (run once on the Mac; split.json is frozen once written).

  .venv-sim/bin/python -I track/results_hot3d_test/_scripts/make_split.py <meta_dir>

<meta_dir> holds the three public source files, downloaded unchanged:
  clip_splits.json, clip_definitions.json  huggingface.co/datasets/bop-benchmark/hot3d (resolve/main/...)
  hawor_README.md                          raw.githubusercontent.com/ThunderVVV/HaWoR/main/README.md
Test = HOT3D train_aria clips whose recording is in HaWoR's HOT3D evaluation download command, minus every
recording that any already-scored dev track (track/results_hot3d/_runtime_logs/tracks_done.json) came from."""
import collections, datetime, hashlib, json, os, sys

P = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
OUT = os.path.join(P, "track", "results_hot3d_test", "split.json")


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def main(meta):
    if os.path.exists(OUT):
        raise SystemExit(f"{OUT} exists and is frozen; not overwritten")
    readme = open(os.path.join(meta, "hawor_README.md")).read()
    line = next(l for l in readme.splitlines() if "Hot3DAria_download_urls.json" in l and "--sequence_name" in l)
    hawor = line.split("--sequence_name")[1].split()
    defs = json.load(open(os.path.join(meta, "clip_definitions.json")))
    splits = json.load(open(os.path.join(meta, "clip_splits.json")))
    train_aria = sorted(splits["train"]["Aria"])
    seq = {int(k): v["sequence_id"] for k, v in defs.items()}
    dev_tracks = json.load(open(os.path.join(P, "track", "results_hot3d", "_runtime_logs", "tracks_done.json")))["tracks"]
    dev_clips = sorted({int(t.split("_obj")[0].split("-")[1]) for t in dev_tracks})
    dev_recs = collections.defaultdict(list)
    for c in dev_clips:
        dev_recs[seq[c]].append(c)
    by_rec = collections.defaultdict(list)
    for c in train_aria:
        if seq[c] in hawor:
            by_rec[seq[c]].append(c)
    test = {r: v for r, v in sorted(by_rec.items()) if r not in dev_recs}
    test_clips = sorted(c for v in test.values() for c in v)
    part = collections.Counter(r.split("_")[0] for r in test for _ in test[r])
    rows_dir = os.path.join(P, "track", "results_hot3d", "_runtime_logs", "clip_rows")
    rows_seen = sorted(int(f[5:11]) for f in os.listdir(rows_dir) if f.endswith(".json"))
    seen_test = sorted(set(rows_seen) & set(test_clips))
    now = datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=-5)))
    doc = {
        "frozen_at": now.strftime("%Y-%m-%d %H:%M ET"),
        "rule": "test = HOT3D train_aria clips whose recording (clip_definitions.json sequence_id) is one of the 27 "
                "recordings in HaWoR's HOT3D evaluation download command (README, 'Download HOT3D'), minus every "
                "recording that any of the 83 already-scored dev tracks came from. Unit of independence for "
                "intervals = recording.",
        "sources": {
            "clip_splits.json": {"url": "https://huggingface.co/datasets/bop-benchmark/hot3d/resolve/main/clip_splits.json",
                                 "sha256": sha(os.path.join(meta, "clip_splits.json"))},
            "clip_definitions.json": {"url": "https://huggingface.co/datasets/bop-benchmark/hot3d/resolve/main/clip_definitions.json",
                                      "sha256": sha(os.path.join(meta, "clip_definitions.json"))},
            "hot3d_repo_revision": "30fe9674782f32e1e5edba98476b6ff4300132c5 (lastModified 2025-09-29)",
            "hawor_readme": {"url": "https://github.com/ThunderVVV/HaWoR/blob/main/README.md",
                             "raw_url": "https://raw.githubusercontent.com/ThunderVVV/HaWoR/main/README.md",
                             "last_commit_touching_readme": "66c7d4108d58a716deccd192cb7645170cdc7bd7 (2026-04-16)",
                             "sha256": sha(os.path.join(meta, "hawor_README.md"))},
            "dev_tracks": "track/results_hot3d/_runtime_logs/tracks_done.json",
        },
        "hawor_recordings": hawor,
        "hawor_recordings_without_train_aria_clips": sorted(set(hawor) - set(by_rec)),
        "hawor_recordings_with_clips": {"n": len(by_rec), "clips": sum(len(v) for v in by_rec.values())},
        "excluded_as_dev": sorted(set(by_rec) & set(dev_recs)),
        "dev": {"n_tracks_scored": len(dev_tracks), "clip_range": [dev_clips[0], dev_clips[-1]],
                "recordings": {r: {"participant": r.split("_")[0], "scored_clips": v} for r, v in sorted(dev_recs.items())},
                "note": "Every recording any scored dev track came from is excluded from test, whether or not HaWoR lists it."},
        "test": {"n_recordings": len(test), "n_clips": len(test_clips), "participants": dict(sorted(part.items())),
                 "recordings": {r: {"participant": r.split("_")[0], "clips": v} for r, v in test.items()},
                 "clip_ids": test_clips},
        "converter_rows_already_on_mac_for_test_clips": {
            "clips": seen_test,
            "note": "The earlier dev run's CPU converter wrote selection rows (which objects qualify, check numbers; no "
                    "model output, nothing scored) for clips 001849-002442; these test clips are among them. Kept in test: "
                    "no VGGT result on them was ever produced or looked at."},
        "track_rule": "one track per (clip, object instance) that passes track/hot3d_to_scan.py's selection and both "
                      "converter checks at its defaults (stride 3 -> 50 frames, min_rot_deg 30, min_bbox_px 80, "
                      "iou_min 0.85, gyro_tol_deg 0.5)",
        "subsample_rule": "Keep every eligible track (expected about 90: 0.36 eligible tracks per clip over the 593 "
                          "converted dev-range clips). Only if more than 260 tracks are eligible (3 calls x ~18 s each would "
                          "not fit the 3.5 h budget) draw a recording-balanced subsample of 200 with numpy "
                          "default_rng(0) and record it here before any scoring.",
    }
    json.dump(doc, open(OUT, "w"), indent=1)
    print(json.dumps({k: doc["test"][k] for k in ("n_recordings", "n_clips", "participants")}),
          "excluded", doc["excluded_as_dev"], "no clips", doc["hawor_recordings_without_train_aria_clips"],
          "rows seen", len(seen_test))


if __name__ == "__main__":
    main(sys.argv[1])
