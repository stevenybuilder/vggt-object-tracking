"""Compare two uses of delayed orientation estimates on aligned, saved tracks.

Run with python track/replay_rotations.py poses.npz. Each input is relative to
frame zero, which is omitted. Arrays start at scored frame 1. Delay describes
availability in the replay only. Inputs can come from offline models.
"""

import argparse
import json

import numpy as np


def rotations(values):
    r = np.asarray(values, dtype=np.float64)
    if r.ndim != 4 or r.shape[-2:] != (3, 3) or not r.size:
        raise ValueError("expected nonempty [track, time, 3, 3] rotations")
    if (not np.isfinite(r).all() or not np.allclose(
            r @ r.swapaxes(-1, -2), np.eye(3), atol=1e-4) or (np.linalg.det(r) < 0.9998).any()):
        raise ValueError("expected proper rotation matrices")
    return r


def replay(fast, slow, period=10, delay=1):
    """Hold the latest delivered pose or advance it by the fast model's motion."""
    fast, slow = rotations(fast), rotations(slow)
    if fast.shape != slow.shape or period < 1 or delay < 0:
        raise ValueError("check aligned tracks, positive period and nonnegative delay")
    hold, advance = fast.copy(), fast.copy()
    for sample in range(period - 1, fast.shape[1] - delay, period):
        use = slice(sample + delay, sample + delay + period)
        anchor = slow[:, sample:sample + 1]
        offset = fast[:, sample:sample + 1].swapaxes(-1, -2) @ anchor
        hold[:, use] = anchor
        advance[:, use] = fast[:, use] @ offset
    return {"compact": fast, "hold": hold, "advance": advance}


def error_degrees(pred, truth):
    relative_trace = (pred * truth).sum(axis=(-1, -2))
    return np.degrees(np.arccos(np.clip((relative_trace - 1) / 2, -1, 1)))


def paired(current, baseline, recording):
    """Pooled difference. Resample recordings with all their constituent tracks."""
    recording = np.asarray(recording)
    if current.ndim != 2 or current.shape != baseline.shape or recording.shape != (len(current),):
        raise ValueError("need two aligned score arrays and one recording ID per track")
    if recording.dtype.kind not in "iuUS":
        raise ValueError("recording IDs must be integers or strings")
    names, idx = np.unique(recording, return_inverse=True)
    delta = current.astype(int) - baseline.astype(int)
    gains = np.bincount(idx, weights=delta.sum(axis=1))
    sizes = np.bincount(idx) * current.shape[1]
    result = dict(delta_pp=float(100 * delta.mean()), recordings=len(names),
                  improved=int((gains > 0).sum()), worse=int((gains < 0).sum()))
    if len(names) > 1:
        draws = np.random.default_rng(0).integers(len(names), size=(20000, len(names)))
        effects = 100 * gains[draws].sum(axis=1) / sizes[draws].sum(axis=1)
        result["recording_bootstrap_95_pp"] = np.percentile(effects, [2.5, 97.5]).tolist()
    return result


def evaluate(fast, slow, truth, recording, period=10, delay=1, tolerance=30):
    truth = rotations(truth)
    estimates = replay(fast, slow, period, delay)
    if truth.shape != estimates["compact"].shape or not 0 <= tolerance <= 180:
        raise ValueError("check ground truth alignment and angular tolerance")
    hits = {k: error_degrees(v, truth) <= tolerance for k, v in estimates.items()}
    return dict(scored=hits["compact"].size,
                hits={k: int(v.sum()) for k, v in hits.items()},
                advance_vs_hold=paired(hits["advance"], hits["hold"], recording),
                advance_vs_compact=paired(hits["advance"], hits["compact"], recording))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("poses")
    parser.add_argument("--period", type=int, default=10)
    parser.add_argument("--delay", type=int, default=1)
    parser.add_argument("--tolerance", type=float, default=30)
    args = parser.parse_args()
    with np.load(args.poses, allow_pickle=False) as data:
        report = evaluate(data["fast"], data["slow"], data["truth"], data["recording"],
                          args.period, args.delay, args.tolerance)
    print(json.dumps(report, indent=2, allow_nan=False))
