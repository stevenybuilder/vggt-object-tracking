# Causal results: seeing only the video so far

**17 December 2026 · HOT3D development set.** 83 object tracks from 15 recordings (Project Aria glasses), 4,067 scored deadlines, 530 of them after the object has turned more than 90°. A hit is an answer within 30° of the motion-capture rotation. Intervals are paired bootstraps over whole recordings (2,000 draws). No model here was trained on HOT3D.

"Ours" is VGGT-1B with the rank-8 adapters from [rotation_results.md](rotation_results.md), trained on simulated clips only.

## 1. The offline setup used the future

The offline evaluation computed each track's crop from the masks of all 50 frames. On 80 of 83 tracks a later mask set that crop, so the input carried information from the future. Everything below uses only frames up to the deadline.

## 2. Chain short rotations instead of matching back to the start

Estimate the rotation between consecutive frames and compose the results, as visual odometry does, with a fresh outline from SAM 2.1 (tiny) on every frame. Compute is free in this table.

| Method | Within 30° | Within 30° after a turn over 90° |
|---|---:|---:|
| Ours, chained frame to frame | 87.6% | 75.7% |
| π³, chained frame to frame | 79.1% | 53.6% |

Ours leads by 8.5 points (95% interval 4.7 to 13.1). A single match from the current frame back to the first frame fails once the object has turned past 90°, because the two views share little surface; a chain of small turns never has to make that match.

## 3. Under a 10 Hz deadline

One NVIDIA L4, every stage charged its measured time, answers usable only once finished. The model runs on every third frame and Lucas-Kanade optical flow carries the last answer to each deadline.

| Method | Within 30° |
|---|---:|
| Ours, every third frame | 70.9% |
| π³, every third frame | 63.9% |
| Stock VGGT-1B, every third frame | 54.3% |
| Optical flow alone | 49.5% |

On one RTX 4090 a faster outliner (EfficientTAM tiny) lets the chain run on about 41 of 50 frames:

| Method | Within 30° | After a turn over 90° |
|---|---:|---:|
| Fast outliner + ours, chained | 79.3% | 58.1% |
| Ours every third frame, charged no compute at all | 77.5% | 22.5% |
| Direct match to the first frame, same outlines | 71.1% | 18.7% |
| π³ chained, same outlines | 67.6% | 35.1% |

Overall this is a tie with the every-third-frame scheme (+1.8 points, interval −5.0 to +8.7); after large turns the chain is far ahead (+35.7, interval +18.5 to +54.7). A frame costs about 125 ms against a 100 ms tick (23.5 read, 31.4 outline, 6.0 crop, 64.3 rotation), so every answer comes from an older frame. Without the separate outliner a frame would cost about 94 ms. That is the reason for the model in section 6.

## 4. What the adapted model reads

The adapted model reads rotation mostly from how the silhouette changes between the two frames.

- Given only the silhouette (object pixels blanked), it still recovers 0.82 of the true turn, against 0.92 with the full crop (a diagnostic run, not a benchmark score).
- Given the previous frame's silhouette for the current frame, it recovers 0.53; with an outline carried forward over several frames, about a third.
- Given the same silhouette for both frames, it reports almost no turn.

So a fresh outline matters more than a precise one, and an outline that goes stale makes the model report that nothing moved.

## 5. Where the remaining misses come from

Of 4,067 deadlines the chain misses 504, in 29 of 83 tracks. Two thirds of the drift comes from fast turns that the model under-reads. On a second real dataset (HO-3D, one held-out sequence) it returns 0.63 to 0.73 of the true turn. Correcting only the links where the object turns more than 10° between frames would lift the chain from 87.6% to 94.9% overall and from 75.7% to 98.9% after large turns (an oracle, shown as headroom). Better outlines would fix about 7% of misses.

## 6. In progress

- **One-step model.** VGGT with the adapters, trained to output the current outline and the one-frame rotation in a single pass from two crops and the previous outline, and to run on its own outlines. A small network trained from scratch for the same job learned outlines (IoU 0.91) and no rotation (5.78° per-link error, the same as predicting no turn). The VGGT version is training now.
- **Classical geometry on the fast links.** RANSAC Kabsch on VGGT's own tracks and depth, gain calibration of the pose head, and robust rotation averaging over a window, each scored against the learned rotation by turn size.
- **On-device.** Core ML export for an iPhone and a distilled small model.
