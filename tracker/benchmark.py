# seconds per snapshot from the timings in track.py's cache
#   tracker/.venv/bin/python tracker/benchmark.py --split test --weights best

import argparse
import pickle
import time

import numpy as np

from track import CACHE, build_predictions

ap = argparse.ArgumentParser()
ap.add_argument("--split", default="test")
ap.add_argument("--weights", default="best")
args = ap.parse_args()

clips = {f.stem: pickle.loads(f.read_bytes()) for f in sorted((CACHE / args.split / args.weights).glob("*.pkl"))}
times = [it["times"] for items in clips.values() for it in items if "times" in it]

start = time.perf_counter()
for clip, items in clips.items():
    build_predictions(clip, items)
post = (time.perf_counter() - start) / len(times)

print(f"{len(clips)} clips, {len(times)} snapshots")
for key in ["detect", "calibrate", "total"]:
    x = np.array([t[key] for t in times])
    print(f"{key:>10}: mean {x.mean():.3f}s  median {np.median(x):.3f}s  p90 {np.quantile(x, .9):.3f}s")
print(f"{'other':>10}: mean {np.mean([t['total'] - t['detect'] - t['calibrate'] for t in times]):.3f}s  (reading images, shirt colours)")
print(f"{'post':>10}: mean {post:.4f}s  (smoothing, teams, projection)")
