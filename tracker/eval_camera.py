# how good the camera is on every processed frame: per-second pnlcalib (held in between) vs optical flow tracking
# re-anchored every few seconds. 7 held out train clips, never test.
#   tracker/.venv/bin/python tracker/eval_camera.py --step 3

import argparse

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from camera import CameraTracker
from track import DATA, GOALKEEPER, PLAYER, SETTINGS, WEIGHTS, Calibrator, detect, load_detector, to_pitch, view_shift
from tune import VAL_CLIPS, iou, load_truth

FPS = 25
DELAY_S = 0.5  # pnlcalib takes about this long, so an anchor lands this much later


class Camera:
    # the old way: a fresh pnlcalib fit each second, same rules as track.smooth_cameras
    def __init__(self, s):
        self.s, self.last_h, self.last_t = s, None, -1e9

    def __call__(self, h, t):
        recent = self.last_h is not None and t - self.last_t <= self.s["max_hold_s"]
        ok = h is not None
        if ok and recent:
            ok = view_shift(h, self.last_h) <= self.s["max_jump_m"] * (t - self.last_t)
        if ok:
            self.last_h, self.last_t = h, t
            return h
        return self.last_h if recent else None


def frame_error(h, d, gt):
    # median distance (m) between matched players, inf if no camera
    is_person = np.isin(d["cls"], [PLAYER, GOALKEEPER]) & (d["conf"] >= SETTINGS["person_conf"])
    people = np.flatnonzero(is_person)
    if h is None:
        return np.inf
    if not gt or not len(people):
        return np.nan
    boxes = [(x1, y1, x2 - x1, y2 - y1) for x1, y1, x2, y2 in d["xyxy"][people]]
    ov = iou(gt, boxes)
    r, c = linear_sum_assignment(-ov)
    errs = []
    for i, j in zip(r, c):
        if ov[i, j] >= 0.3:
            x1, y1, x2, y2 = d["xyxy"][people[j]]
            px, py = to_pitch(h, (x1 + x2) / 2, y2)
            errs.append(np.hypot(px - gt[i][4], py - gt[i][5]))
    return np.median(errs) if errs else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", type=int, default=3, help="process every n-th frame (3 = 8.3 fps)")
    args = ap.parse_args()

    detector, mapping = load_detector(WEIGHTS / "best.pt")
    calibrator = Calibrator()
    results = {}

    for clip in VAL_CLIPS:
        people, _ = load_truth(clip)
        folder = DATA / "train" / clip / "img1"
        frames = list(range(1, len(list(folder.glob("*.jpg"))) + 1, args.step))
        images = {f: cv2.imread(str(folder / f"{f:06d}.jpg")) for f in frames}
        dets = {f: detect(detector, mapping, images[f], 1280) for f in frames}
        calib = {}

        def fit(f):
            if f not in calib:
                calib[f] = calibrator(images[f])[0]
            return calib[f]

        # per second pnlcalib, camera held until the next second (what higher fps gives without tracking)
        camera, h, second = Camera(SETTINGS), None, -1
        errs = []
        for f in frames:
            if f // FPS != second:
                second = f // FPS
                h = camera(fit(f), f / FPS)
            errs.append(frame_error(h, dets[f], people.get(f, [])))
        results.setdefault("per second, held", []).extend(errs)

        # optical flow tracking, anchored every n seconds (+ right away when lost)
        for every in [1, 2, 3, 5]:
            tracker = CameraTracker()
            flying, last_launch = None, -1e9
            errs = []
            for f in frames:
                boxes = dets[f]["xyxy"]
                tracker.step(images[f], boxes)
                if flying and f >= flying[1]:
                    tracker.finish_anchor(flying[0], fit(flying[0]), f / FPS)
                    flying = None
                if flying is None and (f - last_launch >= every * FPS or tracker.h is None):
                    tracker.start_anchor(f)
                    flying, last_launch = (f, f + DELAY_S * FPS), f
                errs.append(frame_error(tracker.h, dets[f], people.get(f, [])))
            results.setdefault(f"tracked, anchor every {every}s", []).extend(errs)
        print(clip, "done", flush=True)

    print(f"\nevery {args.step} frames ({FPS / args.step:.1f} fps), {len(VAL_CLIPS)} held out train clips")
    print(f"{'':28s} median err   p90 err   bad camera (none or >10 m)")
    for name, errs in results.items():
        e = np.array(errs, float)
        e = e[~np.isnan(e)]
        ok = e[np.isfinite(e)]
        print(f"{name:28s} {np.median(ok):8.2f} m  {np.quantile(ok, .9):6.2f} m   {(e > 10).mean():6.1%}")


if __name__ == "__main__":
    main()
