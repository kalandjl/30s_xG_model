# keeps the camera calibration going between full pnlcalib runs.
# the broadcast camera only pans/tilts/zooms, so from one frame to the next the background moves by a homography.
# we measure that with optical flow (~10 ms), and every so often re-anchor with a full pnlcalib fit.

import multiprocessing as mp

import cv2
import numpy as np

from track import view_shift

SMALL = (640, 360)       # flow is measured on a small grey copy
SCALE = 1920 / SMALL[0]  # small -> full res pixels
MIN_POINTS = 40          # fewer matched background points than this = lost


def small_grey(image):
    return cv2.cvtColor(cv2.resize(image, SMALL), cv2.COLOR_BGR2GRAY)


def background_mask(boxes):
    # everything except the players (they move on their own)
    mask = np.full(SMALL[::-1], 255, np.uint8)
    for x1, y1, x2, y2 in np.asarray(boxes).reshape(-1, 4) / SCALE:
        cv2.rectangle(mask, (int(x1) - 4, int(y1) - 4), (int(x2) + 4, int(y2) + 4), 0, -1)
    return mask


def image_motion(prev, cur, boxes):
    # homography G mapping pixels of the previous frame to the current one (full res coords), or None
    pts = cv2.goodFeaturesToTrack(prev, maxCorners=400, qualityLevel=0.01, minDistance=8, mask=background_mask(boxes))
    if pts is None or len(pts) < MIN_POINTS:
        return None
    nxt, ok, _ = cv2.calcOpticalFlowPyrLK(prev, cur, pts, None, winSize=(21, 21), maxLevel=3)
    ok = ok.ravel() == 1
    if ok.sum() < MIN_POINTS:
        return None
    G, inliers = cv2.findHomography(pts[ok] * SCALE, nxt[ok] * SCALE, cv2.RANSAC, 3.0)
    if G is None or inliers.sum() < MIN_POINTS:
        return None
    return G


def is_cut(prev, cur):
    # a camera change swaps the whole picture at once
    a = cv2.calcHist([prev], [0], None, [32], [0, 256])
    b = cv2.calcHist([cur], [0], None, [32], [0, 256])
    return cv2.compareHist(a, b, cv2.HISTCMP_CORREL) < 0.6


class CameraTracker:
    # h = image -> pitch homography for the latest frame (None if we don't know)
    def __init__(self, max_jump_m=10, max_hold_s=4):
        self.max_jump_m, self.max_hold_s = max_jump_m, max_hold_s
        self.h, self.prev, self.last_anchor_t = None, None, -1e9
        self.pending = {}  # anchor id -> how that frame's pixels moved since (homography)

    def reset(self):
        self.h, self.prev, self.pending = None, None, {}

    def step(self, image, boxes):
        cur = small_grey(image)
        if self.prev is not None:
            G = None if is_cut(self.prev, cur) else image_motion(self.prev, cur, self.prev_boxes)
            if G is None:
                self.h, self.pending = None, {}
            else:
                if self.h is not None:
                    self.h = self.h @ np.linalg.inv(G)
                self.pending = {k: G @ m for k, m in self.pending.items()}
        self.prev, self.prev_boxes = cur, boxes
        return self.h

    def start_anchor(self, anchor_id):
        self.pending[anchor_id] = np.eye(3)

    def finish_anchor(self, anchor_id, h, t):
        # h was fitted on an older frame: carry it forward by the motion since then
        motion = self.pending.pop(anchor_id, None)
        if motion is None or h is None:
            return  # a cut happened in between, or pnlcalib failed
        h_now = h @ np.linalg.inv(motion)
        # a fit that disagrees a lot with where we think the camera is gets ignored, unless we've ignored them for a while
        agrees = self.h is None or view_shift(h_now, self.h) <= self.max_jump_m
        if agrees or t - self.last_anchor_t > self.max_hold_s:
            self.h, self.last_anchor_t = h_now, t


def calibration_worker(jobs, results):
    # separate process: its own torch, so the slow fit never blocks detection
    from track import Calibrator
    calibrator = Calibrator()
    results.put(("ready", None))
    while True:
        job = jobs.get()
        if job is None:
            break
        anchor_id, image = job
        results.put((anchor_id, calibrator(image)[0]))


class Anchors:
    # runs pnlcalib in the background, one frame at a time
    def __init__(self):
        ctx = mp.get_context("spawn")
        self.jobs, self.results = ctx.Queue(), ctx.Queue()
        self.process = ctx.Process(target=calibration_worker, args=(self.jobs, self.results), daemon=True)
        self.process.start()
        self.results.get()  # wait for the networks to load
        self.busy, self.next_id = False, 0

    def submit(self, image):
        self.next_id += 1
        self.jobs.put((self.next_id, image))
        self.busy = True
        return self.next_id

    def poll(self):
        # finished (anchor id, homography) or None
        if self.busy and not self.results.empty():
            self.busy = False
            return self.results.get()
        return None

    def close(self):
        self.jobs.put(None)
        self.process.join(timeout=5)
