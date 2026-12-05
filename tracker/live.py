# live xG from a broadcast: a video file (like a screen recording) or the screen itself.
# every frame (up to --fps): detection + camera tracking. once a second: teams, features, each team's xG in the next 30s
#
#   tracker/.venv/bin/python tracker/live.py --source recording.mov
#   tracker/.venv/bin/python tracker/live.py --source screen --crop 0,66,1512,850
#
# the only input is the picture. for the screen, --crop x,y,w,h should be just the video (16:9).
# a fullscreen stream on a 1512x982 macbook screen is 0,66,1512,850

import argparse
import atexit
import ctypes
import ctypes.util
import json
import re
import signal
import subprocess
import sys
import threading
import time
import warnings
from collections import deque

import cv2
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from camera import Anchors, CameraTracker
from track import BALL, GOALKEEPER, PLAYER, REFEREE, ROOT, SETTINGS, WEIGHTS, detect, load_detector, shirt_colours, to_pitch

import xgboost as xgb  # after torch (track), otherwise their OpenMP libraries clash and it segfaults

sys.path.insert(0, str(ROOT / "model"))
from features import add_memory, build_features

warnings.filterwarnings("ignore", category=RuntimeWarning)  # nanmean etc. on empty rows

MODEL = ROOT / "models" / "xg_dataset_gsr_light.ubj"
FEATURES = json.loads((ROOT / "data" / "processed" / "features.json").read_text())
FPS = 10           # frames looked at per second
ANCHOR_S = 2       # full pnlcalib fit this often (and right away after a cut), optical flow in between
HISTORY = 20       # seconds of snapshots kept for movement + memory features
TEAM_WINDOW = 60   # seconds of shirt colours used to split the teams
W, H = 1920, 1080


def video_frames(path, realtime, fps):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"can't open {path}")
    start, next_t = time.time(), 0.0
    while True:
        if not cap.grab():
            break
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
        if realtime:
            next_t = max(next_t, time.time() - start)  # fell behind: skip ahead
        if t + 1e-6 < next_t:
            continue
        ok, frame = cap.retrieve()
        if not ok:
            break
        if realtime:
            time.sleep(max(0, start + t - time.time()))
        yield t, frame
        next_t = t + 1 / fps


def screen_frames(crop, fps):
    # ffmpeg records the main screen (macos's own screenshot call hangs on macos 15), a thread keeps only the
    # newest frame so we never fall behind. crop is in screen points, like the numbers in a screenshot
    listing = subprocess.run(["ffmpeg", "-hide_banner", "-f", "avfoundation", "-list_devices", "true", "-i", ""],
                             capture_output=True, text=True).stderr
    device = re.search(r"\[(\d+)\] Capture screen 0", listing).group(1)
    core = ctypes.cdll.LoadLibrary(ctypes.util.find_library("CoreGraphics"))
    core.CGMainDisplayID.restype = ctypes.c_uint32
    core.CGDisplayPixelsWide.argtypes = [ctypes.c_uint32]
    pw = core.CGDisplayPixelsWide(core.CGMainDisplayID())  # main screen width in points (pixels / retina scale)
    view = f"scale={W}:{H}:flags=fast_bilinear"
    if crop:
        x, y, w, h = (f"{v}*iw/{pw}" for v in crop)  # points -> pixels
        view = f"crop={w}:{h}:{x}:{y}," + view

    # 15 fps and the fast scaler: at 30 fps with the default one, ffmpeg ate 3-4 cores.
    # passthrough: otherwise it floods the pipe with copies of the first frame
    ffmpeg = subprocess.Popen(
        ["ffmpeg", "-hide_banner", "-loglevel", "error",
         "-f", "avfoundation", "-capture_cursor", "0", "-framerate", "15", "-pixel_format", "bgr0",
         "-i", f"{device}:none", "-vf", view, "-fps_mode", "passthrough",
         "-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    atexit.register(ffmpeg.kill)  # don't leave it recording if we quit
    latest = [None]

    def read():
        size = W * H * 3
        while True:
            raw = ffmpeg.stdout.read(size)
            if len(raw) < size:
                break
            latest[0] = np.frombuffer(raw, np.uint8).reshape(H, W, 3)

    threading.Thread(target=read, daemon=True).start()
    try:
        waited = time.time()
        while latest[0] is None:
            if ffmpeg.poll() is not None or time.time() - waited > 10:
                raise RuntimeError("no picture from the screen recording, check the screen recording permission")
            time.sleep(0.05)
        start = time.time()
        while True:
            t = time.time() - start
            yield t, latest[0]
            time.sleep(max(0, start + t + 1 / fps - time.time()))
    finally:
        ffmpeg.kill()


class Teams:
    # k-means on the last minute of shirt colours (refit once a second), the cluster further left is "left"
    def __init__(self, s):
        self.s, self.seen, self.km = s, deque(), None

    def add(self, t, colours, xs):
        self.seen.extend((t, c, x) for c, x in zip(colours, xs))
        while self.seen and self.seen[0][0] < t - TEAM_WINDOW:
            self.seen.popleft()
        if len(self.seen) < 10:
            return
        self.km = KMeans(self.s["team_k"], n_init=5, random_state=0).fit(np.array([c for _, c, _ in self.seen]))
        a, b = np.argsort(np.bincount(self.km.labels_))[::-1][:2]
        past_x = np.array([x for _, _, x in self.seen])
        self.left = a if np.nanmean(past_x[self.km.labels_ == a]) < np.nanmean(past_x[self.km.labels_ == b]) else b
        self.big = (a, b)

    def __call__(self, colours):
        if self.km is None or not len(colours):
            return [None] * len(colours)
        sides = []
        for label in self.km.predict(np.array(colours)):
            if label not in self.big:
                sides.append(None)  # a small extra cluster (refs, keepers, odd colours)
            else:
                sides.append("left" if label == self.left else "right")
        return sides


def main_view(image, d):
    # main broadcast camera: lots of grass, several small players. close ups, crowd shots and studio fail this,
    # a wide replay angle can still pass. passes 98% of soccernet (main camera) frames
    hsv = cv2.cvtColor(cv2.resize(image, (192, 108)), cv2.COLOR_BGR2HSV)
    grass = ((hsv[..., 0] > 30) & (hsv[..., 0] < 90) & (hsv[..., 1] > 50)).mean()
    people = d["xyxy"][(d["cls"] != BALL) & (d["conf"] >= 0.3)]
    if len(people) < 3:
        return False
    return bool(grass > 0.35 and np.median(people[:, 3] - people[:, 1]) < 0.2 * H)


def predict(model, history):
    # "home" = left team, always attacking right
    frames = pd.DataFrame(history)
    frames["match_id"], frames["period"], frames["live"] = 0, 1, True
    attacks_right = pd.Series([True], name="home_attacks_right",
                              index=pd.MultiIndex.from_tuples([(0, 1)], names=["match_id", "period"]))
    matches = pd.DataFrame({"match_id": [0], "pitch_length": [105.0]})

    f = add_memory(build_features(frames, attacks_right, matches, max_players=20))
    f = f[f.second == frames.second.iloc[-1]]
    xg = model.predict(f[FEATURES].to_numpy(np.float32))
    return {"left" if home else "right": float(v) for home, v in zip(f.is_home, xg)}


class LiveTracker:
    def __init__(self, weights=WEIGHTS / "best.pt", s=SETTINGS):
        self.s = s
        self.detector, self.mapping = load_detector(weights)
        self.model = xgb.XGBRegressor()
        self.model.load_model(MODEL)
        self.anchors = Anchors()
        self.reset()

    def reset(self):
        self.camera = CameraTracker(max_hold_s=self.s["max_hold_s"])
        self.teams = Teams(self.s)
        self.history = deque(maxlen=HISTORY)
        self.second, self.last_anchor, self.last_ball = None, -1e9, None
        self.xg = {"left": 0.0, "right": 0.0}

    def process(self, t, image):
        image = cv2.resize(image, (W, H))
        d = detect(self.detector, self.mapping, image, 1280)
        main = main_view(image, d)

        # camera: optical flow every frame, pnlcalib anchors in the background
        if main:
            self.camera.step(image, d["xyxy"][d["cls"] != BALL])
        else:
            self.camera.reset()  # replay / close up: start again when the main camera is back
        done = self.anchors.poll()
        if done:
            self.camera.finish_anchor(*done, t)
        if main and not self.anchors.busy and (t - self.last_anchor >= ANCHOR_S or self.camera.h is None):
            self.camera.start_anchor(self.anchors.submit(image))
            self.last_anchor = t
        h = self.camera.h

        tick = int(t) != self.second
        self.second = int(t)
        row = {"ball_x": np.nan, "ball_y": np.nan, "ball_z": np.nan, "second": int(t), "t": t}
        for side in ["home", "away"]:
            row[f"{side}_x"], row[f"{side}_y"], row[f"{side}_gk"] = [], [], []
        objects = []

        if main and h is not None:
            feet = [to_pitch(h, (x1 + x2) / 2, y2) for x1, y1, x2, y2 in d["xyxy"]]
            conf = d["conf"] >= self.s["person_conf"]
            players = np.flatnonzero((d["cls"] == PLAYER) & conf)
            colours = shirt_colours(image, d["xyxy"][players])
            keep = ~np.isnan(colours[:, 0])
            players, colours = players[keep], colours[keep][:, 1:]
            if tick:
                self.teams.add(t, colours, [feet[i][0] for i in players])
            sides = self.teams(colours)

            def show(i, role, team):
                objects.append({"role": role, "team": team, "box": d["xyxy"][i].tolist(),
                                "pitch": [float(feet[i][0]), float(feet[i][1])]})

            def add_person(i, side, is_gk):
                show(i, "goalkeeper" if is_gk else "player", side)
                if side is None:
                    return
                key = "home" if side == "left" else "away"
                row[f"{key}_x"].append(feet[i][0])
                row[f"{key}_y"].append(feet[i][1])
                row[f"{key}_gk"].append(is_gk)

            for i, side in zip(players, sides):
                add_person(i, side, False)
            for i in np.flatnonzero((d["cls"] == GOALKEEPER) & conf):
                add_person(i, "left" if feet[i][0] < 0 else "right", True)  # each keeper guards their own half
            for i in np.flatnonzero((d["cls"] == REFEREE) & conf):
                show(i, "referee", None)

            balls = np.flatnonzero((d["cls"] == BALL) & (d["conf"] >= self.s["ball_conf"]))
            if len(balls):
                best = balls[np.argmax(d["conf"][balls])]
                row["ball_x"], row["ball_y"] = feet[best]
                self.last_ball = (t, *feet[best])
                show(best, "ball", None)

        if tick:
            # the model works in 1 s snapshots. if this frame missed the ball, use it from earlier in the second
            if np.isnan(row["ball_x"]) and main and self.last_ball and t - self.last_ball[0] < 1:
                row["ball_x"], row["ball_y"] = self.last_ball[1:]
            self.history.append(row)
            self.xg = predict(self.model, self.history)

        return {"t": t, "tick": tick, "xg": self.xg, "main_view": main, "camera": h is not None,
                "objects": objects, "players": len(row["home_x"]) + len(row["away_x"]),
                "ball": not np.isnan(row["ball_x"]), "image": image}

    def close(self):
        self.anchors.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, help="video file, or 'screen'")
    ap.add_argument("--crop", help="screen area x,y,w,h")
    ap.add_argument("--fps", type=float, default=FPS)
    ap.add_argument("--realtime", action="store_true", help="play a video file at normal speed")
    args = ap.parse_args()
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))  # exit normally, so ffmpeg gets stopped

    live = LiveTracker()
    if args.source == "screen":
        frames = screen_frames([int(v) for v in args.crop.split(",")] if args.crop else None, args.fps)
    else:
        frames = video_frames(args.source, args.realtime, args.fps)

    print("time   xG left  xG right  players  ball  camera  main view   fps")
    frames_done, start = 0, time.perf_counter()
    for t, image in frames:
        m = live.process(t, image)
        frames_done += 1
        if not m["tick"]:
            continue

        fps = frames_done / (time.perf_counter() - start)
        frames_done, start = 0, time.perf_counter()
        clock = f"{int(t) // 60:02d}:{int(t) % 60:02d}"
        ball, camera, main_view = ("yes" if m[k] else "no" for k in ("ball", "camera", "main_view"))
        print(f"{clock}  {m['xg']['left']:7.3f}  {m['xg']['right']:8.3f}  {m['players']:7d}  "
              f"{ball:>4}  {camera:>6}  {main_view:>9}  {fps:4.1f}", flush=True)
    live.close()


if __name__ == "__main__":
    main()
