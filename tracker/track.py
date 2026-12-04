# light broadcast tracker: 1 frame a second (plus 1 frame 0.2s before it)
#   yolo -> players + ball, pnlcalib -> camera, shirt colours -> teams, feet + ball onto the pitch
#
#   tracker/.venv/bin/python tracker/track.py --split test

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision.transforms as T
import yaml
from PIL import Image
from sklearn.cluster import KMeans
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "sn-gamestate" / "data" / "SoccerNetGS"
WEIGHTS = ROOT / "tracker" / "weights"
CACHE = ROOT / "tracker" / "cache"

sys.path.insert(0, str(ROOT / "sn-gamestate" / "plugins" / "calibration"))
from pnlcalib.model.cls_hrnet import get_cls_net
from pnlcalib.utils.utils_calib import FramebyFrameCalib
from pnlcalib.utils.utils_heatmap import complete_keypoints, coords_to_dict, get_keypoints_from_heatmap_batch_maxpool

FPS = 25
GAP = 5  # frames between the extra frame and the snapshot
W, H = 1920, 1080
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"

# picked on held out train clips with tune.py
SETTINGS = {
    "person_conf": 0.3,
    "ball_conf": 0.2,
    "max_jump_m": 20,  # per second
    "max_hold_s": 4,
    "team_k": 2,
}

PLAYER, GOALKEEPER, REFEREE, BALL = 0, 1, 2, 3
ROLES = {PLAYER: "player", GOALKEEPER: "goalkeeper", REFEREE: "referee", BALL: "ball"}
CATEGORY = {"player": 1, "goalkeeper": 2, "referee": 3, "ball": 4}


class Calibrator:
    def __init__(self):
        cfg = yaml.safe_load(open(ROOT / "sn-gamestate/sn_gamestate/configs/modules/pitch/pnlcalib.yaml"))
        self.net = get_cls_net(cfg["cfg"])
        self.net.load_state_dict(torch.load(WEIGHTS / "pnl_SV_kp", map_location="cpu"))
        self.net.to(DEVICE).eval()
        self.resize = T.Compose([T.Resize((540, 960)), T.ToTensor()])
        self.solver = FramebyFrameCalib(W, H, denormalize=True)

    def __call__(self, image):
        x = self.resize(Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            heat = self.net(x)
        found = get_keypoints_from_heatmap_batch_maxpool(heat[:, :-1])
        kp = coords_to_dict(found, threshold=0.1611, ground_plane_only=True)[0]
        kp, lines = complete_keypoints(kp, {}, w=960, h=540, normalize=True)
        self.solver.update(kp, lines)
        ground = self.solver.heuristic_voting_ground(refine_lines=False)
        if ground is None:
            return None, None
        full = self.solver.heuristic_voting(refine_lines=False)
        return ground["homography"], (full["cam_params"] if full else None)


def load_detector(weights):
    model = YOLO(str(weights))
    names = model.names
    if "ball" in names.values():
        ids = {name: i for i, name in ROLES.items()}
        mapping = {i: ids[name] for i, name in names.items()}
    else:
        mapping = {0: PLAYER, 32: BALL}  # plain coco: person, sports ball
    return model, mapping


def shirt_colours(image, xyxy):
    # median Lab colour of the upper body, grass pixels removed
    colours = np.full((len(xyxy), 3), np.nan, dtype=np.float32)
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    for i, (x1, y1, x2, y2) in enumerate(xyxy.astype(int)):
        w, h = x2 - x1, y2 - y1
        if w < 4 or h < 8:
            continue
        ys = slice(y1 + int(0.15 * h), y1 + int(0.5 * h))
        xs = slice(x1 + int(0.25 * w), x2 - int(0.25 * w))
        grass = (hsv[ys, xs, 0] > 30) & (hsv[ys, xs, 0] < 90) & (hsv[ys, xs, 1] > 50)
        pixels = lab[ys, xs][~grass]
        if len(pixels) >= 5:
            colours[i] = np.median(pixels, axis=0)
    return colours


def detect(detector, mapping, image, imgsz):
    res = detector.predict(image, imgsz=imgsz, conf=0.05, classes=list(mapping), device=DEVICE, verbose=False)[0]
    if DEVICE == "mps":
        torch.mps.synchronize()
    return {
        "xyxy": res.boxes.xyxy.cpu().numpy(),
        "conf": res.boxes.conf.cpu().numpy(),
        "cls": np.array([mapping[int(c)] for c in res.boxes.cls.cpu().numpy()]),
    }


def run_networks(split, clip, detector, mapping, calibrator, imgsz):
    folder = DATA / split / clip / "img1"
    n_frames = len(list(folder.glob("*.jpg")))
    out = []
    for snap in range(FPS, n_frames + 1, FPS):
        times = {"detect": 0}
        start = time.perf_counter()
        for frame in (snap - GAP, snap):
            image = cv2.imread(str(folder / f"{frame:06d}.jpg"))

            t = time.perf_counter()
            dets = detect(detector, mapping, image, imgsz)
            times["detect"] += time.perf_counter() - t
            dets["colour"] = shirt_colours(image, dets["xyxy"])

            # camera barely moves in 0.2s, so only calibrate the snapshot
            if frame == snap:
                t = time.perf_counter()
                homography, camera = calibrator(image)
                times["calibrate"] = time.perf_counter() - t
            out.append({"frame": frame, "snapshot": snap, "dets": dets})

        for item in out[-2:]:
            item["homography"], item["camera"] = homography, camera
        times["total"] = time.perf_counter() - start
        out[-1]["times"] = times
    return out


def to_pitch(homography, u, v):
    p = homography @ np.array([u, v, 1.0])
    return p[0] / p[2], p[1] / p[2]


def view_shift(h_a, h_b):
    # median distance (m) a few image points move on the pitch between two cameras
    points = [(u, v) for u in (480, 960, 1440) for v in (540, 810, 1000)]
    a = np.array([to_pitch(h_a, u, v) for u, v in points])
    b = np.array([to_pitch(h_b, u, v) for u, v in points])
    return np.median(np.hypot(*(a - b).T))


def smooth_cameras(items, s):
    # a camera that jumps too far gets replaced by the last good one, for up to max_hold_s
    last_h, last_cam, last_t = None, None, -1e9
    for snap in sorted({it["snapshot"] for it in items}):
        group = [it for it in items if it["snapshot"] == snap]
        h, cam, t = group[0]["homography"], group[0]["camera"], snap / FPS
        recent = last_h is not None and t - last_t <= s["max_hold_s"]

        ok = h is not None
        if ok and recent:
            ok = view_shift(h, last_h) <= s["max_jump_m"] * (t - last_t)

        if ok:
            last_h, last_cam, last_t = h, cam, t
        elif recent:
            h, cam = last_h, last_cam
        else:
            h, cam = None, None

        for it in group:
            it["use_h"], it["use_cam"] = h, cam


def assign_teams(items, s):
    # k-means on shirt colour (a, b only, so shade doesn't matter). biggest 2 clusters are the teams
    rows = []
    for it in items:
        d = it["dets"]
        keep = (d["cls"] == PLAYER) & (d["conf"] >= s["person_conf"]) & ~np.isnan(d["colour"][:, 0])
        for i in np.flatnonzero(keep):
            x = it["pitch"][i][0] if it["pitch"][i] else np.nan
            rows.append((id(it), i, d["colour"][i][1:], x))
    if len(rows) < 10:
        return {}

    labels = KMeans(s["team_k"], n_init=5, random_state=0).fit_predict(np.array([r[2] for r in rows]))
    a, b = np.argsort(np.bincount(labels))[::-1][:2]
    xs = np.array([r[3] for r in rows])
    left = a if np.nanmean(xs[labels == a]) < np.nanmean(xs[labels == b]) else b

    teams = {}
    for (key, i, _, _), label in zip(rows, labels):
        if label in (a, b):
            teams[(key, i)] = "left" if label == left else "right"
    return teams


def build_predictions(clip, items, s=SETTINGS):
    smooth_cameras(items, s)
    for it in items:
        h = it["use_h"]
        it["pitch"] = [None] * len(it["dets"]["xyxy"])
        if h is not None:
            it["pitch"] = [to_pitch(h, (x1 + x2) / 2, y2) for x1, y1, x2, y2 in it["dets"]["xyxy"]]
    teams = assign_teams(items, s)

    clip_num = int(clip.split("-")[1])
    preds = []
    for it in items:
        image_id = f"3{clip_num:03d}{it['frame']:06d}"
        if it["use_cam"]:
            params = {k: float(v) if np.isscalar(v) else np.asarray(v).tolist() for k, v in it["use_cam"].items()}
            preds.append({"supercategory": "camera", "category_id": 6, "image_id": image_id,
                          "video_id": str(clip_num), "parameters": params})

        d = it["dets"]
        keep = list(np.flatnonzero((d["cls"] != BALL) & (d["conf"] >= s["person_conf"])))
        balls = np.flatnonzero((d["cls"] == BALL) & (d["conf"] >= s["ball_conf"]))
        if len(balls):
            keep.append(balls[np.argmax(d["conf"][balls])])

        for i in keep:
            pitch = it["pitch"][i]  # None if there's no camera, the box still counts as detected
            x1, y1, x2, y2 = d["xyxy"][i].tolist()
            role = ROLES[int(d["cls"][i])]
            team, bbox_pitch = None, None
            if pitch:
                bbox_pitch = {"x_bottom_middle": float(pitch[0]), "y_bottom_middle": float(pitch[1])}
            if role == "player":
                team = teams.get((id(it), i))
            elif role == "goalkeeper" and pitch:
                team = "left" if pitch[0] < 0 else "right"
            preds.append({
                "supercategory": "object", "category_id": CATEGORY[role],
                "image_id": image_id, "video_id": str(clip_num), "track_id": int(i),
                "bbox_image": {"x": x1, "y": y1, "w": x2 - x1, "h": y2 - y1},
                "bbox_pitch": bbox_pitch,
                "attributes": {"role": role, "jersey": None, "team": team},
            })
    return {"predictions": preds}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--clips", nargs="*")
    ap.add_argument("--weights", default=str(WEIGHTS / "best.pt"))
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--out", default=str(ROOT / "data" / "raw" / "gsr" / "predictions_light"))
    args = ap.parse_args()

    clips = args.clips or sorted(p.name for p in (DATA / args.split).iterdir() if p.name.startswith("SNGS"))
    cache_dir = CACHE / args.split / Path(args.weights).stem
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    detector = None
    for n, clip in enumerate(clips, 1):
        cache = cache_dir / f"{clip}.pkl"
        if cache.exists():
            items = pickle.loads(cache.read_bytes())
        else:
            if detector is None:
                detector, mapping = load_detector(args.weights)
                calibrator = Calibrator()
            items = run_networks(args.split, clip, detector, mapping, calibrator, args.imgsz)
            cache.write_bytes(pickle.dumps(items))

        (out_dir / f"{clip}.json").write_text(json.dumps(build_predictions(clip, items)))
        total = np.mean([it["times"]["total"] for it in items if "times" in it])
        print(f"{n}/{len(clips)} {clip}  {total:.2f}s per snapshot", flush=True)


if __name__ == "__main__":
    main()
