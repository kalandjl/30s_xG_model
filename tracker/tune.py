# picks the tracker settings on the 7 held out train clips, using track.py's cache
#   tracker/.venv/bin/python tracker/tune.py --weights best

import argparse
import itertools
import json
import pickle

import numpy as np
from scipy.optimize import linear_sum_assignment

from track import CACHE, DATA, SETTINGS, build_predictions

VAL_CLIPS = ["SNGS-072", "SNGS-107", "SNGS-114", "SNGS-156", "SNGS-163", "SNGS-166", "SNGS-169"]


def load_truth(clip):
    labels = json.loads((DATA / "train" / clip / "Labels-GameState.json").read_text())
    people, balls = {}, {}
    for a in labels["annotations"]:
        if a.get("supercategory") != "object" or not a.get("bbox_pitch"):
            continue
        frame = int(a["image_id"]) % 1_000_000
        b, p, att = a["bbox_image"], a["bbox_pitch"], a["attributes"]
        x, y = p["x_bottom_middle"], p["y_bottom_middle"]
        if abs(x) > 55.5 or abs(y) > 37:
            continue
        if att["role"] in ("player", "goalkeeper"):
            people.setdefault(frame, []).append((b["x"], b["y"], b["w"], b["h"], x, y, att["team"], att["role"]))
        elif att["role"] == "ball":
            balls.setdefault(frame, (x, y))
    return people, balls


def iou(a, b):
    a = np.array([box[:4] for box in a], float)[:, None]
    b = np.array([box[:4] for box in b], float)[None]
    x1, y1 = np.maximum(a[..., 0], b[..., 0]), np.maximum(a[..., 1], b[..., 1])
    x2 = np.minimum(a[..., 0] + a[..., 2], b[..., 0] + b[..., 2])
    y2 = np.minimum(a[..., 1] + a[..., 3], b[..., 1] + b[..., 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    return inter / (a[..., 2] * a[..., 3] + b[..., 2] * b[..., 3] - inter)


def pitch_xy(p):
    return p["bbox_pitch"]["x_bottom_middle"], p["bbox_pitch"]["y_bottom_middle"]


def score(settings, cached, truth):
    found = missed = false_pos = n_frames = 0
    team_ok = team_n = 0
    ball_ok = ball_wrong = 0
    frame_errs = []

    for clip, items in cached.items():
        people, balls = truth[clip]
        by_frame = {}
        for p in build_predictions(clip, items, settings)["predictions"]:
            if p["supercategory"] == "object":
                by_frame.setdefault(int(p["image_id"]) % 1_000_000, []).append(p)

        clip_team = []
        for frame in {it["snapshot"] for it in items}:
            n_frames += 1
            gt = people.get(frame, [])
            pr = [p for p in by_frame.get(frame, []) if p["attributes"]["role"] in ("player", "goalkeeper")]

            errs, n_ok = [], 0
            if gt and pr:
                boxes = [tuple(p["bbox_image"].values()) for p in pr]
                ov = iou(gt, boxes)
                r, c = linear_sum_assignment(-ov)
                ok = ov[r, c] >= 0.3
                n_ok = ok.sum()
                for i, j in zip(r[ok], c[ok]):
                    if pr[j]["bbox_pitch"]:
                        x, y = pitch_xy(pr[j])
                        errs.append(np.hypot(x - gt[i][4], y - gt[i][5]))
                    if gt[i][7] == "player" and gt[i][6]:
                        clip_team.append(pr[j]["attributes"]["team"] == gt[i][6])
            found += n_ok
            missed += len(gt) - n_ok
            false_pos += len(pr) - n_ok
            if gt:
                frame_errs.append(np.median(errs) if errs else np.inf)

            pb = [p for p in by_frame.get(frame, []) if p["attributes"]["role"] == "ball" and p["bbox_pitch"]]
            if pb and frame in balls:
                x, y = pitch_xy(pb[0])
                close = np.hypot(x - balls[frame][0], y - balls[frame][1]) <= 5
                ball_ok += close
                ball_wrong += not close
            elif pb:
                ball_wrong += 1

        # a clip with the teams backwards is a different problem, so count it the right way round
        if clip_team:
            acc = np.mean(clip_team)
            team_ok += max(acc, 1 - acc) * len(clip_team)
            team_n += len(clip_team)

    frame_errs = np.array(frame_errs)
    return {
        "miss": missed / (found + missed),
        "false_pos_per_frame": false_pos / n_frames,
        "median_err": np.median(frame_errs[np.isfinite(frame_errs)]),
        "bad_camera": np.mean(frame_errs > 10),
        "wrong_team": 1 - team_ok / max(team_n, 1),
        "ball_ok": ball_ok / n_frames,
        "ball_wrong": ball_wrong / n_frames,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="best")
    args = ap.parse_args()
    cached = {c: pickle.loads((CACHE / "train" / args.weights / f"{c}.pkl").read_bytes()) for c in VAL_CLIPS}
    truth = {c: load_truth(c) for c in VAL_CLIPS}
    best = dict(SETTINGS)

    rows = []
    for jump, hold in itertools.product([5, 10, 20, 40, 1e9], [0, 1, 2, 4]):
        r = score({**best, "max_jump_m": jump, "max_hold_s": hold}, cached, truth)
        rows.append((r["bad_camera"], jump, hold))
    rows.sort()
    print("camera (bad, jump, hold):", rows[:5])
    best["max_jump_m"], best["max_hold_s"] = rows[0][1], rows[0][2]

    rows = []
    for conf in [0.15, 0.2, 0.3, 0.4, 0.5, 0.6]:
        r = score({**best, "person_conf": conf}, cached, truth)
        rows.append((r["miss"] * 13 + r["false_pos_per_frame"], conf))  # ~13 players in view
    rows.sort()
    print("person (errors per frame, conf):", rows[:4])
    best["person_conf"] = rows[0][1]

    rows = []
    for conf in [0.05, 0.1, 0.2, 0.3, 0.4, 0.5]:
        r = score({**best, "ball_conf": conf}, cached, truth)
        rows.append((r["ball_ok"] - r["ball_wrong"], conf))
    rows.sort(reverse=True)
    print("ball (ok - wrong, conf):", rows[:4])
    best["ball_conf"] = rows[0][1]

    rows = sorted((score({**best, "team_k": k}, cached, truth)["wrong_team"], k) for k in (2, 3, 4))
    print("teams (wrong, k):", rows)
    best["team_k"] = rows[0][1]

    print("\nbest:", best)
    print({k: round(float(v), 3) for k, v in score(best, cached, truth).items()})


if __name__ == "__main__":
    main()
