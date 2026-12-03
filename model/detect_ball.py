# runs a normal yolo model on soccernet frames and keeps the best "sports ball" box per frame.
# the gsr baseline only finds people so the ball needs its own detector.
# run with the sn-gamestate venv since it has ultralytics:
#   sn-gamestate/.venv/bin/python model/detect_ball.py
#
# it's slow on a mac (~2.5s a frame on cpu, mps is even slower with this torch version),
# so it only does 1 frame a second and saves after every clip so you can use partial results.

from pathlib import Path

import pandas as pd
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
CLIPS = ROOT / "sn-gamestate" / "data" / "SoccerNetGS" / "test"
WEIGHTS = ROOT / "sn-gamestate" / "pretrained_models" / "yolo" / "yolo11m.pt"
OUT = ROOT / "data" / "raw" / "gsr" / "ball_detections.csv"

SPORTS_BALL = 32  # coco class id
EVERY = 25        # clips are 25 fps so this is 1 frame a second

model = YOLO(str(WEIGHTS))
OUT.parent.mkdir(parents=True, exist_ok=True)

done = set(pd.read_csv(OUT).clip) if OUT.exists() else set()
clips = sorted(p for p in CLIPS.iterdir() if p.name.startswith("SNGS"))

for n, clip in enumerate(clips, 1):
    if clip.name in done:
        continue
    frames = sorted((clip / "img1").glob("*.jpg"))[::EVERY]
    rows = []
    # big image size since the ball is only ~15px across
    results = model.predict([str(f) for f in frames], classes=[SPORTS_BALL], conf=0.05,
                            imgsz=1280, device="cpu", stream=True, verbose=False)
    for frame, res in zip(frames, results):
        row = {"clip": clip.name, "frame": int(frame.stem)}
        if len(res.boxes):
            best = res.boxes.conf.argmax()
            x1, y1, x2, y2 = res.boxes.xyxy[best].tolist()
            row.update(u=(x1 + x2) / 2, v=y2, conf=float(res.boxes.conf[best]))
        rows.append(row)
    pd.DataFrame(rows, columns=["clip", "frame", "u", "v", "conf"]).to_csv(OUT, mode="a", header=not OUT.exists(), index=False)
    print(f"{n}/{len(clips)} {clip.name}", flush=True)

print("done", OUT)
