# soccernet gsr train split -> yolo dataset (player / goalkeeper / referee / ball), images symlinked
#   tracker/.venv/bin/python tracker/make_yolo_dataset.py

import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TRAIN = ROOT / "sn-gamestate" / "data" / "SoccerNetGS" / "train"
OUT = ROOT / "tracker" / "data" / "yolo"

CLASSES = {"player": 0, "goalkeeper": 1, "referee": 2, "ball": 3}
EVERY = 10  # neighbouring frames are almost the same
N_VAL = 7   # train clips held back for validation and tune.py
W, H = 1920, 1080

clips = sorted(p.name for p in TRAIN.iterdir() if p.name.startswith("SNGS"))
random.Random(0).shuffle(clips)
val_clips = set(clips[:N_VAL])

counts = {"train": 0, "val": 0}
for clip in clips:
    split = "val" if clip in val_clips else "train"
    (OUT / "images" / split).mkdir(parents=True, exist_ok=True)
    (OUT / "labels" / split).mkdir(parents=True, exist_ok=True)

    labels = json.loads((TRAIN / clip / "Labels-GameState.json").read_text())
    boxes = {}
    for a in labels["annotations"]:
        role = (a.get("attributes") or {}).get("role")
        if a.get("supercategory") != "object" or role not in CLASSES:
            continue
        b = a["bbox_image"]
        line = f"{CLASSES[role]} {(b['x'] + b['w'] / 2) / W:.6f} {(b['y'] + b['h'] / 2) / H:.6f} {b['w'] / W:.6f} {b['h'] / H:.6f}"
        boxes.setdefault(a["image_id"], []).append(line)

    for img in labels["images"]:
        frame = int(img["file_name"].split(".")[0])
        if (frame - 1) % EVERY or not img.get("has_labeled_person", True):
            continue
        name = f"{clip}_{frame:06d}"
        link = OUT / "images" / split / f"{name}.jpg"
        if not link.exists():
            link.symlink_to(TRAIN / clip / "img1" / img["file_name"])
        (OUT / "labels" / split / f"{name}.txt").write_text("\n".join(boxes.get(img["image_id"], [])))
        counts[split] += 1

names = "".join(f"  {i}: {n}\n" for n, i in CLASSES.items())
(OUT / "data.yaml").write_text(f"path: {OUT}\ntrain: images/train\nval: images/val\nnames:\n{names}")
print(counts, "val clips:", sorted(val_clips))
