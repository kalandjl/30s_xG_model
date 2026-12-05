# live xG app: runs the tracker + xG model on the screen (or a video file) and streams every frame to the web page
#   tracker/.venv/bin/python tracker/server.py      then open http://localhost:8000 (after `npm run build` in web/)
#   cd web && npm run dev                            dev page on http://localhost:5173
#   tracker/.venv/bin/python tracker/server.py --source screen --crop 0,66,1512,850    starts recording right away

import argparse
import asyncio
import base64
import threading
import time
import traceback
from collections import deque
from contextlib import asynccontextmanager

import cv2
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from live import FPS, LiveTracker, screen_frames, video_frames
from track import ROOT

WEB = ROOT / "web" / "dist"
CHART_SECONDS = 600


class Recorder:
    # loads the networks once, then runs one recording at a time in a background thread
    def __init__(self):
        self.live = LiveTracker()
        self.thread, self.stopping = None, threading.Event()
        self.lock = threading.Lock()
        self.latest, self.count, self.error, self.source = None, 0, None, None
        self.seconds = 0  # seconds analysed in the current recording

    def start(self, source, crop=None):
        self.stop()
        self.stopping.clear()
        self.error, self.source, self.seconds = None, source, 0
        self.thread = threading.Thread(target=self.run, args=(source, crop), daemon=True)
        self.thread.start()

    def stop(self):
        self.stopping.set()
        if self.thread:
            self.thread.join(timeout=10)
        self.thread = None

    @property
    def running(self):
        return self.thread is not None and self.thread.is_alive()

    def run(self, source, crop):
        frames = None
        try:
            frames = screen_frames(crop, FPS) if source == "screen" else video_frames(source, True, FPS)
            self.live.reset()
            chart = deque(maxlen=CHART_SECONDS)
            totals = {"left": 0.0, "right": 0.0}
            times = deque(maxlen=FPS * 2)

            for t, image in frames:
                if self.stopping.is_set():
                    break
                m = self.live.process(t, image)
                times.append(time.perf_counter())
                if m["tick"]:
                    # every shot is inside 30 one-second windows, so the sum / 30 is roughly the xG so far
                    for side in totals:
                        totals[side] += m["xg"][side] / 30
                    chart.append({"t": round(t, 1), **m["xg"]})
                    self.seconds += 1

                jpg = cv2.imencode(".jpg", cv2.resize(m["image"], (960, 540)), [cv2.IMWRITE_JPEG_QUALITY, 70])[1]
                fps = (len(times) - 1) / (times[-1] - times[0]) if len(times) > 1 else 0
                message = {
                    "t": round(t, 2),
                    "xg": m["xg"],
                    "totals": totals.copy(),
                    "chart": list(chart) if m["tick"] else None,
                    "main_view": m["main_view"],
                    "camera": m["camera"],
                    "objects": m["objects"],
                    "fps": round(fps, 1),
                    "frame": "data:image/jpeg;base64," + base64.b64encode(jpg.tobytes()).decode(),
                }
                with self.lock:
                    self.latest, self.count = message, self.count + 1
        except Exception:
            self.error = traceback.format_exc(limit=3)
            print(self.error, flush=True)
        finally:
            if frames is not None:
                frames.close()  # stops the screen recording (ffmpeg)


recorder = None
start_args = {}


@asynccontextmanager
async def lifespan(app):
    global recorder
    recorder = Recorder()
    if start_args.get("source"):
        recorder.start(start_args["source"], start_args.get("crop"))
    yield
    recorder.stop()
    recorder.live.close()


app = FastAPI(lifespan=lifespan)


class StartRequest(BaseModel):
    source: str = "screen"   # "screen" or a video file path
    crop: str | None = None  # "x,y,w,h" for the screen


@app.post("/api/start")
def start(req: StartRequest):
    crop = [int(v) for v in req.crop.split(",")] if req.crop else None
    recorder.start(req.source, crop)
    return status()


@app.post("/api/stop")
def stop():
    recorder.stop()
    return status()


@app.get("/api/status")
def status():
    r = recorder
    return {"running": r.running, "source": r.source, "error": r.error, "seconds": r.seconds}


@app.websocket("/ws")
async def updates(ws: WebSocket):
    await ws.accept()
    seen = -1
    try:
        while True:
            with recorder.lock:
                message, count = recorder.latest, recorder.count
            if message and count != seen:
                seen = count
                await ws.send_json({**message, "running": recorder.running, "error": recorder.error})
            await asyncio.sleep(0.02)
    except WebSocketDisconnect:
        pass


if WEB.exists():
    app.mount("/", StaticFiles(directory=WEB, html=True), name="web")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", help="'screen' or a video file, starts recording right away")
    ap.add_argument("--crop", help="screen area x,y,w,h")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()
    start_args.update(source=args.source, crop=[int(v) for v in args.crop.split(",")] if args.crop else None)
    uvicorn.run(app, host="127.0.0.1", port=args.port)
