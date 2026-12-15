#!/usr/bin/env python3
"""
demo_edge_bridge.py - Live CPU Demo Streamer (:8080 MJPEG) & Real-Frame TCP Event Feeder (:9000)

Allows `docker compose --profile demo up` to display 3 real annotated face-tracking video streams
inside the LCC Dashboard player (`cam_0`, `cam_1`, `cam_2`) and inject matching real-frame
detection events without requiring a GPU or DeepStream container.
"""

import asyncio
import base64
import json
import os
import socket
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
import uvicorn

DEMO_DIR = Path(os.getenv("DEMO_VIDEOS_DIR", "/demo_videos"))
LCC_TCP_HOST = os.getenv("LCC_TCP_HOST", "127.0.0.1")
LCC_TCP_PORT = int(os.getenv("LCC_TCP_PORT", "9000"))
STREAM_PORT = int(os.getenv("DEMO_STREAM_PORT", "8080"))
EVENT_INTERVAL_SEC = float(os.getenv("DEMO_EVENT_INTERVAL_SEC", "8.0"))

CAM_VIDEO_MAP = {
    "cam_0": "cam0_entrance.mp4",
    "cam_1": "cam1_staff_gate.mp4",
    "cam_2": "cam2_lobby.mp4",
}

CAM_PERSONAS = {
    "cam_0": {"name": "ناشناس (ورودی اصلی)", "status": "UNKNOWN", "conf": 0.42, "spoof": 0.03},
    "cam_1": {"name": "بازدیدکننده گیت ۲", "status": "UNKNOWN", "conf": 0.44, "spoof": 0.02},
    "cam_2": {"name": "مریم احمدی", "status": "KNOWN", "conf": 0.93, "spoof": 0.01},
}

frame_buffers: dict[str, list[bytes]] = {}
meta_events: list[dict] = []


def load_demo_videos() -> None:
    """Pre-encode looping MJPEG frames from the 3 lightweight demo MP4 files."""
    for cam_code, fname in CAM_VIDEO_MAP.items():
        fpath = DEMO_DIR / fname
        if not fpath.is_file():
            print(f"[demo-bridge] Warning: {fpath} not found")
            frame_buffers[cam_code] = []
            continue
        cap = cv2.VideoCapture(str(fpath))
        encoded = []
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            ok_jpg, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 82])
            if ok_jpg:
                encoded.append(buf.tobytes())
        cap.release()
        frame_buffers[cam_code] = encoded
        print(f"[demo-bridge] Loaded {cam_code} ({fname}): {len(encoded)} frames")

    meta_file = DEMO_DIR / "demo_meta.json"
    if meta_file.is_file():
        with open(meta_file, "r", encoding="utf-8") as f:
            meta_events[:] = json.load(f)


def build_event_packet(ev: dict, tid_offset: int) -> bytes:
    cam = ev["cam"]
    frames = frame_buffers.get(cam, [])
    idx = min(int(ev.get("frame_idx", 0)), max(0, len(frames) - 1))
    b64 = base64.b64encode(frames[idx]).decode("ascii") if frames else ""
    persona = CAM_PERSONAS.get(cam, CAM_PERSONAS["cam_0"])
    pkt = {
        "version": "1.0",
        "type": "LOG",
        "source": "jetson_edge",
        "message_id": f"demo-{cam}-{int(time.time() * 1000)}",
        "payload": {
            "sender_source": "jetson_edge",
            "event": "FRAME_CAPTURE",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "camera_source": cam,
            "image_base64": b64,
            "detections": [
                {
                    "person_name": persona["name"],
                    "recognition_status": persona["status"],
                    "confidence": persona["conf"],
                    "quality_score": float(ev.get("q", 0.72)),
                    "spoof_score": persona["spoof"],
                    "dwell_seconds": 2.1,
                    "track_id": int(ev.get("track_id", 1)) + tid_offset,
                    "box": ev.get("box", [200, 90, 320, 240]),
                }
            ],
        },
    }
    return (json.dumps(pkt) + "\n").encode("utf-8")


def event_feeder_loop() -> None:
    """Periodically send real-frame golden-shot events from the demo videos to LCC TCP :9000."""
    # Wait until LCC TCP ingest port is listening
    for _ in range(40):
        try:
            with socket.create_connection((LCC_TCP_HOST, LCC_TCP_PORT), timeout=2.0):
                break
        except OSError:
            time.sleep(0.5)

    if not meta_events:
        return

    # Initial 3-camera burst
    cycle = 0
    for ev in meta_events:
        try:
            wire = build_event_packet(ev, cycle * 10)
            with socket.create_connection((LCC_TCP_HOST, LCC_TCP_PORT), timeout=3.0) as sock:
                sock.sendall(wire)
            print(f"[demo-bridge] Sent initial golden-shot event for {ev['cam']}")
            time.sleep(0.6)
        except OSError as exc:
            print(f"[demo-bridge] Initial send skipped: {exc}")

    # Ongoing periodic updates so the dashboard feels alive
    idx = 0
    while True:
        time.sleep(EVENT_INTERVAL_SEC)
        cycle += 1
        ev = meta_events[idx % len(meta_events)]
        idx += 1
        try:
            wire = build_event_packet(ev, cycle * 10)
            with socket.create_connection((LCC_TCP_HOST, LCC_TCP_PORT), timeout=3.0) as sock:
                sock.sendall(wire)
        except OSError:
            pass


app = FastAPI(title="LCC Demo MJPEG Streamer")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
async def health():
    return {"status": "ok", "cameras": {k: len(v) for k, v in frame_buffers.items()}}


@app.get("/select_cam")
async def select_cam(cam: str = Query("cam_0")):
    return {"ok": True, "selected": cam}


async def mjpeg_generator(cam: str):
    frames = frame_buffers.get(cam) or frame_buffers.get("cam_0") or []
    i = 0
    while True:
        if not frames:
            await asyncio.sleep(0.5)
            continue
        jpg = frames[i % len(frames)]
        i += 1
        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n"
            + f"Content-Length: {len(jpg)}\r\n\r\n".encode("ascii")
            + jpg
            + b"\r\n"
        )
        await asyncio.sleep(1.0 / 15.0)


@app.get("/stream")
async def stream_camera(cam: str = Query("cam_0")):
    target = cam if cam in frame_buffers else "cam_0"
    return StreamingResponse(
        mjpeg_generator(target),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


def main() -> None:
    load_demo_videos()
    threading.Thread(target=event_feeder_loop, daemon=True).start()
    uvicorn.run(app, host="0.0.0.0", port=STREAM_PORT, log_level="warning")


if __name__ == "__main__":
    main()
