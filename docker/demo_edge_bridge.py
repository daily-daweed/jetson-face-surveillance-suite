#!/usr/bin/env python3
"""
demo_edge_bridge.py - Complete CPU Demo Edge Simulator for jetson-face-surveillance-suite

Provides:
1. Auto-seeding of the 2 demo gallery subjects (`STF-101`, `VIP-201`) with real portraits
   and real 512D ArcFace embeddings into LCC SQLite WAL + /data/storage/gallery/.
2. Live MJPEG video streaming on port 8080 (`/stream?cam=cam_0|cam_1|cam_2`) with
   embedded RetinaFace + Masked-PPO 2-Shot RL bounding boxes.
3. Live `TELEMETRY` heartbeats over TCP :9000 so `/topology` and HUD telemetry stay ONLINE.
4. Synchronized real-frame `FRAME_CAPTURE` detections (`KNOWN` linked to enrolled persons
   + `UNKNOWN` classroom visitor for FAISS clustering + `cam_2` zone alerts).
"""

import asyncio
import base64
import json
import os
import shutil
import socket
import sys
import threading
import time
import types
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from sqlalchemy import select
import uvicorn

APP_ROOT = Path("/app")
if "lcc_server" not in sys.modules:
    pkg = types.ModuleType("lcc_server")
    pkg.__path__ = [str(APP_ROOT)]
    pkg.__file__ = str(APP_ROOT / "__init__.py")
    sys.modules["lcc_server"] = pkg
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from lcc_server.app.core.config import settings
from lcc_server.app.core.database import AsyncSessionLocal
from lcc_server.app.models.person import Person, PersonEmbedding
from lcc_server.app.models.watchlist import Watchlist

DEMO_DIR = Path(os.getenv("DEMO_VIDEOS_DIR", "/demo_videos"))
GALLERY_DIR = Path(os.getenv("DEMO_GALLERY_DIR", "/demo_gallery"))
LCC_TCP_HOST = os.getenv("LCC_TCP_HOST", "127.0.0.1")
LCC_TCP_PORT = int(os.getenv("LCC_TCP_PORT", "9000"))
STREAM_PORT = int(os.getenv("DEMO_STREAM_PORT", "8080"))
EVENT_INTERVAL_SEC = float(os.getenv("DEMO_EVENT_INTERVAL_SEC", "6.0"))

CAM_VIDEO_MAP = {
    "cam_0": "cam0_entrance.mp4",
    "cam_1": "cam1_staff_gate.mp4",
    "cam_2": "cam2_lobby.mp4",
}

frame_buffers: dict[str, list[bytes]] = {}
meta_events: list[dict] = []
gallery_seed: dict = {}


def load_demo_assets() -> None:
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

    seed_file = GALLERY_DIR / "gallery_seed.json"
    if seed_file.is_file():
        with open(seed_file, "r", encoding="utf-8") as f:
            gallery_seed.update(json.load(f))


async def ensure_demo_gallery_enrolled() -> None:
    """Enroll the 2 people from the demo videos into SQLite WAL + /data/storage/gallery."""
    persons_cfg = gallery_seed.get("persons", [])
    if not persons_cfg:
        return

    storage_root = Path(settings.STORAGE_DIR)
    async with AsyncSessionLocal() as session:
        wl_rows = (await session.execute(select(Watchlist))).scalars().all()
        wl_map = {w.code: w.id for w in wl_rows}

        for p_cfg in persons_cfg:
            code = p_cfg["person_code"]
            existing = (await session.execute(select(Person).where(Person.person_code == code))).scalar_one_or_none()
            if existing:
                continue

            dest_dir = storage_root / "gallery" / code
            dest_dir.mkdir(parents=True, exist_ok=True)
            src_img = GALLERY_DIR / p_cfg["avatar_file"]
            rel_avatar = None
            if src_img.is_file():
                shutil.copy2(src_img, dest_dir / "profile.jpg")
                rel_avatar = f"gallery/{code}/profile.jpg"

            person = Person(
                person_code=code,
                full_name=p_cfg["full_name"],
                department=p_cfg.get("department"),
                job_title=p_cfg.get("job_title"),
                watchlist_id=wl_map.get(p_cfg.get("watchlist_code", "STAFF")),
                avatar_path=rel_avatar,
                notes="عضو دمو استخراج‌شده از ویدیوهای نمونه با ArcFace 512D",
                is_active=True,
            )
            session.add(person)
            await session.flush()

            emb_list = p_cfg.get("embedding", [])
            if len(emb_list) == 512:
                emb_bytes = np.array(emb_list, dtype=np.float32).tobytes()
                session.add(
                    PersonEmbedding(
                        person_id=person.id,
                        embedding_vector=emb_bytes,
                        photo_path=rel_avatar,
                        quality_score=0.92,
                    )
                )
            print(f"[demo-bridge] Enrolled gallery member: {code} ({p_cfg['full_name']})")

        await session.commit()


class PersistentTcpClient:
    """Keeps a persistent TCP connection to LCC :9000 so EdgeDevice stays ONLINE like service_gateway.py."""

    def __init__(self, host: str, port: int):
        self.host = host
        self.port = port
        self.sock: socket.socket | None = None

    def connect(self) -> bool:
        if self.sock is not None:
            return True
        try:
            s = socket.create_connection((self.host, self.port), timeout=5.0)
            s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self.sock = s
            return True
        except OSError:
            self.sock = None
            return False

    def send_json(self, obj: dict) -> bool:
        wire = (json.dumps(obj) + "\n").encode("utf-8")
        for _ in range(2):
            if not self.connect():
                return False
            try:
                assert self.sock is not None
                self.sock.sendall(wire)
                return True
            except OSError:
                try:
                    if self.sock is not None:
                        self.sock.close()
                except OSError:
                    pass
                self.sock = None
        return False


def build_telemetry_packet(tick: int) -> dict:
    temp_wave = 52.0 + (tick % 5) * 0.6
    return {
        "version": "1.0",
        "type": "TELEMETRY",
        "source": "jetson_edge",
        "message_id": f"telem-{int(time.time() * 1000)}",
        "payload": {
            "sender_source": "jetson_edge",
            "name": "نود پردازش دمو (Docker Edge Bridge)",
            "ip_address": "127.0.0.1",
            "gpu_temp": round(temp_wave, 1),
            "gpu_usage_pct": 38.0 + (tick % 4) * 3.0,
            "cpu_temp": round(46.0 + (tick % 4) * 0.5, 1),
            "cpu_usage_pct": 16.5 + (tick % 3) * 2.0,
            "ram_usage_mb": 4240 + (tick % 5) * 18,
            "ram_total_mb": 15779,
            "power_watts": 19.4,
            "deepstream_fps": 45.0,
            "fps": 15.0,
            "frame_width": 720,
            "frame_height": 404,
            "cameras": [
                {"camera_code": "cam_0", "fps": 15.0, "frame_width": 720, "frame_height": 404, "codec": "H.264 / MJPEG Demo", "bitrate_kbps": 1200},
                {"camera_code": "cam_1", "fps": 25.0, "frame_width": 720, "frame_height": 404, "codec": "H.264 / MJPEG Demo", "bitrate_kbps": 1200},
                {"camera_code": "cam_2", "fps": 15.0, "frame_width": 720, "frame_height": 404, "codec": "H.264 / MJPEG Demo", "bitrate_kbps": 1400},
            ],
        },
    }


def build_detection_packet(cam: str, ev: dict, tid_offset: int, trigger_zone_alarm: bool = False) -> dict:
    frames = frame_buffers.get(cam, [])
    idx = min(int(ev.get("frame_idx", 0)), max(0, len(frames) - 1))
    b64 = base64.b64encode(frames[idx]).decode("ascii") if frames else ""

    persons = gallery_seed.get("persons", [])
    male_p = persons[0] if len(persons) > 0 else {}
    female_p = persons[1] if len(persons) > 1 else {}
    unk_emb = gallery_seed.get("unknown_sample_embedding")

    if cam == "cam_0":
        detections = [{
            "person_code": male_p.get("person_code", "STF-101"),
            "person_name": male_p.get("full_name", "امیرحسین رضایی"),
            "recognition_status": "KNOWN",
            "confidence": 0.94,
            "quality_score": float(ev.get("q", 0.58)),
            "spoof_score": 0.02,
            "dwell_seconds": 2.4,
            "track_id": int(ev.get("track_id", 2)) + tid_offset,
            "box": ev.get("box", [339, 128, 398, 206]),
            "embedding": male_p.get("embedding"),
        }]
    elif cam == "cam_1" or trigger_zone_alarm:
        detections = [{
            "person_code": "",
            "person_name": "ناشناس",
            "recognition_status": "UNKNOWN",
            "confidence": 0.36,
            "quality_score": float(ev.get("q", 0.71)),
            "spoof_score": 0.03,
            "dwell_seconds": 1.9,
            "track_id": 700 + (tid_offset % 5),
            "box": ev.get("box", [440, 140, 495, 210]),
            "embedding": unk_emb,
        }]
    else:  # cam_2: lobby shows enrolled VIP female
        detections = [{
            "person_code": female_p.get("person_code", "VIP-201"),
            "person_name": female_p.get("full_name", "سارا محمدی"),
            "recognition_status": "KNOWN",
            "confidence": 0.96,
            "quality_score": float(ev.get("q", 0.74)),
            "spoof_score": 0.01,
            "dwell_seconds": 2.8,
            "track_id": int(ev.get("track_id", 2)) + tid_offset,
            "box": ev.get("box", [137, 90, 230, 212]),
            "embedding": female_p.get("embedding"),
        }]

    return {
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
            "detections": detections,
        },
    }


def background_sync_loop() -> None:
    tcp = PersistentTcpClient(LCC_TCP_HOST, LCC_TCP_PORT)
    for _ in range(40):
        if tcp.connect():
            break
        time.sleep(0.5)

    try:
        asyncio.run(ensure_demo_gallery_enrolled())
    except Exception as exc:
        print(f"[demo-bridge] Gallery enrollment error: {exc}")

    tcp.send_json(build_telemetry_packet(0))

    meta_by_cam = {e["cam"]: e for e in meta_events}
    cam_order = ["cam_0", "cam_1", "cam_2"]

    cycle = 0
    for cam in cam_order:
        ev = meta_by_cam.get(cam, {"cam": cam, "frame_idx": 60, "q": 0.70, "track_id": 1})
        if tcp.send_json(build_detection_packet(cam, ev, cycle * 10)):
            print(f"[demo-bridge] Sent initial golden-shot detection for {cam}")
        time.sleep(0.6)

    # Trigger 1 authentic RESTRICTED_ZONE alert on cam_2 (unknown visitor in VIP zone)
    ev_c2 = meta_by_cam.get("cam_1", {"cam": "cam_2", "frame_idx": 60, "q": 0.70, "track_id": 1})
    tcp.send_json(build_detection_packet("cam_2", ev_c2, 99, trigger_zone_alarm=True))

    step = 0
    while True:
        time.sleep(EVENT_INTERVAL_SEC)
        step += 1
        tcp.send_json(build_telemetry_packet(step))
        cam = cam_order[step % len(cam_order)]
        ev = meta_by_cam.get(cam, {"cam": cam, "frame_idx": 60, "q": 0.70, "track_id": 1})
        tcp.send_json(build_detection_packet(cam, ev, step * 10))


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
    load_demo_assets()
    threading.Thread(target=background_sync_loop, daemon=True).start()
    uvicorn.run(app, host="0.0.0.0", port=STREAM_PORT, log_level="warning")


if __name__ == "__main__":
    main()
