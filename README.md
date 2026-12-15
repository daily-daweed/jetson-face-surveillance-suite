<div align="center">

# 🚀 Jetson Face Surveillance Suite (All-in-One Docker Stack)

**End-to-End Dockerized Multi-Camera Edge Face Analytics: DeepStream + Adaptive 2-Shot RL + FastAPI Command Dashboard + Virtual RTSP Cameras**

[![Language: English](https://img.shields.io/badge/Docs-English-blue.svg)](README.md)
[![Language: Persian](https://img.shields.io/badge/Docs-%D9%81%D8%A7%D8%B1%D8%B3%DB%8C-green.svg)](README.fa.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Docker Compose](https://img.shields.io/badge/Docker-Compose%20Ready-2496ED.svg?logo=docker&logoColor=white)](#docker-quickstart)
[![NVIDIA DeepStream](https://img.shields.io/badge/NVIDIA-DeepStream%20%2B%20TensorRT-76B900.svg)](#full-stack-architecture)

<br />

<img src="assets/demo.gif" alt="Live RetinaFace + NvSORT + Adaptive 2-Shot RL Golden-Shot Demo" width="760" />

*Live inference demo running `RetinaFace` 5-landmark detection, IoU/NvSORT tracking, `SimilarityRegressor`, and **Masked-PPO Adaptive 2-Shot Fusion** (`TRACKING (WAIT)` → `SHOT 1` → `2-SHOT FUSED -> SENT`) on real walking footage.*

</div>

---

## Table of Contents
- [Why This Umbrella Repository?](#why-this-umbrella-repository)
- [Modular Repositories (Git Submodules)](#modular-repositories-git-submodules)
- [Full-Stack Architecture](#full-stack-architecture)
- [Docker Quickstart](#docker-quickstart)
  - [Option A: CPU-Only Quick Demo (Dashboard + Traffic Sim + RTSP)](#option-a-cpu-only-quick-demo)
  - [Option B: Full GPU Stack (x86_64 Workstation)](#option-b-full-gpu-stack-x86_64-workstation)
  - [Option C: NVIDIA Jetson Orin / Xavier (L4T)](#option-c-nvidia-jetson-orin--xavier-l4t)
  - [Camera Sources: Real CCTV/IP or Virtual RTSP](#camera-sources-real-cctvip-or-virtual-rtsp)
- [Dashboard Preview](#dashboard-preview)
- [🚧 Roadmap & Incomplete Engineering Work (Help Wanted)](#-roadmap--incomplete-engineering-work-help-wanted)
- [Contributions, Issues & Feedback](#-contributions-issues--feedback)
- [License](#license)

---

## Why This Umbrella Repository?

Instead of streaming heavy raw video from every CCTV camera to an expensive central GPU farm—which fails under **WAN bandwidth saturation, packet drops, high latency, and Loss-of-Signal (LoS) outages**—**`jetson-face-surveillance-suite`** implements an **Edge-First, Multi-Source Parallel Architecture** built for **NVIDIA Jetson (Orin / Xavier)** and **TensorRT x86_64 workstations**:

* **⚡ Parallel Multi-Source Edge Inference (`4` to `16` Cameras):** Decodes and batches **`4 × 1280×720`** (or `1080p`) RTSP streams concurrently on-device using hardware **NVDEC**, **DeepStream `NvStreamMux`**, **RetinaFace-R34 (FP16)**, and **NvSORT** tracking (`stride=2`).
* **🎯 Metadata-Only Transport (Zero Raw-Video Backhaul):** Video decoding, CUDA Sobel sharpness, **MiniFASNetV2** liveness/anti-spoofing, 5-point CUDA Umeyama alignment, **ArcFace (FP16 TensorRT)** embedding, and **FAISS** matching all run *on the edge node*. Only compact recognition metadata and golden-shot face snapshots are sent asynchronously over TCP (`:9000`) to the central **LCC Command Server** (`:8000`)—with automatic **SQLite WAL offline spillover & auto-drain** so zero events are lost even during network disconnects.
* **🧠 Verified RL Speed & Accuracy (`~3 µs/face`):** Our zero-dependency C++17 **Adaptive 2-Shot Masked-PPO** policy ([`deepstream-rl-frame-selector`](https://github.com/daily-daweed/deepstream-rl-frame-selector)) evaluates temporal track quality in **`~3 µs` per face on CPU**, lifting `720p stride-2` recognition accuracy from **`33.24%`** (Frame-0) and **`40.21%`** (C++ Heuristic) to **`67.56%`** with **`0.0%` Unknown FAR** across `933` multi-camera test tracks while averaging just **`1.51` ArcFace GPU inferences per track**.
* **🧱 Modern High-Performance Stack:** Pure **C++17 + CUDA + TensorRT FP16 + DeepStream + Redis Binary IPC (`52B` header) + `/dev/shm` Zero-Copy RAM buffers** on the edge, paired with **Async FastAPI + WebSockets + SQLite WAL + FAISS Clustering** on the central server—orchestrated via **Git Submodules** and **Docker Compose** profiles.

### Stack & Benchmark Snapshot

| Layer | Core Technology | Key Performance / Design Metric |
| :--- | :--- | :--- |
| **Video Decode & Tracking** | DeepStream `NVDEC` + `NvStreamMux` + `NvSORT` | Multi-stream `4 × 720p` default (`MAX_CAMS=16`), `stride=2` |
| **RL Shot Selector** | Custom C++17 `Masked-PPO` + `SimilarityRegressor` | **`~3 µs/face`** CPU decision · **`67.56%`** acc · **`0.0%`** FAR (`933` tracks) |
| **Liveness & Alignment** | Custom CUDA Kernels + `MiniFASNetV2` + `ArcFace FP16` | Zero-copy GPU `RGBA` Sobel + 5-pt Umeyama `112×112` · **`1.51` shots/track** |
| **IPC & Fault Tolerance** | Binary Redis (`52B` header) + `/dev/shm` + SQLite WAL Gateway | Zero SSD wear online · `25`-event batch auto-drain on reconnect |
| **Central Command (LCC)** | FastAPI + WebSockets + SQLAlchemy Async + FAISS + Chart.js | Live alerts (`:8000`), JWT RBAC, unknown clustering & Excel export |

---

## Modular Repositories (Git Submodules)

| Submodule Path | Upstream Repository | Role |
| :--- | :--- | :--- |
| `modules/deepstream-rl-frame-selector` | [**daily-daweed/deepstream-rl-frame-selector**](https://github.com/daily-daweed/deepstream-rl-frame-selector) | Masked-PPO 2-Shot RL trainer, SimilarityRegressor & C++17 policy export (`~3 µs/face`) |
| `modules/jetson-deepstream-face-pipeline` | [**daily-daweed/jetson-deepstream-face-pipeline**](https://github.com/daily-daweed/jetson-deepstream-face-pipeline) | Production C++17 / DeepStream / CUDA / TensorRT / MiniFASNet / FAISS / Gateway stack |
| `modules/jetson-face-lcc-server` | [**daily-daweed/jetson-face-lcc-server**](https://github.com/daily-daweed/jetson-face-lcc-server) | FastAPI + WebSockets + SQLite WAL Command Dashboard, clustering & reporting |
| `modules/virtual-rtsp-cameras` | [**daily-daweed/virtual-rtsp-cameras**](https://github.com/daily-daweed/virtual-rtsp-cameras) | MediaMTX + FFmpeg NVDEC-safe multi-camera RTSP stream simulator |

---

## Full-Stack Architecture

```mermaid
flowchart LR
    VC["virtual-cameras (MediaMTX + FFmpeg :8554)"] -->|"4x 720p RTSP"| DS["deepstream-edge (RetinaFace + NvSORT + CUDA + MiniFASNet + ArcFace)"]
    RL["RL 2-Shot Policy C++17 Header"] -->|"Optimal Stopping (~3 us/face)"| DS
    DS <-->|"Redis Binary IPC + /dev/shm"| REC["service_recognizer.py (FAISS) + service_gateway.py"]
    REC -->|"TCP JSON Events + Snapshots (:9000)"| LCC["lcc-server (FastAPI + SQLite WAL + WebSockets :8000)"]
    DS -.->|"Live MJPEG Preview + jtop Telemetry"| HUD["Web HUD (:8080)"]
```

---

## Docker Quickstart

### Step 1 — Install Docker (and NVIDIA Container Toolkit for GPU Mode)
1. **Install Docker Engine & Compose v2** on Ubuntu/Debian:
   ```bash
   curl -fsSL https://get.docker.com | sh
   sudo usermod -aG docker "$USER" && newgrp docker
   docker --version && docker compose version
   ```
2. *(Optional — only needed for GPU profiles `--profile x86` or `--profile jetson`)* **Install NVIDIA Container Toolkit:**
   ```bash
   sudo apt-get update && sudo apt-get install -y nvidia-container-toolkit
   sudo nvidia-ctk runtime configure --runtime=docker
   sudo systemctl restart docker
   ```
   *(On NVIDIA Jetson with JetPack 6, the `nvidia` Docker runtime comes preinstalled.)*

---

### Step 2 — Clone Recursively & Prepare Data Folders
```bash
git clone --recursive https://github.com/daily-daweed/jetson-face-surveillance-suite.git
cd jetson-face-surveillance-suite
cp .env.example .env
mkdir -p data/videos data/models data/gallery data/lcc_storage data/edge_storage
```

> **Tip:** To pull future updates across every submodule at once, run:
> `git submodule update --remote --merge`

---

### Step 3 — Place Your Videos, Models & Gallery *(or Use Built-in Demo Clips)*
| Folder | What Goes Inside | Required For |
| :--- | :--- | :--- |
| `./data/videos/` | Your custom `.mp4` / `.mkv` camera test clips *(optional in Demo mode — if left empty, the stack automatically streams the **3 lightweight RetinaFace + RL annotated clips** in [`assets/demo_videos/`](assets/demo_videos/))* | `demo`, `x86`, `jetson` |
| `./data/models/` | TensorRT engines built for your GPU: `retinaface_r34_720p.engine`, `r18_glint360k.engine`, and `antispoof/MiniFASNetV2.engine` | `x86`, `jetson` only |
| `./data/gallery/` | Subject folders `<PersonID>/*.jpg` used to build the FAISS vector gallery | `x86`, `jetson` (optional) |

---

### Step 4 — Launch Your Stack

#### Option A: CPU-Only Quick Demo *(3 Live Annotated Videos Included!)*
Works on **any Linux/macOS/Windows laptop with zero GPU setup**. Automatically serves **3 live annotated camera streams** (`cam_0`, `cam_1`, `cam_2`) inside the LCC Dashboard player (`:8080` MJPEG + `:8554` RTSP) alongside matching real-frame detection events:
```bash
docker compose --profile demo up --build
```
* Open Dashboard: **`http://127.0.0.1:8000`** *(Dev login: `admin` / `admin123`)*
* Swagger API Docs: **`http://127.0.0.1:8000/docs`**
* Direct Live MJPEG Stream Preview: **`http://127.0.0.1:8080/stream?cam=cam_0`**

---

#### Option B: Full GPU Stack (`x86_64` Workstation)
Ensure NVIDIA Container Toolkit is configured (Step 1) and `./data/models/` contains your `.engine` files (Step 3), then launch *(note: stop any local system `redis-server` on `:6379` first)*:
```bash
docker compose --profile x86 up --build
```
* Edge Live HUD & Telemetry: **`http://127.0.0.1:8080`**
* Central LCC Dashboard: **`http://127.0.0.1:8000`**

---

#### Option C: NVIDIA Jetson Orin / Xavier (L4T)
Ensure `./data/models/` contains TensorRT `.engine` files compiled on your Jetson (`JetPack` / `aarch64`), then launch:
```bash
docker compose --profile jetson up --build
```

### Camera Sources: Real CCTV/IP or Virtual RTSP
The DeepStream edge pipeline supports **both real IP/CCTV RTSP cameras and the bundled `virtual-rtsp-cameras` simulator** seamlessly:
* **Simulated Virtual Cameras (Default):** Leave `CAMERA_URLS` blank in `.env` — the stack streams video files placed in `./data/videos/` over `rtsp://127.0.0.1:8554/camera1..camera4` automatically.
* **Real Physical IP / CCTV Cameras:** Set space-separated RTSP URLs directly in `.env`:
  ```env
  CAMERA_URLS="rtsp://admin:password@192.168.1.50:554/Streaming/Channels/101 rtsp://admin:password@192.168.1.51:554/Streaming/Channels/101"
  ```
  Or pass camera URIs / a `.txt` camera list file on the CLI (`./main_v4 rtsp://...` or `docker compose run --rm deepstream-x86 rtsp://...`).

---

## Dashboard Preview

All central management UI screens (Live Dashboard, Edge Fleet Topology, Personnel & Watchlist Registry, FAISS Unknown Clustering, and Excel Reporting) live in [**`jetson-face-lcc-server`**](https://github.com/daily-daweed/jetson-face-lcc-server) (including a [2×2 live showcase](https://github.com/daily-daweed/jetson-face-lcc-server/blob/main/assets/dashboard_showcase.png) and [`tools/make_showcase.py`](https://github.com/daily-daweed/jetson-face-lcc-server/blob/main/tools/make_showcase.py)).

---

## 🚧 Roadmap & Incomplete Engineering Work (Help Wanted)

While the end-to-end vision pipeline, RL Golden-Shot selector, virtual RTSP harness, Docker orchestration, and LCC web dashboard are functional, **several production-grade transport and serialization layers are still incomplete** and have not yet been finalized for full field deployment:

* **📦 Compact Metadata Encoding / Serialization:** Replacing verbose plain JSON + Base64 packets between the edge gateway and LCC server with efficient structured binary/Protobuf schemas.
* **🗜️ Frame & Payload Compression:** Optimizing image/snapshot compression, batching, and adaptive quality/bandwidth throttling over constrained or cellular edge-to-server links.
* **🔐 Server ↔ Pipeline Communication Protocols:** Completing bi-directional protocol hardening (TLS / mTLS transport encryption, authenticated node handshakes, explicit delivery ACKs, backpressure, and versioned control commands).

**Contributions in these areas are very welcome!** If you would like to help finish these modules and make the whole stack production-complete, I would genuinely appreciate your PRs and collaboration.

---

## 🤝 Contributions, Issues & Feedback

If you encounter any issues with Docker setup, DeepStream base images, CUDA compilation, or have suggestions and ideas to make this entire suite even stronger, **I would truly appreciate your feedback and contributions—let's build and improve this together!**

* Open an [Issue](https://github.com/daily-daweed/jetson-face-surveillance-suite/issues) or submit a **Pull Request** here or in any of the module repositories above.

---

## License

Released under the [MIT License](LICENSE).
