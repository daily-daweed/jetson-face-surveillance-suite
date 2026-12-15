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
- [Dashboard Preview](#dashboard-preview)
- [Contributions, Issues & Feedback](#-contributions-issues--feedback)
- [License](#license)

---

## Why This Umbrella Repository?

Instead of duplicating code across repositories, **`jetson-face-surveillance-suite`** orchestrates all **4 standalone modules** via **Git Submodules** and unified **Docker Compose** profiles—letting you clone the entire production surveillance stack cleanly and bring up every service with a single command.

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
    DS -.->|"Live MJPEG Preview + jtop Telemetry"| HUD["Web HUD (:5000)"]
```

---

## Docker Quickstart

### 1. Clone Recursively (Pulling All 4 Submodules)
```bash
git clone --recursive https://github.com/daily-daweed/jetson-face-surveillance-suite.git
cd jetson-face-surveillance-suite
cp .env.example .env
mkdir -p data/videos data/models data/gallery data/lcc_storage data/edge_storage
```

> **Tip:** To pull future updates across every submodule at once, run:
> `git submodule update --remote --merge`

---

### Option A: CPU-Only Quick Demo
Try the **Virtual RTSP Cameras**, **Redis**, **LCC Web Dashboard (`:8000`)**, and **Synthetic Traffic Simulator** on any Linux/macOS/Windows host **without needing a GPU**:
```bash
docker compose --profile demo up --build
```
* Open Dashboard: **`http://127.0.0.1:8000`** *(Dev login: `admin` / `admin123`)*
* Swagger API Docs: **`http://127.0.0.1:8000/docs`**

---

### Option B: Full GPU Stack (`x86_64` Workstation)
Requires **NVIDIA Container Toolkit** + DeepStream TensorRT engines (`retinaface_r34_720p.engine`, `r18_glint360k.engine`, `antispoof/MiniFASNetV2.engine`) placed inside `./data/models/`, plus sample `.mp4`/`.mkv` clips in `./data/videos/`:
```bash
docker compose --profile x86 up --build
```
* Edge Live HUD & Telemetry: **`http://127.0.0.1:5000`**
* Central LCC Dashboard: **`http://127.0.0.1:8000`**

---

### Option C: NVIDIA Jetson Orin / Xavier (L4T)
Ensure `./data/models/` contains TensorRT `.engine` files built on your Jetson (`JetPack` / `aarch64`), then launch:
```bash
docker compose --profile jetson up --build
```

---

## Dashboard Preview

All central management UI screens (Live Dashboard, Edge Fleet Topology, Personnel & Watchlist Registry, FAISS Unknown Clustering, and Excel Reporting) live in [**`jetson-face-lcc-server`**](https://github.com/daily-daweed/jetson-face-lcc-server) (which also includes [`tools/make_showcase.py`](https://github.com/daily-daweed/jetson-face-lcc-server/blob/main/tools/make_showcase.py) for generating a 2×2 composite showcase image from captured browser views).

---

## 🤝 Contributions, Issues & Feedback

If you encounter any issues with Docker setup, DeepStream base images, CUDA compilation, or have suggestions and ideas to make this entire suite even stronger, **I would truly appreciate your feedback and contributions—let's build and improve this together!**

* Open an [Issue](https://github.com/daily-daweed/jetson-face-surveillance-suite/issues) or submit a **Pull Request** here or in any of the module repositories above.

---

## License

Released under the [MIT License](LICENSE).
