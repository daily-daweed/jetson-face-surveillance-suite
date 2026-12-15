<div dir="rtl" align="right">

<div align="center">

# 🚀 پکیج یکپارچه و داکرایزشده تحلیل چهره روی لبه (`jetson-face-surveillance-suite`)

**اجرای کامل پایپ‌لاین چنددوربینه DeepStream + انتخاب شات با RL + داشبورد مرکزی FastAPI + دوربین‌های مجازی با یک دستور Docker Compose**

[![Language: English](https://img.shields.io/badge/Docs-English-blue.svg)](README.md)
[![Language: Persian](https://img.shields.io/badge/Docs-%D9%81%D8%A7%D8%B1%D8%B3%DB%8C-green.svg)](README.fa.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Docker Compose](https://img.shields.io/badge/Docker-Compose%20Ready-2496ED.svg?logo=docker&logoColor=white)](#راه‌اندازی-سریع-با-داکر)
[![NVIDIA DeepStream](https://img.shields.io/badge/NVIDIA-DeepStream%20%2B%20TensorRT-76B900.svg)](#معماری-یکپارچه-کل-سیستم)

<br />

<img src="assets/demo.gif" alt="دموی زنده تشخیص چهره، ردیابی و انتخاب شات ۲-شاته RL" width="760" />

*دموی اجرای واقعی مدل‌ها روی ویدیوی حرکت سوژه: تشخیص **RetinaFace** (با ۵ لندمارک)، ردیابی، تخمین کیفیت لحظه‌ای (`SimilarityRegressor`) و تصمیم‌گیری **Masked-PPO ۲-شاته** (`TRACKING (WAIT)` ← `SHOT 1` ← `2-SHOT FUSED -> SENT`).*

</div>

---

## فهرست مطالب
- [چرا این ریپوی جامع ساخته شده است؟](#چرا-این-ریپوی-جامع-ساخته-شده-است)
- [ریپازیتوری‌های ماژولار (Git Submodules)](#ریپازیتوری‌های-ماژولار-git-submodules)
- [معماری یکپارچه کل سیستم](#معماری-یکپارچه-کل-سیستم)
- [راه‌اندازی سریع با داکر](#راه‌اندازی-سریع-با-داکر)
  - [حالت اول: دموی سبک بدون GPU (فقط CPU)](#حالت-اول-دموی-سبک-بدون-gpu)
  - [حالت دوم: اجرای کامل با GPU روی سیستم x86_64](#حالت-دوم-اجرای-کامل-با-gpu-روی-سیستم-x86_64)
  - [حالت سوم: اجرای کامل روی NVIDIA Jetson Orin / Xavier](#حالت-سوم-اجرای-کامل-روی-nvidia-jetson)
- [بخش داشبورد مدیریت مرکزی](#بخش-داشبورد-مدیریت-مرکزی)
- [گزارش مشکل، پیشنهاد و مشارکت](#-گزارش-مشکل-پیشنهاد-و-مشارکت)
- [لایسنس](#لایسنس)

---

## چرا این ریپوی جامع ساخته شده است؟

به‌جای کپی کردن و تکرار کدهای ۴ ماژول پروژه در یک جای جدید، ریپوی **`jetson-face-surveillance-suite`** تمام ۴ ریپازیتوری مستقل را از طریق **Git Submodules** و پروفایل‌های **Docker Compose** به هم وصل می‌کند تا هر کسی بتواند تنها با کلون کردن این ریپو و زدن یک دستور `docker compose up` کل سامانه را بالا بیاورد و تست کند.

---

## ریپازیتوری‌های ماژولار (Git Submodules)

| مسیر ساب‌ماژول | ریپازیتوری اصلی | نقش در پلتفرم |
| :--- | :--- | :--- |
| `modules/deepstream-rl-frame-selector` | [**daily-daweed/deepstream-rl-frame-selector**](https://github.com/daily-daweed/deepstream-rl-frame-selector) | آموزش عامل Masked-PPO، رگرسور کیفیت و اکسپورت هدر C++17 (`~3 µs/face`) |
| `modules/jetson-deepstream-face-pipeline` | [**daily-daweed/jetson-deepstream-face-pipeline**](https://github.com/daily-daweed/jetson-deepstream-face-pipeline) | پایپ‌لاین بلادرنگ C++17 / DeepStream / CUDA / TensorRT / Anti-Spoof / FAISS |
| `modules/jetson-face-lcc-server` | [**daily-daweed/jetson-face-lcc-server**](https://github.com/daily-daweed/jetson-face-lcc-server) | وب‌داشبورد و بک‌اند FastAPI + WebSockets + SQLite WAL و خوشه‌بندی |
| `modules/virtual-rtsp-cameras` | [**daily-daweed/virtual-rtsp-cameras**](https://github.com/daily-daweed/virtual-rtsp-cameras) | شبیه‌ساز دوربین‌های مجازی RTSP با MediaMTX و FFmpeg سازگار با NVDEC |

---

## معماری یکپارچه کل سیستم

```mermaid
flowchart LR
    VC["virtual-cameras (MediaMTX + FFmpeg :8554)"] -->|"4x 720p RTSP"| DS["deepstream-edge (RetinaFace + NvSORT + CUDA + MiniFASNet + ArcFace)"]
    RL["RL 2-Shot Policy C++17 Header"] -->|"Optimal Stopping (~3 us/face)"| DS
    DS <-->|"Redis Binary IPC + /dev/shm"| REC["service_recognizer.py (FAISS) + service_gateway.py"]
    REC -->|"TCP JSON Events + Snapshots (:9000)"| LCC["lcc-server (FastAPI + SQLite WAL + WebSockets :8000)"]
    DS -.->|"Live MJPEG Preview + jtop Telemetry"| HUD["Web HUD (:5000)"]
```

---

## راه‌اندازی سریع با داکر

### ۱. کلون کامل همراه با هر ۴ ساب‌ماژول
```bash
git clone --recursive https://github.com/daily-daweed/jetson-face-surveillance-suite.git
cd jetson-face-surveillance-suite
cp .env.example .env
mkdir -p data/videos data/models data/gallery data/lcc_storage data/edge_storage
```

> **نکته:** برای دریافت آپدیت‌های بعدی کل زیرمجموعه به‌صورت یکجا:
> `git submodule update --remote --merge`

---

### حالت اول: دموی سبک بدون GPU
برای تست **دوربین‌های مجازی RTSP**، **Redis**، **داشبورد مرکزی LCC (`:8000`)** و **شبیه‌ساز ترافیک زنده** روی هر سیستم معمولی بدون نیاز به کارت گرافیک انویدیا:
```bash
docker compose --profile demo up --build
```
* **ورود به وب‌داشبورد:** `http://127.0.0.1:8000` *(کاربر تست: `admin` / `admin123`)*
* **مستندات Swagger API:** `http://127.0.0.1:8000/docs`

---

### حالت دوم: اجرای کامل با GPU روی سیستم `x86_64`
نیازمند **NVIDIA Container Toolkit** و قرار دادن فایل‌های موتور TensorRT (`retinaface_r34_720p.engine`، `r18_glint360k.engine`، `antispoof/MiniFASNetV2.engine`) داخل `./data/models/` و ویدیوهای تست داخل `./data/videos/`:
```bash
docker compose --profile x86 up --build
```
* **پنل مانیتورینگ زنده و تله‌متری لبه:** `http://127.0.0.1:5000`
* **داشبورد مدیریت مرکزی LCC:** `http://127.0.0.1:8000`

---

### حالت سوم: اجرای کامل روی NVIDIA Jetson
پس از قرار دادن انجین‌های کامپایل‌شده روی جتسون (`aarch64` / JetPack) داخل `./data/models/`:
```bash
docker compose --profile jetson up --build
```

---

## بخش داشبورد مدیریت مرکزی

تمامی صفحات داشبورد (مانیتورینگ لحظه‌ای، نقشه توپولوژی ناوگان، مدیریت پرسنل، خوشه‌بندی افراد ناشناس و گزارش اکسل) در ریپوی [**`jetson-face-lcc-server`**](https://github.com/daily-daweed/jetson-face-lcc-server) پیاده‌سازی شده‌اند (همچنین اسکریپت [`tools/make_showcase.py`](https://github.com/daily-daweed/jetson-face-lcc-server/blob/main/tools/make_showcase.py) برای ترکیب اسکرین‌شات بخش‌های مختلف در یک تصویر ۲×۲ آماده است).

---

## 🤝 گزارش مشکل، پیشنهاد و مشارکت

اگر هنگام بیلد کانتینرها، اجرای DeepStream در داکر یا تنظیم ساب‌ماژول‌ها به مشکلی برخوردید، یا پیشنهاد و ایده‌ای برای بهبود این پروژه دارید، **خیلی خوشحال و ممنون می‌شوم مشارکت کنید تا این سیستم را با هم بهتر و کامل‌تر کنیم!**

* لطفاً یک [Issue](https://github.com/daily-daweed/jetson-face-surveillance-suite/issues) باز کنید یا **Pull Request** بفرستید.

---

## لایسنس

منتشرشده تحت [لایسنس MIT](LICENSE).

</div>
