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
  - [ورودی دوربین‌ها: دوربین واقعی CCTV یا دوربین مجازی RTSP](#ورودی-دوربینها-دوربین-واقعی-cctv-یا-دوربین-مجازی-rtsp)
- [بخش داشبورد مدیریت مرکزی](#بخش-داشبورد-مدیریت-مرکزی)
- [🚧 بخش‌های ناتمام و دعوت به همکاری برای تکمیل پروژه](#-بخشهای-ناتمام-و-دعوت-به-همکاری-برای-تکمیل-پروژه)
- [گزارش مشکل، پیشنهاد و مشارکت](#-گزارش-مشکل-پیشنهاد-و-مشارکت)
- [لایسنس](#لایسنس)

---

## چرا این ریپوی جامع ساخته شده است؟

در سامانه‌های نظارت تصویری سنتی، انتقال ویدیوی خام چند دوربین به سرور مرکزی باعث **اشباع پهنای باند شبکه، افت فریم، تأخیر بالا و قطعی کامل هنگام اختلال لینک یا LoS (Loss of Signal)** می‌شود. پلتفرم **`jetson-face-surveillance-suite`** این مشکل را با معماری **پردازش موازی چنددوربینه روی لبه (Edge AI)** ویژه بردهای **NVIDIA Jetson (Orin / Xavier)** و سیستم‌های TensorRT حل کرده است:

* **⚡ پردازش موازی و چندجریانی روی لبه (`4` تا `16` دوربین همزمان):** دیکود سخت‌افزاری `NVDEC`، دسته‌بندی فریم‌ها با `NvStreamMux` (`4 × 1280×720` یا `1080p`)، تشخیص چهره **RetinaFace-R34 (`FP16`)** و ردیابی سخت‌افزاری **NvSORT** به‌صورت کاملاً موازی در C++17 روی GPU لبه اجرا می‌شوند.
* **🎯 ارسال متادیتا به‌جای ویدیوی خام (حل مشکل پهنای باند و LoS):** تمام مراحل تحلیل تصویر، سنجش زنده بودن چهره (**MiniFASNetV2**)، تراز هندسی روی **CUDA**، استخراج بردار **ArcFace TensorRT** و تطابق **FAISS** داخل همان نود لبه انجام می‌شود. روی شبکه تنها **متادیتای سبک رویداد + اسنپ‌شات شات طلایی** به سرور مرکزی مدیریت (**LCC Server**) ارسال می‌گردد و هنگام قطعی اینترنت یا شبکه، درگاه هوشمند با **SQLite WAL** رویدادها را ذخیره و پس از وصل مجدد به‌صورت خودکار تخلیه می‌کند.
* **🧠 سرعت و دقت اثبات‌شده انتخاب شات با RL (`~3 µs/face`):** سیاست **Masked-PPO ۲-شاته** بدون وابستگی خارجی در C++17 تنها در **~۳ میکروثانیه به ازای هر چهره روی CPU** تصمیم می‌گیرد چه زمانی بهترین فریم گرفته شود؛ نتیجه روی **`933` ترک واقعی (`720p`, `stride=2`)**: جهش دقت از **`33.24%`** (فریم اول) و **`40.21%`** (هیوریستیک C++) به **`67.56%`** با **`0.0%` خطای مثبت کاذب (FAR)** روی افراد ناشناس و میانگین تنها **`1.51` بار اجرای ArcFace** به ازای هر فرد!
* **🧱 پشته فناوری مدرن و به‌روز:** ترکیب **C++17 + CUDA + TensorRT FP16 + DeepStream + Redis باینری (`52B`) + رم‌دیسک `/dev/shm` (Zero-Copy)** در سمت لبه همراه با **FastAPI ناهمگام + WebSockets + SQLite WAL + خوشه‌بندی FAISS** در سرور مرکزی — متصل‌شده با **Git Submodules** و پروفایل‌های **Docker Compose**.

### خلاصه پشته فنی و آمار کلیدی سیستم

| لایه سیستم | فناوری و کتابخانه‌های کلیدی | شاخص سرعت / مهندسی ثبت‌شده |
| :--- | :--- | :--- |
| **دیکود و ردیابی چنددوربینه** | DeepStream `NVDEC` + `NvStreamMux` + `NvSORT` | پردازش همزمان `4 × 720p` پیش‌فرض (تا `MAX_CAMS=16`), `stride=2` |
| **انتخاب شات هوشمند RL** | هدر C++17 `Masked-PPO` + `SimilarityRegressor` | تصمیم‌گیری **`~3 µs/face`** · دقت **`67.56%`** · **`0.0%`** FAR (`933` ترک) |
| **ضدجعل و تراز CUDA** | کرنل‌های اختصاصی CUDA + `MiniFASNetV2` + `ArcFace FP16` | محاسبه Sobel روی GPU + تراز ۵ نقطه‌ای `112×112` · میانگین **`1.51`** شات |
| **ارتباط داخلی و بافر قطعی** | Redis باینری (`52B`) + `/dev/shm` + درگاه `SQLite WAL` | بدون درگیری دیسک در حالت آنلاین · تخلیه خودکار بسته‌های `25` تایی پس از وصل |
| **سرور مدیریت مرکزی (LCC)** | FastAPI + WebSockets + SQLAlchemy Async + FAISS + Chart.js | داشبورد لحظه‌ای (`:8000`)، RBAC با JWT، خوشه‌بندی ناشناس و گزارش Excel |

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
    DS -.->|"Live MJPEG Preview + jtop Telemetry"| HUD["Web HUD (:8080)"]
```

---

## راه‌اندازی سریع با داکر

### گام ۱ — نصب Docker (و NVIDIA Container Toolkit برای حالت GPU)
1. **نصب Docker Engine و Compose v2** روی اوبونتو/دبیان:
   ```bash
   curl -fsSL https://get.docker.com | sh
   sudo usermod -aG docker "$USER" && newgrp docker
   docker --version && docker compose version
   ```
2. *(اختیاری — فقط برای اجرای پروفایل‌های GPU یعنی `--profile x86` و `--profile jetson`)* **نصب NVIDIA Container Toolkit:**
   ```bash
   sudo apt-get update && sudo apt-get install -y nvidia-container-toolkit
   sudo nvidia-ctk runtime configure --runtime=docker
   sudo systemctl restart docker
   ```
   *(روی NVIDIA Jetson دارای JetPack 6 رانتایم `nvidia` به‌صورت پیش‌فرض نصب است.)*

---

### گام ۲ — کلون کامل و ساخت پوشه‌های داده
```bash
git clone --recursive https://github.com/daily-daweed/jetson-face-surveillance-suite.git
cd jetson-face-surveillance-suite
cp .env.example .env
mkdir -p data/videos data/models data/gallery data/lcc_storage data/edge_storage
```

> **نکته:** برای دریافت آپدیت‌های بعدی کل زیرمجموعه به‌صورت یکجا:
> `git submodule update --remote --merge`

---

### گام ۳ — قرار دادن ویدیوها، مدل‌ها و گالری *(یا استفاده از ۳ ویدیوی دمو آماده)*
| پوشه | چه چیزی داخلش قرار می‌گیرد؟ | مورد نیاز برای |
| :--- | :--- | :--- |
| `./data/videos/` | ویدیوهای `.mp4` / `.mkv` دلخواه شما برای تست دوربین *(در حالت دمو اختیاری است؛ اگر خالی باشد، **۳ کلیپ سبک آماده با خروجی واقعی RetinaFace + RL** در [`assets/demo_videos/`](assets/demo_videos/) به‌طور خودکار پخش می‌شوند)* | `demo`, `x86`, `jetson` |
| `./data/models/` | فایل‌های موتور TensorRT ساخته‌شده برای GPU شما: `retinaface_r34_720p.engine`، `r18_glint360k.engine` و `antispoof/MiniFASNetV2.engine` | فقط `x86` و `jetson` |
| `./data/gallery/` | پوشه عکس افراد `<PersonID>/*.jpg` برای ساخت دیتابیس برداری FAISS | `x86` و `jetson` (اختیاری) |

---

### گام ۴ — اجرای پلتفرم

#### حالت اول: دموی سبک بدون GPU *(همراه با ۳ ویدیوی زنده آماده داخل داشبورد!)*
روی **هر لپ‌تاپ/سیستم معمولی بدون کارت گرافیک** اجرا می‌شود. به‌صورت خودکار **۳ استریم زنده دوربین با باکس‌های واقعی تشخیص چهره و RL** را وسط پلیر داشبورد (`:8080` MJPEG + `:8554` RTSP) پخش می‌کند و هم‌زمان رویدادها را به سرور می‌فرستد:
```bash
docker compose --profile demo up --build
```
* **ورود به وب‌داشبورد:** `http://127.0.0.1:8000` *(کاربر تست: `admin` / `admin123`)*
* **مستندات Swagger API:** `http://127.0.0.1:8000/docs`
* **لینک مستقیم استریم زنده دمو:** `http://127.0.0.1:8080/stream?cam=cam_0`

---

#### حالت دوم: اجرای کامل با GPU روی سیستم `x86_64`
پس از نصب NVIDIA Container Toolkit (گام ۱) و قرار دادن فایل‌های `.engine` در `./data/models/` (گام ۳) اجرا کنید *(توجه: اگر `redis-server` سیستم روی پورت `6379` فعال است، قبلش متوقفش کنید)*:
```bash
docker compose --profile x86 up --build
```
* **پنل مانیتورینگ زنده و تله‌متری لبه:** `http://127.0.0.1:8080`
* **داشبورد مدیریت مرکزی LCC:** `http://127.0.0.1:8000`

---

#### حالت سوم: اجرای کامل روی NVIDIA Jetson
پس از قرار دادن انجین‌های کامپایل‌شده روی جتسون (`aarch64` / JetPack) داخل `./data/models/`:
```bash
docker compose --profile jetson up --build
```

### ورودی دوربین‌ها: دوربین واقعی CCTV یا دوربین مجازی RTSP
پایپ‌لاین DeepStream به‌صورت انعطاف‌پذیر هم با **آدرس دوربین‌های واقعی IP / مدار بسته (RTSP)** و هم با **دوربین‌های مجازی شبیه‌سازی‌شده در `virtual-rtsp-cameras`** کار می‌کند:
* **استفاده از دوربین‌های مجازی (پیش‌فرض):** کافی است متغیر `CAMERA_URLS` در فایل `.env` خالی بماند؛ سیستم به‌صورت خودکار ویدیوهای داخل `./data/videos/` را روی `rtsp://127.0.0.1:8554/camera1..camera4` استریم و پردازش می‌کند.
* **اتصال به دوربین‌های واقعی مدار بسته:** آدرس RTSP دوربین‌های واقعی خود را (با فاصله) در `.env` قرار دهید:
  ```env
  CAMERA_URLS="rtsp://admin:password@192.168.1.50:554/Streaming/Channels/101 rtsp://admin:password@192.168.1.51:554/Streaming/Channels/101"
  ```
  همچنین می‌توانید آدرس‌ها یا فایل `.txt` لیست دوربین‌ها را مستقیماً در خط فرمان بدهید (`./main_v4 rtsp://...`).

---

## بخش داشبورد مدیریت مرکزی

تمامی صفحات داشبورد (مانیتورینگ لحظه‌ای، نقشه توپولوژی ناوگان، مدیریت پرسنل، خوشه‌بندی افراد ناشناس و گزارش اکسل) در ریپوی [**`jetson-face-lcc-server`**](https://github.com/daily-daweed/jetson-face-lcc-server) پیاده‌سازی شده‌اند (همراه با [تصویر ترکیبی ۲×۲ داشبورد](https://github.com/daily-daweed/jetson-face-lcc-server/blob/main/assets/dashboard_showcase.png) و اسکریپت [`tools/make_showcase.py`](https://github.com/daily-daweed/jetson-face-lcc-server/blob/main/tools/make_showcase.py)).

---

## 🚧 بخش‌های ناتمام و دعوت به همکاری برای تکمیل پروژه

هرچند پایپ‌لاین بینایی ماشین، مدل RL انتخاب بهترین شات، شبیه‌ساز دوربین، داکرایز کل پروژه و داشبورد وب پیاده‌سازی شده‌اند، اما **برخی لایه‌های ارتباطی و بهینه‌سازی انتقال برای استفاده در مقیاس عملیاتی کامل هنوز انجام نشده‌اند**:

* **📦 کدگذاری و سریالایز بهینه متادیتا (Metadata Encoding):** جایگزینی پکت‌های متنی JSON + Base64 بین درگاه لبه و سرور مرکزی با فرمت‌های باینری فشرده و ساختاریافته (مثل Protobuf یا MessagePack).
* **🗜️ فشرده‌سازی فریم‌ها و پیلود شبکه (Compression):** فشرده‌سازی هوشمند تصاویر چهره/فریم و بهینه‌سازی پهنای باند برای لینک‌های ضعیف یا اینترنت موبایل.
* **🔐 پروتکل‌های امن و کامل ارتباطی بین سرور و پایپ‌لاین:** پیاده‌سازی کامل رمزنگاری ارتباطات (TLS / mTLS)، احراز هویت دوطرفه نودهای لبه، تاییدیه تحویل بسته (ACK) و کنترل جریان دستورات از سمت سرور به لبه.

**بسیار خوشحال می‌شوم اگر در تکمیل این بخش‌ها و آماده‌سازی کامل پروژه برای استفاده واقعی کنار هم همکاری کنیم و به من کمک کنید!**

---

## 🤝 گزارش مشکل، پیشنهاد و مشارکت

اگر هنگام بیلد کانتینرها، اجرای DeepStream در داکر یا تنظیم ساب‌ماژول‌ها به مشکلی برخوردید، یا پیشنهاد و ایده‌ای برای بهبود این پروژه دارید، **خیلی خوشحال و ممنون می‌شوم مشارکت کنید تا این سیستم را با هم بهتر و کامل‌تر کنیم!**

* لطفاً یک [Issue](https://github.com/daily-daweed/jetson-face-surveillance-suite/issues) باز کنید یا **Pull Request** بفرستید.

---

## لایسنس

منتشرشده تحت [لایسنس MIT](LICENSE).

</div>
