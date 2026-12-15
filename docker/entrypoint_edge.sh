#!/bin/bash
set -e

cd /app

DS_DIR=$(ls -d /opt/nvidia/deepstream/deepstream* 2>/dev/null | sort -V | tail -n 1 || true)
if [ -n "$DS_DIR" ]; then
    export GST_PLUGIN_PATH="${DS_DIR}/lib/gst-plugins:${GST_PLUGIN_PATH}"
    export LD_LIBRARY_PATH="${DS_DIR}/lib:/usr/local/cuda/lib64:${LD_LIBRARY_PATH}"
fi

mkdir -p /app/models/detection /app/models/recognition /app/models/antispoof /app/galery_plus /app/storage
ln -sfn /app/galery_plus /app/galery 2>/dev/null || true

# 1. Seed lightweight ONNX models (Anti-Spoof) from /seed_models & auto-fetch heavy ONNX models if missing
if [ -d "/seed_models" ]; then
    for sub in detection recognition antispoof; do
        if [ -d "/seed_models/$sub" ]; then
            for f in /seed_models/$sub/*.onnx; do
                [ -e "$f" ] || continue
                base=$(basename "$f")
                if [ ! -e "/app/models/$sub/$base" ]; then
                    echo "📦 Staging ONNX model: $sub/$base"
                    cp -f "$f" "/app/models/$sub/$base"
                fi
            done
        fi
    done
fi

MODEL_RELEASE_BASE="${MODEL_RELEASE_BASE:-https://github.com/daily-daweed/jetson-face-surveillance-suite/releases/download/v1.0.0}"
if [ ! -f "/app/models/detection/retinaface_r34.onnx" ] && command -v curl >/dev/null 2>&1; then
    echo "⬇️  Downloading retinaface_r34.onnx into /app/models/detection/ ..."
    curl -fsSL -o /app/models/detection/retinaface_r34.onnx.tmp "${MODEL_RELEASE_BASE}/retinaface_r34.onnx" && \
        mv /app/models/detection/retinaface_r34.onnx.tmp /app/models/detection/retinaface_r34.onnx || \
        rm -f /app/models/detection/retinaface_r34.onnx.tmp
fi
if [ ! -f "/app/models/recognition/r18_glint360k.onnx" ] && command -v curl >/dev/null 2>&1; then
    echo "⬇️  Downloading r18_glint360k.onnx into /app/models/recognition/ ..."
    curl -fsSL -o /app/models/recognition/r18_glint360k.onnx.tmp "${MODEL_RELEASE_BASE}/r18_glint360k.onnx" && \
        mv /app/models/recognition/r18_glint360k.onnx.tmp /app/models/recognition/r18_glint360k.onnx || \
        rm -f /app/models/recognition/r18_glint360k.onnx.tmp
fi

# 2. Compile missing TensorRT FP16 .engine files specifically for the host NVIDIA GPU
TRTEXEC_BIN="/usr/src/tensorrt/bin/trtexec"
[ -x "$TRTEXEC_BIN" ] || TRTEXEC_BIN=$(which trtexec 2>/dev/null || true)

if [ -n "$TRTEXEC_BIN" ] && [ -x "$TRTEXEC_BIN" ]; then
    DET_ONNX="/app/models/detection/retinaface_r34.onnx"
    DET_ENG="/app/models/detection/retinaface_r34_720p.engine"
    if [ -f "$DET_ONNX" ] && [ ! -f "$DET_ENG" ]; then
        echo "⚙️  Building TensorRT FP16 engine for RetinaFace-R34 (720p, batch 1..4)..."
        "$TRTEXEC_BIN" --onnx="$DET_ONNX" --saveEngine="$DET_ENG" \
            --memPoolSize=workspace:2048 \
            --minShapes=input:1x3x720x1280 \
            --optShapes=input:4x3x720x1280 \
            --maxShapes=input:4x3x720x1280 \
            --fp16
    fi
    [ -f "$DET_ENG" ] && ln -sf "$DET_ENG" /app/retinaface_r34_720p.engine

    REC_ONNX="/app/models/recognition/r18_glint360k.onnx"
    REC_ENG="/app/models/recognition/r18_glint360k.engine"
    if [ -f "$REC_ONNX" ] && [ ! -f "$REC_ENG" ]; then
        echo "⚙️  Building TensorRT FP16 engine for ArcFace R18 (Glint360K)..."
        "$TRTEXEC_BIN" --onnx="$REC_ONNX" --saveEngine="$REC_ENG" \
            --memPoolSize=workspace:2048 \
            --minShapes=input.1:1x3x112x112 \
            --optShapes=input.1:1x3x112x112 \
            --maxShapes=input.1:4x3x112x112 \
            --fp16
    fi
    [ -f "$REC_ENG" ] && ln -sf "$REC_ENG" /app/r18_glint360k.engine

    AS_V2_ONNX="/app/models/antispoof/MiniFASNetV2.onnx"
    AS_V2_ENG="/app/models/antispoof/MiniFASNetV2.engine"
    if [ -f "$AS_V2_ONNX" ] && [ ! -f "$AS_V2_ENG" ]; then
        echo "⚙️  Building TensorRT FP16 engine for MiniFASNetV2 Anti-Spoof..."
        "$TRTEXEC_BIN" --onnx="$AS_V2_ONNX" --saveEngine="$AS_V2_ENG" --fp16
    fi

    AS_V1_ONNX="/app/models/antispoof/MiniFASNetV1SE.onnx"
    AS_V1_ENG="/app/models/antispoof/MiniFASNetV1SE.engine"
    if [ -f "$AS_V1_ONNX" ] && [ ! -f "$AS_V1_ENG" ]; then
        echo "⚙️  Building TensorRT FP16 engine for MiniFASNetV1SE Anti-Spoof..."
        "$TRTEXEC_BIN" --onnx="$AS_V1_ONNX" --saveEngine="$AS_V1_ENG" --fp16
    fi
else
    echo "⚠️  trtexec not found; assuming pre-built .engine files exist in /app/models."
fi

# 3. Seed demo gallery portraits if gallery is empty and build FAISS index
if [ -d "/demo_gallery" ] && [ -z "$(find /app/galery_plus -mindepth 1 -maxdepth 1 -type d 2>/dev/null)" ]; then
    echo "👤 Seeding built-in demo gallery (STF-101 & VIP-201)..."
    mkdir -p /app/galery_plus/STF-101 /app/galery_plus/VIP-201
    [ -f "/demo_gallery/STF-101.jpg" ] && cp -f /demo_gallery/STF-101.jpg /app/galery_plus/STF-101/profile.jpg
    [ -f "/demo_gallery/STF-101_corridor.jpg" ] && cp -f /demo_gallery/STF-101_corridor.jpg /app/galery_plus/STF-101/corridor.jpg
    [ -f "/demo_gallery/VIP-201.jpg" ] && cp -f /demo_gallery/VIP-201.jpg /app/galery_plus/VIP-201/profile.jpg
fi

if [ ! -f "/app/face_index.bin" ] && [ -n "$(find /app/galery_plus -mindepth 1 -maxdepth 1 -type d 2>/dev/null)" ]; then
    echo "🧠 Building FAISS vector gallery index (RetinaFace + ArcFace)..."
    python3 build_gallery_v4_optimized.py \
        --config config.json \
        --gallery /app/galery_plus \
        --index /app/face_index.bin \
        --meta /app/face_meta.json \
        --retinaface-model /app/models/detection/retinaface_r34.onnx \
        --arcface-model /app/models/recognition/r18_glint360k.onnx || true
fi

# 4. Wait briefly for local virtual RTSP server when CAMERA_URLS is empty
if [ -z "${CAMERA_URLS:-}" ] && [ "$#" -eq 0 ]; then
    echo "⏳ Waiting for virtual RTSP cameras on 127.0.0.1:${RTSP_PORT:-8554}..."
    for _ in $(seq 1 30); do
        if python3 -c "import socket; s=socket.create_connection(('127.0.0.1', int('${RTSP_PORT:-8554}')), timeout=1); s.close()" 2>/dev/null; then
            sleep 2
            break
        fi
        sleep 1
    done

    CAM_COUNT=0
    if ls /custom_videos/*.mp4 /custom_videos/*.mkv /custom_videos/*.avi /custom_videos/*.mov /custom_videos/*.ts /custom_videos/*.m4v >/dev/null 2>&1; then
        CAM_COUNT=$(ls -1 /custom_videos/*.mp4 /custom_videos/*.mkv /custom_videos/*.avi /custom_videos/*.mov /custom_videos/*.ts /custom_videos/*.m4v 2>/dev/null | head -n "${MAX_CAMERAS:-4}" | wc -l)
    elif ls /demo_videos/*.mp4 /demo_videos/*.mkv >/dev/null 2>&1; then
        CAM_COUNT=$(ls -1 /demo_videos/*.mp4 /demo_videos/*.mkv 2>/dev/null | head -n "${MAX_CAMERAS:-4}" | wc -l)
    fi
    [ "$CAM_COUNT" -lt 1 ] && CAM_COUNT=3

    CAMERA_URLS=""
    for i in $(seq 1 "$CAM_COUNT"); do
        CAMERA_URLS="${CAMERA_URLS} rtsp://127.0.0.1:${RTSP_PORT:-8554}/camera${i}"
    done
    echo "🎥 Auto-selected RTSP sources: $CAMERA_URLS"
fi

# 5. Launch Python biometric, gateway (:5000), and live preview HUD (:8080)
python3 -u service_recognizer.py &
python3 -u service_gateway.py &
python3 -u live_pipeline_streamer.py --port 8080 &

if [ "$#" -gt 0 ]; then
    exec ./main_v4 --engine "${ARCFACE_ENGINE:-r18_glint360k.engine}" "$@"
else
    # shellcheck disable=SC2086
    exec ./main_v4 --engine "${ARCFACE_ENGINE:-r18_glint360k.engine}" $CAMERA_URLS
fi
