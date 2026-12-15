#!/bin/bash
set -e

cd /app

DS_DIR=$(ls -d /opt/nvidia/deepstream/deepstream* 2>/dev/null | sort -V | tail -n 1 || true)
if [ -n "$DS_DIR" ]; then
    export GST_PLUGIN_PATH="${DS_DIR}/lib/gst-plugins:${GST_PLUGIN_PATH}"
    export LD_LIBRARY_PATH="${DS_DIR}/lib:/usr/local/cuda/lib64:${LD_LIBRARY_PATH}"
fi

# Launch Python biometric, gateway, and telemetry microservices
python3 -u service_recognizer.py &
python3 -u service_gateway.py &
python3 -u live_pipeline_streamer.py --port 5000 &

if [ "$#" -gt 0 ]; then
    exec ./main_v4 --engine "${ARCFACE_ENGINE:-r18_glint360k.engine}" "$@"
elif [ -n "${CAMERA_URLS:-}" ]; then
    # shellcheck disable=SC2086
    exec ./main_v4 --engine "${ARCFACE_ENGINE:-r18_glint360k.engine}" $CAMERA_URLS
else
    exec ./main_v4 --engine "${ARCFACE_ENGINE:-r18_glint360k.engine}"
fi
