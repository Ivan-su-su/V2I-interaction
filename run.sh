#!/usr/bin/env bash
sudo nvpmodel -m 0
sudo jetson_clocks

export LD_PRELOAD=/lib/aarch64-linux-gnu/libffi.so.7
export PYTHONPATH=/usr/lib/python3.8/dist-packages:/home/nebula/WuXi/Code:$PYTHONPATH
export PYTHONNOUSERSITE=1

if [[ "${1:-}" == "online" ]]; then
  # python Connect2RSU.py &
  # RSU_PID=$!
  # trap 'kill "$RSU_PID" 2>/dev/null || true' EXIT INT TERM

  python -m roadside_risk.main \
    --mode online \
    --config configs/wuxi_online.yaml
elif [[ "${1:-}" == "image_only" ]]; then
  python -m roadside_risk.main \
    --mode online \
    --config configs/wuxi_online_image_anchor.yaml
else
  python -m roadside_risk.main \
    --config configs/test_wuxi_offline_c015_tz45.yaml \
    --max-frames 20
fi
