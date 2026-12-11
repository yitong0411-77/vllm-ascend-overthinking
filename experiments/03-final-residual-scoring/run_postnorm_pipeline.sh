#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$SCRIPT_DIR/../.." && pwd)
RUN_DIR=/data01/yt/overthinking-runs/20261210-final-resid-postnorm
WORK=$RUN_DIR/formal
TOOLS=$REPO/src/remote_a2
LAUNCH=/data01/yt/overthinking-runs/20261208-102909-dsv41-half-w4a8-aime25/launch.json
PROBES=/data01/yt/overthinking-runs/20261208-102909-dsv41-half-w4a8-aime25/probes-curated-overthinking-4.json
CKPT=/data01/sa/DeepSeek-V4.1-Flash-1017-woa-wqb-half-w4a8-1119
STATS=/data01/yt/overthinking-runs/20261209-remote-a2-ascend/formal/probe_stats.pt
BASELINE=/data01/yt/overthinking-runs/20261209-final-resid/rescored-final-resid.json
ANCHOR=$(cat /data01/yt/overthinking-runs/20261209-remote-a2-ascend/namespace-anchor.pid)
PY=/usr/local/python3.12.16/bin/python3

mkdir -p "$WORK"
exec >> "$RUN_DIR/pipeline.log" 2>&1

echo "[$(date '+%F %T')] 等待当前 GPQA 评测退出"
while pgrep -f "run_gpqa_eval.py" >/dev/null 2>&1; do
  sleep 30
done

echo "[$(date '+%F %T')] 停止 9000 服务并等待 NPU 释放"
pkill -f "vllm serve" 2>/dev/null || true
sleep 10
pkill -9 -f "VLLM:[:]:" 2>/dev/null || true
pkill -9 -f "EngineCor[e]" 2>/dev/null || true
pkill -9 -f "vllm serve" 2>/dev/null || true
for i in $(seq 1 40); do
  if ! pgrep -f "vllm serve" >/dev/null 2>&1; then
    echo "[$(date '+%F %T')] vllm 已退出"; break
  fi
  sleep 15
done
if pgrep -f "vllm serve" >/dev/null 2>&1; then
  echo "ERROR: vllm 未能停止" >&2
  exit 1
fi
sleep 30

echo "[$(date '+%F %T')] 使用 final RMSNorm 后置 hook 重采集"
nsenter -t "$ANCHOR" -m -u -i -n bash -lc "
  source /usr/local/Ascend/cann-9.2.1/set_env.sh
  export TORCH_DEVICE_BACKEND_AUTOLOAD=0
  exec $PY $TOOLS/measure_postnorm_resid.py \
    --launch $LAUNCH --probes $PROBES --work $WORK \
    --dp 16 --dp-port 13325 --max-model-len 135000
"

echo "[$(date '+%F %T')] 对照 norm 前报告重打分"
nsenter -t "$ANCHOR" -m -u -i -n env TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
  "$PY" "$TOOLS/rescore_postnorm_resid.py" \
  --stats "$STATS" \
  --final-resid "$WORK/final_resid.pt" \
  --checkpoint "$CKPT" \
  --baseline "$BASELINE" \
  --output "$RUN_DIR/rescored-postnorm.json"

echo "[$(date '+%F %T')] 完成 -> $RUN_DIR/rescored-postnorm.json"
