#!/usr/bin/env bash
# Runs 3 modalities (image, music, video), each with a FRESH server restart
# before Run 1 (cold) and a second Run 2 (warm, different seed) on the same server.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib/common.sh disable=SC1091
source "$SCRIPT_DIR/lib/common.sh"

usage() {
  cat <<EOF
Usage: $(basename "$0") <stage> [env-file]

Runs 3 modalities (image, music, video), each with a fresh server restart
before Run 1 (cold) and a second Run 2 (warm, different seed) on the same server.

Arguments:
  <stage>       Benchmark stage label (required)
  [env-file]    Optional environment file sourced before launching ComfyUI

Environment overrides:
  BENCH_MODE    Benchmark mode (default: speed)
  BENCH_PORT    ComfyUI server port (default: 8299)
  BENCH_CARD    ZE_AFFINITY_MASK card index (default: 0)
  COMFY_DIR     ComfyUI directory (default: /ai/comfyui/ComfyUI)
  BENCH_PYTHON  Python executable (default: /ai/comfyui/venv/bin/python)
EOF
}

case "${1:-}" in
  -h|--help)
    usage
    exit 0
    ;;
  "")
    usage_error "Missing required <stage> argument"
    ;;
  -*)
    usage_error "Unknown option: $1"
    ;;
esac

if [[ $# -gt 2 ]]; then
  usage_error "Unexpected extra arguments: ${*:3}"
fi

STAGE="$1"
ENV_FILE="${2:-}"
MODE="${BENCH_MODE:-speed}"
PORT="${BENCH_PORT:-8299}"
CARD="${BENCH_CARD:-0}"
COMFY_DIR="${COMFY_DIR:-/ai/comfyui/ComfyUI}"
REPO="/mnt/ext/arc-b65-comfyui-xpu"
OUT_JSON="$REPO/work/bench-${STAGE}.jsonl"
LOG_DIR="$REPO/logs"

HOST="http://127.0.0.1:$PORT"
PY="${BENCH_PYTHON:-/ai/comfyui/venv/bin/python}"

require_cmd pgrep curl
require_executable "$PY"
require_dir "$COMFY_DIR"
require_file "$COMFY_DIR/main.py"
if [[ -n "$ENV_FILE" ]]; then
  require_file "$ENV_FILE"
fi

mkdir -p "$REPO/work" "$LOG_DIR"
rm -f "$OUT_JSON"

BASE_DIR_ARG=()
if [[ "$COMFY_DIR" != "/ai/comfyui/ComfyUI" ]]; then
  BASE_DIR_ARG=(--base-directory "$COMFY_DIR")
fi

stop_server() {
  local -a pids=()
  mapfile -t pids < <(pgrep -f "main.py.*--port $PORT" || true)
  if [[ ${#pids[@]} -gt 0 ]]; then
    kill "${pids[@]}" 2>/dev/null || true
    for _ in $(seq 1 20); do
      pgrep -f "main.py.*--port $PORT" >/dev/null || break
      sleep 1
    done
    mapfile -t pids < <(pgrep -f "main.py.*--port $PORT" || true)
    if [[ ${#pids[@]} -gt 0 ]]; then
      kill -9 "${pids[@]}" 2>/dev/null || true
    fi
  fi
}

start_server() {
  local task="$1"
  local logfile="$LOG_DIR/${STAGE}-${task}.log"
  stop_server
  (
    export ZE_AFFINITY_MASK="$CARD"
    export LD_LIBRARY_PATH="$(dirname "$(dirname "$PY")")/lib:$(dirname "$(dirname "$PY")")/lib/omni-native"
    if [[ -n "${EXTRA_PYTHONPATH:-}" ]]; then
      export PYTHONPATH="${EXTRA_PYTHONPATH}:${PYTHONPATH:-}"
    fi
    export PYTHONUNBUFFERED=1
    export HF_ENDPOINT="https://hf-mirror.com"
    export OMNI_XPU_B65_AS="b70"
    if [[ -n "$ENV_FILE" ]]; then
      set -a
      # shellcheck disable=SC1090
      source "$ENV_FILE"
      set +a
    fi
    cd "$COMFY_DIR"
    nohup "$PY" main.py --listen 127.0.0.1 --port "$PORT" "${BASE_DIR_ARG[@]}" > "$logfile" 2>&1 < /dev/null &
  )
  for i in $(seq 1 90); do
    if curl -sf --max-time 2 "$HOST/system_stats" >/dev/null 2>&1; then
      echo "  [$STAGE/$task] server ready in ${i}s (card=$CARD port=$PORT)"
      return 0
    fi
    sleep 1
  done
  echo "ERROR: server failed to start for $STAGE/$task (see $logfile)" >&2
  tail -n 40 "$logfile" >&2
  exit 1
}

trap stop_server EXIT

for TASK in image music video; do
  echo ""
  echo "=== STAGE=$STAGE TASK=$TASK (card=$CARD port=$PORT comfy=$COMFY_DIR) ==="
  start_server "$TASK"
  echo "  -> Run 1 (COLD, mode=$MODE, seed=2001):"
  "$PY" "$REPO/scripts/bench_b65.py" --host "$HOST" --task "$TASK" --mode "$MODE" --label "${STAGE}_cold" --seed 2001 --out "$OUT_JSON" || true
  echo "  -> Run 2 (WARM, mode=$MODE, seed=2002):"
  "$PY" "$REPO/scripts/bench_b65.py" --host "$HOST" --task "$TASK" --mode "$MODE" --label "${STAGE}_warm" --seed 2002 --out "$OUT_JSON" || true
  stop_server
done

echo ""
echo "=== DONE STAGE=$STAGE -> $OUT_JSON ==="
