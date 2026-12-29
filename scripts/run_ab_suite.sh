#!/usr/bin/env bash
# Runs 3 modalities (image, music, video), each with a FRESH server restart
# before Run 1 (cold) and a second Run 2 (warm, different seed) on the same server.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib/common.sh disable=SC1091
source "$SCRIPT_DIR/lib/common.sh"

usage() {
  cat <<EOF
Usage: $(basename "$0") [--fail-fast] <stage> [env-file]

Runs 3 modalities (image, music, video), each with a fresh server restart
before Run 1 (cold) and a second Run 2 (warm, different seed) on the same server.

Arguments:
  <stage>       Benchmark stage label (required)
  [env-file]    Optional environment file sourced before launching ComfyUI

Options:
  --fail-fast   Stop immediately on the first failed benchmark
  -h, --help    Show this help message

Environment overrides:
  FAIL_FAST=1   Stop immediately on the first failed benchmark
  BENCH_MODE    Benchmark mode (default: speed)
  BENCH_PORT    ComfyUI server port (default: 8299)
  BENCH_CARD    ZE_AFFINITY_MASK card index (default: 0)
  COMFY_DIR     ComfyUI directory (default: /ai/comfyui/ComfyUI)
  BENCH_PYTHON  Python executable (default: /ai/comfyui/venv/bin/python)
EOF
}

FAIL_FAST="${FAIL_FAST:-0}"
POS_ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help)
      usage
      exit 0
      ;;
    --fail-fast)
      FAIL_FAST=1
      shift
      ;;
    --)
      shift
      while [[ $# -gt 0 ]]; do
        POS_ARGS+=("$1")
        shift
      done
      ;;
    -*)
      usage_error "Unknown option: $1"
      ;;
    *)
      POS_ARGS+=("$1")
      shift
      ;;
  esac
done

if [[ ${#POS_ARGS[@]} -eq 0 ]]; then
  usage_error "Missing required <stage> argument"
fi

if [[ ${#POS_ARGS[@]} -gt 2 ]]; then
  usage_error "Unexpected extra arguments: ${POS_ARGS[*]:2}"
fi

STAGE="${POS_ARGS[0]}"
ENV_FILE="${POS_ARGS[1]:-}"
MODE="${BENCH_MODE:-speed}"
PORT="${BENCH_PORT:-8299}"
CARD="${BENCH_CARD:-0}"
COMFY_DIR="${COMFY_DIR:-/ai/comfyui/ComfyUI}"
REPO="${REPO:-/mnt/ext/arc-b65-comfyui-xpu}"
OUT_JSON="$REPO/work/bench-${STAGE}.jsonl"
LOG_DIR="$REPO/logs"

HOST="http://127.0.0.1:$PORT"
PY="${BENCH_PYTHON:-/ai/comfyui/venv/bin/python}"

require_cmd pgrep curl
require_executable "$PY"
require_dir "$COMFY_DIR"
require_file "$COMFY_DIR/main.py"
require_file "$REPO/scripts/bench_b65.py"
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
    py_root="$(dirname "$(dirname "$PY")")"
    LD_LIBRARY_PATH="${py_root}/lib:${py_root}/lib/omni-native"
    export LD_LIBRARY_PATH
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
    cd "$COMFY_DIR" || exit 1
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

TOTAL_RUNS=0
FAILED_RUNS=0
FAILED_ITEMS=()

print_summary() {
  local passed=$((TOTAL_RUNS - FAILED_RUNS))
  echo ""
  echo "=== SUMMARY STAGE=$STAGE: total=${TOTAL_RUNS} passed=${passed} failed=${FAILED_RUNS} ==="
  if [[ "$FAILED_RUNS" -gt 0 ]]; then
    echo "Failed benchmarks:"
    local item
    for item in "${FAILED_ITEMS[@]}"; do
      printf '  - %s\n' "$item"
    done
  fi
}

run_bench() {
  local task="$1"
  local run_kind="$2"
  local label="$3"
  local seed="$4"
  local rc=0

  TOTAL_RUNS=$((TOTAL_RUNS + 1))
  if "$PY" "$REPO/scripts/bench_b65.py" --host "$HOST" --task "$task" --mode "$MODE" --label "$label" --seed "$seed" --out "$OUT_JSON"; then
    rc=0
  else
    rc=$?
  fi

  if [[ "$rc" -ne 0 ]]; then
    FAILED_RUNS=$((FAILED_RUNS + 1))
    FAILED_ITEMS+=("${STAGE}/${task}/${run_kind} (${label}, exit ${rc})")
    printf 'FAIL: %s/%s (%s, label=%s) exited with status %d\n' "$STAGE" "$task" "$run_kind" "$label" "$rc" >&2
    if [[ "$FAIL_FAST" == "1" ]]; then
      print_summary
      exit "$rc"
    fi
  fi
}

for TASK in image music video; do
  echo ""
  echo "=== STAGE=$STAGE TASK=$TASK (card=$CARD port=$PORT comfy=$COMFY_DIR) ==="
  start_server "$TASK"
  echo "  -> Run 1 (COLD, mode=$MODE, seed=2001):"
  run_bench "$TASK" "cold" "${STAGE}_cold" 2001
  echo "  -> Run 2 (WARM, mode=$MODE, seed=2002):"
  run_bench "$TASK" "warm" "${STAGE}_warm" 2002
  stop_server
done

print_summary
echo "=== DONE STAGE=$STAGE -> $OUT_JSON ==="
if [[ "$FAILED_RUNS" -gt 0 ]]; then
  exit 1
fi
