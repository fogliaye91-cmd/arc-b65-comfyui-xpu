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
  COMFY_DIR     ComfyUI directory (default: \$COMFYUI_ROOT or auto-detected local ComfyUI dir)
  BENCH_PYTHON  Python executable (default: \$PYTHON_BIN, \$VIRTUAL_ENV, adjacent venv, or python3)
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
REPO="${REPO_ROOT:-${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}}"
OUT_JSON="$REPO/work/bench-${STAGE}.jsonl"
LOG_DIR="$REPO/logs"
COMFY_DIR="${COMFY_DIR:-${COMFYUI_ROOT:-}}"
if [[ -z "$COMFY_DIR" ]]; then
  for candidate in "$PWD/ComfyUI" "$REPO/../ComfyUI" "$HOME/ComfyUI"; do
    if [[ -f "$candidate/main.py" ]]; then
      COMFY_DIR="$candidate"
      break
    fi
  done
fi
if [[ -z "$COMFY_DIR" || ! -d "$COMFY_DIR" ]]; then
  echo "ERROR: ComfyUI directory not found${COMFY_DIR:+: $COMFY_DIR}." >&2
  echo "Set COMFY_DIR or COMFYUI_ROOT to your ComfyUI checkout directory." >&2
  exit 1
fi
if [[ ! -f "$COMFY_DIR/main.py" ]]; then
  echo "ERROR: ComfyUI main.py not found in: $COMFY_DIR" >&2
  echo "Set COMFY_DIR or COMFYUI_ROOT to a valid ComfyUI checkout directory." >&2
  exit 1
fi

HOST="http://127.0.0.1:$PORT"
PY="${BENCH_PYTHON:-${PYTHON_BIN:-}}"
if [[ -z "$PY" && -n "${VIRTUAL_ENV:-}" ]]; then
  for candidate in "$VIRTUAL_ENV/bin/python" "$VIRTUAL_ENV/bin/python3"; do
    if [[ -x "$candidate" ]]; then
      PY="$candidate"
      break
    fi
  done
fi
if [[ -z "$PY" ]]; then
  COMFY_PARENT="$(dirname "$COMFY_DIR")"
  for candidate in \
    "$COMFY_PARENT/venv/bin/python" \
    "$COMFY_PARENT/venv/bin/python3" \
    "$COMFY_PARENT/.venv/bin/python" \
    "$COMFY_PARENT/.venv/bin/python3" \
    "$COMFY_DIR/venv/bin/python" \
    "$COMFY_DIR/venv/bin/python3" \
    "$COMFY_DIR/.venv/bin/python" \
    "$COMFY_DIR/.venv/bin/python3"; do
    if [[ -x "$candidate" ]]; then
      PY="$candidate"
      break
    fi
  done
fi
if [[ -z "$PY" ]]; then
  PY="$(command -v python3 2>/dev/null || true)"
fi
if [[ -n "$PY" ]]; then
  if [[ "$PY" == */* ]]; then
    if [[ ! -x "$PY" || -d "$PY" ]]; then
      echo "ERROR: Python binary not found or not executable: $PY" >&2
      echo "Set BENCH_PYTHON, PYTHON_BIN, activate VIRTUAL_ENV, or ensure python3 is in PATH." >&2
      exit 1
    fi
  else
    RESOLVED_PY="$(command -v "$PY" 2>/dev/null || true)"
    if [[ -z "$RESOLVED_PY" ]]; then
      echo "ERROR: Python binary '$PY' not found in PATH." >&2
      echo "Set BENCH_PYTHON, PYTHON_BIN, activate VIRTUAL_ENV, or ensure python3 is in PATH." >&2
      exit 1
    fi
    PY="$RESOLVED_PY"
  fi
else
  echo "ERROR: Could not locate a Python binary." >&2
  echo "Set BENCH_PYTHON, PYTHON_BIN, activate VIRTUAL_ENV, or ensure python3 is in PATH." >&2
  exit 1
fi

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

BASE_DIR_ARG=(--base-directory "$COMFY_DIR")
SERVER_PID=""

stop_server() {
  if [[ -n "${SERVER_PID:-}" ]]; then
    if kill -0 "$SERVER_PID" 2>/dev/null; then
      kill "$SERVER_PID" 2>/dev/null || true
      for _ in $(seq 1 20); do
        kill -0 "$SERVER_PID" 2>/dev/null || break
        sleep 1
      done
      if kill -0 "$SERVER_PID" 2>/dev/null; then
        kill -9 "$SERVER_PID" 2>/dev/null || true
      fi
    fi
    wait "$SERVER_PID" 2>/dev/null || true
    SERVER_PID=""
  fi
  local port_pattern="main\.py.*--port ${PORT}([[:space:]]|\$)"
  local -a pids=()
  mapfile -t pids < <(pgrep -f "$port_pattern" || true)
  if [[ ${#pids[@]} -gt 0 ]]; then
    kill "${pids[@]}" 2>/dev/null || true
    for _ in $(seq 1 20); do
      pgrep -f "$port_pattern" >/dev/null || break
      sleep 1
    done
    mapfile -t pids < <(pgrep -f "$port_pattern" || true)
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
    LD_LIBRARY_PATH="${py_root}/lib:${py_root}/lib/omni-native${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    export LD_LIBRARY_PATH
    if [[ -n "${EXTRA_PYTHONPATH:-}" ]]; then
      export PYTHONPATH="${EXTRA_PYTHONPATH}:${PYTHONPATH:-}"
    fi
    export PYTHONUNBUFFERED=1
    export OMNI_XPU_B65_AS="b70"
    if [[ -n "$ENV_FILE" ]]; then
      set -a
      # shellcheck disable=SC1090
      source "$ENV_FILE"
      set +a
    fi
    cd "$COMFY_DIR" || exit 1
    exec nohup "$PY" main.py --listen 127.0.0.1 --port "$PORT" "${BASE_DIR_ARG[@]}"
  ) > "$logfile" 2>&1 < /dev/null &
  SERVER_PID=$!
  for i in $(seq 1 90); do
    if curl -sf --max-time 2 "$HOST/system_stats" >/dev/null 2>&1; then
      echo "  [$STAGE/$task] server ready in ${i}s (card=$CARD port=$PORT pid=$SERVER_PID)"
      return 0
    fi
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
      wait "$SERVER_PID" 2>/dev/null || true
      echo "ERROR: server process (pid=$SERVER_PID) exited early for $STAGE/$task (see $logfile)" >&2
      if [[ -f "$logfile" ]]; then
        tail -n 40 "$logfile" >&2
      fi
      SERVER_PID=""
      exit 1
    fi
    sleep 1
  done
  echo "ERROR: server failed to start for $STAGE/$task (see $logfile)" >&2
  if [[ -f "$logfile" ]]; then
    tail -n 40 "$logfile" >&2
  fi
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
