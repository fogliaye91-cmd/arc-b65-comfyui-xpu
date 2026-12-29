#!/bin/bash
# Runs every model against a ComfyUI server and prints the server-side seconds of every run:
# H3, Krea-2, Qwen-Image 2.1, Music 3, then H3-Image, FLUX 3 Klein and ACE Music V1 Flash (newmodels_bench.py,
# which needs ComfyUI's own Python for the template files: NM_PYTHON, default the same python3; inside the image
# python3 is ComfyUI's). NM=0 skips the three newer models.
# usage: suite.sh [--fail-fast] [tag=run] [host=http://127.0.0.1:8188]
# Needs python3 (standard library only), the model files listed in the README, and a first-frame
# image named cat.jpeg (or H3_IMAGE=<name>) in ComfyUI/input.
# Each block prints: first run after a model swap, then resident runs, then a run with a new prompt.
set -euo pipefail

usage() {
  cat <<EOF
Usage: $(basename "$0") [--fail-fast] [tag] [host]

Runs every benchmark workload against a ComfyUI server and prints a pass/fail summary.

Arguments:
  [tag]         Run label prefix (default: run)
  [host]        ComfyUI server URL (default: http://127.0.0.1:8188)

Options:
  --fail-fast   Stop immediately on the first failed benchmark
  -h, --help    Show this help message

Environment overrides:
  FAIL_FAST=1   Stop immediately on the first failed benchmark
  PYTHON        Python executable (default: python3)
  NM            Set to 0 to skip newmodels_bench.py workloads (default: 1)
  NM_PYTHON     Python executable for newmodels_bench.py (default: \$PYTHON)
EOF
}

die() {
  printf 'ERROR: %s\n' "$*" >&2
  exit 1
}

require_cmd() {
  local cmd
  for cmd in "$@"; do
    if [[ -z "$cmd" ]] || ! command -v "$cmd" >/dev/null 2>&1; then
      die "Missing required command: $cmd"
    fi
  done
}

require_executable() {
  local target="$1"
  local label="${2:-$1}"
  if [[ -z "$target" ]]; then
    die "Missing required executable: $label"
  fi
  if [[ "$target" == */* ]]; then
    if [[ ! -x "$target" || -d "$target" ]]; then
      die "Missing required executable: $label"
    fi
  else
    if ! command -v "$target" >/dev/null 2>&1; then
      die "Missing required executable: $label"
    fi
  fi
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
      printf 'ERROR: Unknown option: %s\n' "$1" >&2
      usage >&2
      exit 2
      ;;
    *)
      POS_ARGS+=("$1")
      shift
      ;;
  esac
done

if [[ "${#POS_ARGS[@]}" -gt 2 ]]; then
  printf 'ERROR: Unexpected extra arguments: %s\n' "${POS_ARGS[*]:2}" >&2
  usage >&2
  exit 2
fi

T="${POS_ARGS[0]:-run}"
HOST="${POS_ARGS[1]:-http://127.0.0.1:8188}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR" || exit 1
P="${PYTHON:-python3}"
NM_ENABLED="${NM:-1}"
NMP="${NM_PYTHON:-$P}"

require_cmd timeout awk tail cut
require_executable "$P" "PYTHON ($P)"
if [[ "$NM_ENABLED" == "1" ]]; then
  require_executable "$NMP" "NM_PYTHON ($NMP)"
fi

if ! "$P" -c 'import sys, urllib.request; urllib.request.urlopen(sys.argv[1].rstrip("/") + "/system_stats", timeout=5).read()' "$HOST" >/dev/null 2>&1; then
  die "ComfyUI server is not reachable at ${HOST%/}/system_stats"
fi

TOTAL_RUNS=0
FAILED_RUNS=0
FAILED_ITEMS=()

print_summary() {
  local passed=$((TOTAL_RUNS - FAILED_RUNS))
  echo "== summary: total=${TOTAL_RUNS} passed=${passed} failed=${FAILED_RUNS}"
  if [[ "$FAILED_RUNS" -gt 0 ]]; then
    echo "Failed benchmarks:"
    local item
    for item in "${FAILED_ITEMS[@]}"; do
      printf '  - %s\n' "$item"
    done
  fi
}

run_bench() {
  local label="$1"
  local timeout_secs="$2"
  shift 2
  local output=""
  local rc=0

  TOTAL_RUNS=$((TOTAL_RUNS + 1))
  if output="$(timeout "$timeout_secs" "$@" 2>&1)"; then
    rc=0
  else
    rc=$?
  fi

  if [[ -n "$output" ]]; then
    printf '%s\n' "$output" | tail -n 1 | cut -c1-175
  fi

  if [[ "$rc" -ne 0 ]]; then
    FAILED_RUNS=$((FAILED_RUNS + 1))
    FAILED_ITEMS+=("${label} (exit ${rc})")
    printf 'FAIL: %s exited with status %d\n' "$label" "$rc" >&2
    if [[ "$FAIL_FAST" == "1" ]]; then
      print_summary
      exit "$rc"
    fi
  fi
}

NP="A red fox reading a newspaper on a park bench in autumn, the headline reads \"B70\", soft morning light, film photo."
h3() { run_bench "$1" 900 "$P" h3_bench.py "$1" "$2" 6 124 "${3:-480}" "${4:-864}" "$HOST"; }
k2() { run_bench "$1" 400 "$P" img_bench.py krea2 "$1" "$2" 1024 1024 8 "$HOST"; }
q()  { run_bench "$2" 900 "$P" q21_bench.py "$1" "$2" "$3" "${4:-1280}" "${5:-720}" 25 "$HOST"; }
m3() { run_bench "$1" 900 "$P" music3_bench.py "$1" "$2" 30 120 "$HOST"; }

echo "== H3 i2v, 6 steps, 480x864, 124 frames (first, resident x2, new prompt)"
h3 "${T}_h3_a" 311; h3 "${T}_h3_b" 312; h3 "${T}_h3_c" 313
H3_PROMPT_SUFFIX="门口的风铃轻轻晃动。" h3 "${T}_h3_np" 314
echo "== H3 with the INT8 video VAE (first, resident, new prompt)"
export H3_VIDEO_VAE=int8_convrot; h3 "${T}_h3i_a" 311; h3 "${T}_h3i_b" 312
H3_PROMPT_SUFFIX="柜台上放着一杯热茶。" h3 "${T}_h3i_np" 315; unset H3_VIDEO_VAE
echo "== Krea-2 Turbo bf16 (first, resident x2, new prompt)"
k2 "${T}_k2_a" 401; k2 "${T}_k2_b" 402; k2 "${T}_k2_c" 403; IMG_PROMPT="$NP" k2 "${T}_k2_np" 404
echo "== Krea-2 Turbo INT8 (first, resident x2)"
export K2_QUANT=int8_convrot; k2 "${T}_k2i_a" 401; k2 "${T}_k2i_b" 402; k2 "${T}_k2i_c" 403; unset K2_QUANT
echo "== Qwen-Image 2.1 bf16: original 25 steps x2, Viggle Turbo 6 steps x3 (needs viggle_turbo.py)"
q orig "${T}_q_a" 701; q orig "${T}_q_b" 702; q viggle "${T}_qv_a" 701; q viggle "${T}_qv_b" 702; q viggle "${T}_qv_c" 704
echo "== Qwen-Image 2.1 INT8: 1280x720 x2, 2048x2048 x2"
export Q21_QUANT=int8_convrot; q orig "${T}_qi_a" 701; q orig "${T}_qi_b" 702; q orig "${T}_qi2k_a" 705 2048 2048; q orig "${T}_qi2k_b" 706 2048 2048; unset Q21_QUANT
echo "== Music 3, 120 s, 30 steps: fp16 DiT x2, INT8 DiT x2 (same lyrics, new seed)"
m3 "${T}_m3_a" 601; m3 "${T}_m3_b" 602; export M3_DIT=int8_convrot; m3 "${T}_m3i_a" 601; m3 "${T}_m3i_b" 602
echo "== Music 3 INT8 DiT, new song (text-encoder seed changes, so the token stage runs again)"
M3_TE_SEED=3001 m3 "${T}_m3n_a" 3001; M3_TE_SEED=3002 m3 "${T}_m3n_b" 3002; unset M3_DIT
if [[ "$NM_ENABLED" == "1" ]]; then
  NNP=" A small red kite flies high in the sky."
  nm() { run_bench "$2" "${TO:-900}" "$NMP" newmodels_bench.py "$@" "$HOST"; }
  echo "== H3-Image 4 MP (first, resident, new prompt), 16 MP (template default) x2"
  H3I_MP=4 nm h3img "${T}_h3img_a" 801; H3I_MP=4 nm h3img "${T}_h3img_b" 802; H3I_MP=4 NM_PROMPT_SUFFIX="$NNP" nm h3img "${T}_h3img_np" 803
  H3I_MP=16 TO=1800 nm h3img "${T}_h3img16_a" 804; H3I_MP=16 TO=1800 nm h3img "${T}_h3img16_b" 805
  echo "== FLUX 3 Klein distilled 1024 (first, resident x2, new prompt)"
  nm flux3 "${T}_f3_a" 811; nm flux3 "${T}_f3_b" 812; nm flux3 "${T}_f3_c" 813; NM_PROMPT_SUFFIX="$NNP" nm flux3 "${T}_f3_np" 814
  echo "== ACE Music V1 Flash 60 s (first, new diffusion seed, new song x2)"
  nm ace "${T}_ace_a" 7; nm ace "${T}_ace_b" 8; ACE_SONG_SEED=43 nm ace "${T}_ace_n1" 9; ACE_SONG_SEED=44 nm ace "${T}_ace_n2" 10
fi
echo "== routing counters"
status_rc=0
COMFY_HOST="$HOST" "$P" xpu_status.py | awk '
  /runtime providers|comfy_kitchen XPU|rejected/ {
    if (n < 40) { print substr($0, 1, 160); n++ }
    next
  }
  /Attention calls|INT8 FFN calls|Fused paths/ { p = 1 }
  p {
    if (n < 40) { print substr($0, 1, 160); n++ }
  }
' || status_rc=$?
if [[ "$status_rc" -ne 0 ]]; then
  printf 'WARN: xpu_status.py exited with status %d\n' "$status_rc" >&2
fi
print_summary
echo "=== SUITE DONE ==="
if [[ "$FAILED_RUNS" -gt 0 ]]; then
  exit 1
fi
