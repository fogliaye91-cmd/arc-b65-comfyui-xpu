#!/usr/bin/env bash
# Build omni_xpu_kernel wheel for Intel Arc Pro B65 (0xE222 / bmg-g21 / Linux).
# Combines:
#   - igerry/comfyui-b70-xpu kernel optimizations (vectorized ConvRot butterfly,
#     3-D int8_linear flattening, lazy rescale, RoPE subgroup, phase-9 gate_second)
#   - IntelGpu-ComfyUI-Collection 20261227 na3d unlock (OMNI_XPU_NA3D_SKU)
#   - Local Arc Pro B65 binding (OMNI_XPU_B65_AS) + torch 2.15/2.16 C++20 support
#
# Targets bmg-g21 explicitly (NEVER bmg-g31, which is Arc Pro B70).
# Outputs wheel into dist/ without touching /ai/comfyui/venv!
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORK_DIR="$REPO_ROOT/work"
DIST_DIR="$REPO_ROOT/dist"
PYTHON_BIN="${PYTHON_BIN:-/ai/comfyui/venv/bin/python}"
ONEAPI_SETVARS="${ONEAPI_SETVARS:-/opt/intel/oneapi/setvars.sh}"
ONEAPI_VER="${ONEAPI_VER:-2026.2}"
OCLOC_DEVICE="${OMNI_XPU_OCLOC_DEVICE:-bmg-g21}"
JOBS="${MAX_JOBS:-16}"
B70_REPO="${B70_REPO:-https://github.com/igerry/comfyui-b70-xpu.git}"
SRC_DIR=""
FORCE_G31=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --python)      PYTHON_BIN="$2"; shift 2 ;;
    --src)         SRC_DIR="$2"; shift 2 ;;
    --jobs)        JOBS="$2"; shift 2 ;;
    --oneapi-ver)  ONEAPI_VER="$2"; shift 2 ;;
    --ocloc)       OCLOC_DEVICE="$2"; shift 2 ;;
    --force-g31)   FORCE_G31=1; shift ;;
    -h|--help)
      echo "Usage: $(basename "$0") [--python <bin>] [--src <omni_xpu_kernel-dir>] [--jobs N] [--oneapi-ver 2026.2] [--ocloc bmg-g21]"
      exit 0 ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

if [[ "$OCLOC_DEVICE" == "bmg-g31" && "$FORCE_G31" -ne 1 ]]; then
  echo "ERROR: refusing OMNI_XPU_OCLOC_DEVICE=bmg-g31 (Arc Pro B70). Arc Pro B65 is bmg-g21." >&2
  echo "Pass --force-g31 only if you intentionally target B70." >&2
  exit 1
fi

mkdir -p "$WORK_DIR" "$DIST_DIR"

if [[ -z "$SRC_DIR" ]]; then
  B70_CLONE="$WORK_DIR/b70-xpu-src"
  if [[ ! -d "$B70_CLONE/.git" ]]; then
    echo "Cloning igerry/comfyui-b70-xpu (shallow) into $B70_CLONE ..."
    git clone --depth 1 "$B70_REPO" "$B70_CLONE"
  fi
  SRC_DIR="$WORK_DIR/omni_xpu_kernel-b65"
  rm -rf "$SRC_DIR"
  cp -a "$B70_CLONE/omni/omni_xpu_kernel" "$SRC_DIR"
fi

PATCH_FILE="$REPO_ROOT/patches/omni_xpu_kernel/0001-b65-device-and-torch215-216.patch"
echo "Applying B65 + torch 2.15/2.16 patch: $PATCH_FILE"
patch -d "$SRC_DIR" -p1 < "$PATCH_FILE"

echo "Checking Intel oneAPI setvars: $ONEAPI_SETVARS"
if [[ ! -f "$ONEAPI_SETVARS" ]]; then
  echo "ERROR: $ONEAPI_SETVARS not found" >&2
  exit 1
fi
# shellcheck disable=SC1090
set +u
source "$ONEAPI_SETVARS" --force --config=/dev/null 2>/dev/null || source "$ONEAPI_SETVARS" --force
if [[ -f "/opt/intel/oneapi/compiler/$ONEAPI_VER/env/vars.sh" ]]; then
  source "/opt/intel/oneapi/compiler/$ONEAPI_VER/env/vars.sh" --force
fi
set -u

export OMNI_XPU_TARGET=bmg
export OMNI_XPU_OCLOC_DEVICE="$OCLOC_DEVICE"
export MAX_JOBS="$JOBS"

echo "=== Build config ==="
echo "  PYTHON_BIN            = $PYTHON_BIN"
echo "  OMNI_XPU_TARGET       = $OMNI_XPU_TARGET"
echo "  OMNI_XPU_OCLOC_DEVICE = $OMNI_XPU_OCLOC_DEVICE"
echo "  MAX_JOBS              = $MAX_JOBS"
echo "  SRC_DIR               = $SRC_DIR"
echo "  DIST_DIR              = $DIST_DIR"
which icpx ocloc cmake ninja

echo
echo "Building wheel (isolated; does NOT touch /ai/comfyui/venv)..."
(
  cd "$SRC_DIR"
  CODEBUDDY_SAFE_DELETE_ENABLED=0 "$PYTHON_BIN" -m pip wheel . --no-build-isolation --no-deps -w "$DIST_DIR"
)

echo
echo "=== Built artifacts ==="
ls -lh "$DIST_DIR"/*.whl
echo
echo "REMINDER: After installing into a TEST venv, verify libdnnl.so.3 symlink:"
echo "  ln -sfn omni-native/libdnnl.so.3.11 <test-venv>/lib/libdnnl.so.3"
echo "  ln -sfn omni-native/libdnnl.so.3.11 <test-venv>/lib/libdnnl.so"
echo "  CODEBUDDY_SAFE_DELETE_ENABLED=0 <test-venv>/bin/python -m pip install --no-deps --force-reinstall $DIST_DIR/omni_xpu_kernel-*.whl"
