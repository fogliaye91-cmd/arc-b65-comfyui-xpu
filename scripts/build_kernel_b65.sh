#!/usr/bin/env bash
# Build omni_xpu_kernel wheel for Intel Arc Pro B65 (0xE222 / bmg-g21 / Linux).
# Combines:
#   - igerry/comfyui-b70-xpu kernel optimizations (vectorized ConvRot butterfly,
#     3-D int8_linear flattening, lazy rescale, RoPE subgroup, phase-9 gate_second)
#   - intel/sycl-tla pinned at 2fc09973... + sycl-tla-fmha-b70.patch (hoist Q / barrier / lazy rescale)
#   - IntelGpu-ComfyUI-Collection 20261227 na3d unlock (OMNI_XPU_NA3D_SKU)
#   - Local Arc Pro B65 binding (OMNI_XPU_B65_AS) + torch 2.15/2.16 C++20 support
#
# Targets bmg-g21 explicitly (NEVER bmg-g31, which is Arc Pro B70).
# Outputs wheel into dist/ without touching /ai/comfyui/venv!
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib/common.sh disable=SC1091
source "$SCRIPT_DIR/lib/common.sh"

REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
WORK_DIR="$REPO_ROOT/work"
DIST_DIR="$REPO_ROOT/dist"
PYTHON_BIN="${PYTHON_BIN:-/ai/comfyui/venv/bin/python}"
ONEAPI_SETVARS="${ONEAPI_SETVARS:-/opt/intel/oneapi/setvars.sh}"
ONEAPI_VER="${ONEAPI_VER:-2026.2}"
OCLOC_DEVICE="${OMNI_XPU_OCLOC_DEVICE:-bmg-g21}"
JOBS="${MAX_JOBS:-16}"
B70_REPO="${B70_REPO:-https://github.com/igerry/comfyui-b70-xpu.git}"
SYCL_TLA_REPO="${SYCL_TLA_REPO:-https://github.com/intel/sycl-tla.git}"
SYCL_TLA_REV="2fc09973bfdf15755090fcb0e3b6ad236408a992"
SKIP_SYCL_TLA_PATCH=0
SRC_DIR=""
SYCL_TLA_DIR=""
FORCE_G31=0

usage() {
  cat <<EOF
Usage: $(basename "$0") [options]
  --python <bin>          Python binary of target venv (default: /ai/comfyui/venv/bin/python)
  --src <dir>             Existing omni_xpu_kernel source dir (default: clone b70-xpu)
  --sycl-tla <dir>        Existing intel/sycl-tla checkout (default: clone pinned rev)
  --skip-sycl-tla-patch   Do not apply sycl-tla-fmha-b70.patch
  --jobs N                Parallel build jobs (default: 16)
  --oneapi-ver VER        oneAPI compiler version (default: 2026.2)
  --ocloc DEV             ocloc target die (default: bmg-g21 for Arc Pro B65)
  --force-g31             Allow bmg-g31 (Arc Pro B70 ONLY)
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --python)              require_arg_value "$1" "$#" "${2:-}"; PYTHON_BIN="$2"; shift 2 ;;
    --src)                 require_arg_value "$1" "$#" "${2:-}"; SRC_DIR="$2"; shift 2 ;;
    --sycl-tla)            require_arg_value "$1" "$#" "${2:-}"; SYCL_TLA_DIR="$2"; shift 2 ;;
    --skip-sycl-tla-patch) SKIP_SYCL_TLA_PATCH=1; shift ;;
    --jobs)                require_arg_value "$1" "$#" "${2:-}"; JOBS="$2"; shift 2 ;;
    --oneapi-ver)          require_arg_value "$1" "$#" "${2:-}"; ONEAPI_VER="$2"; shift 2 ;;
    --ocloc)               require_arg_value "$1" "$#" "${2:-}"; OCLOC_DEVICE="$2"; shift 2 ;;
    --force-g31)           FORCE_G31=1; shift ;;
    -h|--help)             usage; exit 0 ;;
    *)                     usage_error "Unknown arg: $1" ;;
  esac
done

if [[ "$OCLOC_DEVICE" == "bmg-g31" && "$FORCE_G31" -ne 1 ]]; then
  echo "ERROR: refusing OMNI_XPU_OCLOC_DEVICE=bmg-g31 (Arc Pro B70). Arc Pro B65 is bmg-g21." >&2
  echo "Pass --force-g31 only if you intentionally target B70." >&2
  exit 1
fi

PATCH_FILE="$REPO_ROOT/patches/omni_xpu_kernel/0001-b65-device-and-torch215-216.patch"
TLA_PATCH="$REPO_ROOT/patches/sycl-tla/sycl-tla-fmha-b70.patch"

require_cmd git patch cmake ninja
require_executable "$PYTHON_BIN"
require_file "$ONEAPI_SETVARS"
require_file "$PATCH_FILE"
if [[ "$SKIP_SYCL_TLA_PATCH" -eq 0 ]]; then
  require_file "$TLA_PATCH"
fi
if [[ -n "$SRC_DIR" ]]; then
  require_dir "$SRC_DIR"
fi
if [[ -n "$SYCL_TLA_DIR" ]]; then
  require_dir "$SYCL_TLA_DIR"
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

if [[ -z "$SYCL_TLA_DIR" ]]; then
  SYCL_TLA_DIR="$WORK_DIR/sycl-tla"
  if [[ ! -d "$SYCL_TLA_DIR/.git" ]]; then
    echo "Cloning intel/sycl-tla into $SYCL_TLA_DIR ..."
    git clone "$SYCL_TLA_REPO" "$SYCL_TLA_DIR"
  fi
  git -C "$SYCL_TLA_DIR" checkout -f "$SYCL_TLA_REV"
fi

if [[ "$SKIP_SYCL_TLA_PATCH" -eq 0 ]]; then
  echo "Applying sycl-tla FMHA optimization patch: $TLA_PATCH"
  patch -d "$SYCL_TLA_DIR" -p1 --no-backup-if-mismatch < "$TLA_PATCH"
fi

echo "Applying B65 + torch 2.15/2.16 patch: $PATCH_FILE"
patch -d "$SRC_DIR" -p1 < "$PATCH_FILE"

VENV_LIB="$(dirname "$(dirname "$PYTHON_BIN")")/lib"
set +u
# shellcheck disable=SC1090
source "$ONEAPI_SETVARS" --force --config=/dev/null 2>/dev/null || source "$ONEAPI_SETVARS" --force
if [[ -f "/opt/intel/oneapi/compiler/$ONEAPI_VER/env/vars.sh" ]]; then
  # shellcheck disable=SC1090
  source "/opt/intel/oneapi/compiler/$ONEAPI_VER/env/vars.sh" --force
fi
export LD_LIBRARY_PATH="${VENV_LIB}:${LD_LIBRARY_PATH:-}"
set -u

export OMNI_XPU_DEVICE=bmg
export OMNI_XPU_OCLOC_DEVICE="$OCLOC_DEVICE"
export OMNI_XPU_REQUIRE_CUTE=1
export CUTLASS_SYCL_ROOT="$SYCL_TLA_DIR"
export OMNI_BUILD_JOBS="$JOBS"
export MAX_JOBS="$JOBS"

echo "=== Build config ==="
echo "  PYTHON_BIN            = $PYTHON_BIN"
echo "  OMNI_XPU_DEVICE       = $OMNI_XPU_DEVICE"
echo "  OMNI_XPU_OCLOC_DEVICE = $OMNI_XPU_OCLOC_DEVICE"
echo "  OMNI_XPU_REQUIRE_CUTE = $OMNI_XPU_REQUIRE_CUTE"
echo "  CUTLASS_SYCL_ROOT     = $CUTLASS_SYCL_ROOT"
echo "  OMNI_BUILD_JOBS       = $OMNI_BUILD_JOBS"
echo "  SRC_DIR               = $SRC_DIR"
echo "  DIST_DIR              = $DIST_DIR"
require_cmd icpx ocloc
icpx --version | head -1

echo
echo "Building wheel (isolated; does NOT touch /ai/comfyui/venv)..."
(
  cd "$SRC_DIR"
  CODEBUDDY_SAFE_DELETE_ENABLED=0 "$PYTHON_BIN" -m pip wheel . --no-build-isolation --no-deps --wheel-dir "$DIST_DIR"
)

echo
echo "=== Built artifacts ==="
ls -lh "$DIST_DIR"/*.whl
echo
echo "REMINDER: After installing into a TEST venv, verify libdnnl.so.3 symlink:"
echo "  ln -sfn omni-native/libdnnl.so.3.11 <test-venv>/lib/libdnnl.so.3"
echo "  ln -sfn omni-native/libdnnl.so.3.11 <test-venv>/lib/libdnnl.so"
echo "  CODEBUDDY_SAFE_DELETE_ENABLED=0 <test-venv>/bin/python -m pip install --no-deps --force-reinstall $DIST_DIR/omni_xpu_kernel-*.whl"
