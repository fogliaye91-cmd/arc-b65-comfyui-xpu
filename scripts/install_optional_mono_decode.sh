#!/usr/bin/env bash
# Optional plugin helper: comfy-mono-decode-xpu (ONLY helps Qwen3.5-9B W4A8 decode).
# Clones into a target ComfyUI's custom_nodes/ (does NOT touch /ai/comfyui unless passed).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib/common.sh disable=SC1091
source "$SCRIPT_DIR/lib/common.sh"

REPO_URL="${MONO_DECODE_REPO:-https://github.com/xiangyuT/comfy-mono-decode-xpu.git}"

usage() {
  cat <<EOF
Usage: $(basename "$0") <target-ComfyUI-dir>

NOTE:
  - Per IntelGpu-ComfyUI-Collection 20261227 guide, comfy-mono-decode-xpu ONLY
    accelerates Qwen3.5-9B W4A8 decode (zero gain for H3 / Qwen-Image / Krea-2 / Music 3).
  - It is a custom node plugin (no provider.json, no UI nodes).
  - Disable anytime with: MONO_DECODE_XPU=0
  - On Linux + Python 3.14 + torch 2.15, verify compilation succeeds and check logs for:
      [mono_decode_xpu] w4a8 linear installed=True
      [mono_decode_xpu] rotate+quant installed=1
      [mono_decode_xpu] mono_mlp installed=True
      [mono_decode_xpu] layer installed=True
EOF
}

case "${1:-}" in
  ""|-h|--help)
    usage
    exit 0
    ;;
  -*)
    usage_error "Unknown option: $1"
    ;;
esac

if [[ $# -gt 1 ]]; then
  usage_error "Unexpected extra arguments: ${*:2}"
fi

TARGET_COMFY="$1"
DEST="$TARGET_COMFY/custom_nodes/comfy-mono-decode-xpu"

require_cmd git
require_dir "$TARGET_COMFY/custom_nodes"

if [[ -d "$DEST" ]]; then
  echo "Already exists: $DEST"
  exit 0
fi

git clone --depth 1 "$REPO_URL" "$DEST"
echo "Cloned into $DEST. Restart the target test instance with MONO_DECODE_XPU=1 to build/test."
