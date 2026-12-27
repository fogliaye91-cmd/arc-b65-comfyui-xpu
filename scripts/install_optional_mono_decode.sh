#!/usr/bin/env bash
# Optional plugin helper: comfy-mono-decode-xpu (ONLY helps Qwen3.5-9B W4A8 decode).
# Clones into a target ComfyUI's custom_nodes/ (does NOT touch /ai/comfyui unless passed).
set -euo pipefail

TARGET_COMFY="${1:-}"
REPO_URL="${MONO_DECODE_REPO:-https://github.com/xiangyuT/comfy-mono-decode-xpu.git}"

if [[ -z "$TARGET_COMFY" ]]; then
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
  exit 0
fi

DEST="$TARGET_COMFY/custom_nodes/comfy-mono-decode-xpu"
if [[ ! -d "$TARGET_COMFY/custom_nodes" ]]; then
  echo "ERROR: $TARGET_COMFY/custom_nodes does not exist" >&2
  exit 1
fi
if [[ -d "$DEST" ]]; then
  echo "Already exists: $DEST"
  exit 0
fi

git clone --depth 1 "$REPO_URL" "$DEST"
echo "Cloned into $DEST. Restart the target test instance with MONO_DECODE_XPU=1 to build/test."
