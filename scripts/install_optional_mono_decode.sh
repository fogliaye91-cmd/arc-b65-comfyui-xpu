#!/usr/bin/env bash
# Optional plugin helper: comfy-mono-decode-xpu (ONLY helps Qwen3.5-9B W4A8 decode).
# Clones into a target ComfyUI's custom_nodes/ (does NOT touch /ai/comfyui unless passed).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib/common.sh disable=SC1091
source "$SCRIPT_DIR/lib/common.sh"

REPO_URL="${MONO_DECODE_REPO:-https://github.com/xiangyuT/comfy-mono-decode-xpu.git}"
MONO_DECODE_REV="${MONO_DECODE_REV:-5dee673ed9b25683048c31c83c200754da768bd2}"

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
  "")
    usage_error "Missing required <target-ComfyUI-dir> argument"
    ;;
  -h|--help)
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

if [[ ! "$MONO_DECODE_REV" =~ ^[0-9a-f]{40}$ ]]; then
  echo "ERROR: MONO_DECODE_REV must be a full 40-character lowercase hex commit SHA (got: '$MONO_DECODE_REV')" >&2
  exit 1
fi

TMP_DIR="$(mktemp -d "$TARGET_COMFY/custom_nodes/.comfy-mono-decode-xpu.tmp.XXXXXX")"
cleanup() {
  if [[ -n "${TMP_DIR:-}" && -d "$TMP_DIR" ]]; then
    rm -rf "$TMP_DIR"
  fi
}
trap cleanup EXIT

git init "$TMP_DIR"
git -C "$TMP_DIR" remote add origin "$REPO_URL"
if ! git -C "$TMP_DIR" fetch --depth 1 origin "$MONO_DECODE_REV"; then
  git -C "$TMP_DIR" fetch origin
fi
git -C "$TMP_DIR" checkout -f --detach "$MONO_DECODE_REV"

ACTUAL_REV="$(git -C "$TMP_DIR" rev-parse HEAD)"
if [[ "$ACTUAL_REV" != "$MONO_DECODE_REV" ]]; then
  echo "ERROR: cloned HEAD ($ACTUAL_REV) does not match expected MONO_DECODE_REV ($MONO_DECODE_REV)" >&2
  exit 1
fi

chmod 755 "$TMP_DIR"
mv "$TMP_DIR" "$DEST"
TMP_DIR=""
echo "Cloned pinned commit $MONO_DECODE_REV into $DEST. Restart the target test instance with MONO_DECODE_XPU=1 to build/test."
