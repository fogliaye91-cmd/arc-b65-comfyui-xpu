#!/usr/bin/env bash
# Safely apply or rollback the merged ComfyUI-OmniXPU Python overlay.
# NEVER modifies anything unless explicitly invoked without --dry-run.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OVERLAY_DIR="$REPO_ROOT/overlays/ComfyUI-OmniXPU"
BACKUP_ROOT="$REPO_ROOT/backups"

TARGET_COMFY="${COMFYUI_ROOT:-${COMFY_DIR:-}}"
DRY_RUN=0
ROLLBACK_DIR=""

usage() {
  cat <<EOF
Usage:
  $(basename "$0") [--target <ComfyUI-dir>] [--dry-run]
  $(basename "$0") [--target <ComfyUI-dir>] --rollback <backup-dir>

Options:
  --target <dir>     Target ComfyUI root (default: \$COMFYUI_ROOT, \$COMFY_DIR, or auto-detected local ComfyUI dir)
  --dry-run          Print what would change without modifying any files
  --rollback <dir>   Restore ComfyUI-OmniXPU files from a previous backup directory
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --target)   TARGET_COMFY="$2"; shift 2 ;;
    --dry-run)  DRY_RUN=1; shift ;;
    --rollback) ROLLBACK_DIR="$2"; shift 2 ;;
    -h|--help)  usage; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; usage; exit 2 ;;
  esac
done

if [[ -z "$TARGET_COMFY" ]]; then
  for candidate in "$PWD/ComfyUI" "$REPO_ROOT/../ComfyUI" "$HOME/ComfyUI"; do
    if [[ -d "$candidate/custom_nodes/ComfyUI-OmniXPU" ]]; then
      TARGET_COMFY="$candidate"
      break
    fi
  done
fi
if [[ -z "$TARGET_COMFY" ]]; then
  for candidate in "$PWD/ComfyUI" "$REPO_ROOT/../ComfyUI" "$HOME/ComfyUI"; do
    if [[ -d "$candidate" ]]; then
      TARGET_COMFY="$candidate"
      break
    fi
  done
fi

if [[ -z "$TARGET_COMFY" || ! -d "$TARGET_COMFY" ]]; then
  echo "ERROR: Target ComfyUI directory not found${TARGET_COMFY:+: $TARGET_COMFY}." >&2
  echo "Pass --target <ComfyUI-dir> or set COMFYUI_ROOT / COMFY_DIR." >&2
  exit 1
fi

DEST_OMNI="$TARGET_COMFY/custom_nodes/ComfyUI-OmniXPU"
if [[ ! -d "$DEST_OMNI" ]]; then
  echo "ERROR: Target ComfyUI-OmniXPU not found: $DEST_OMNI" >&2
  echo "Pass --target <ComfyUI-dir> or set COMFYUI_ROOT / COMFY_DIR pointing to a ComfyUI install with ComfyUI-OmniXPU." >&2
  exit 1
fi

if [[ -n "$ROLLBACK_DIR" ]]; then
  if [[ ! -d "$ROLLBACK_DIR" ]]; then
    echo "ERROR: Backup dir not found: $ROLLBACK_DIR" >&2
    exit 1
  fi
  echo "Rolling back $DEST_OMNI from $ROLLBACK_DIR ..."
  if [[ "$DRY_RUN" -eq 1 ]]; then
    rsync -avn "$ROLLBACK_DIR/" "$DEST_OMNI/"
    exit 0
  fi
  # Remove overlay-only files that were not present in the backup
  for f in h3_adaln_fused.py h3_block_fused.py music3_glu_fused.py music3_rope_dense.py \
           music3_window_batch.py xpu_int8_compute.py xpu_interrupt_lookahead.py \
           xpu_pinned_memory.py xpu_sdpa_tiny_kv.py; do
    if [[ ! -f "$ROLLBACK_DIR/fixes/$f" && -f "$DEST_OMNI/fixes/$f" ]]; then
      rm -v "$DEST_OMNI/fixes/$f"
    fi
  done
  cp -av "$ROLLBACK_DIR/." "$DEST_OMNI/"
  echo "Rollback complete."
  exit 0
fi

STAMP="$(date +%Y%m%d-%H%M%S)"
BK="$BACKUP_ROOT/omnixpu-$STAMP"

FILES=(
  "__init__.py"
  "adapters/attention.py"
  "adapters/norm.py"
  "nodes/diagnostics.py"
  "fixes/__init__.py"
  "fixes/h3_adaln_fused.py"
  "fixes/h3_block_fused.py"
  "fixes/legacy_interpolate.py"
  "fixes/legacy_median.py"
  "fixes/music3_glu_fused.py"
  "fixes/music3_rope_dense.py"
  "fixes/music3_window_batch.py"
  "fixes/seedvr_ada.py"
  "fixes/xpu_int8_compute.py"
  "fixes/xpu_interrupt_lookahead.py"
  "fixes/xpu_pinned_memory.py"
  "fixes/xpu_sdpa_tiny_kv.py"
)

echo "Target : $DEST_OMNI"
echo "Overlay: $OVERLAY_DIR"
echo "Backup : $BK"
echo "Mode   : $([[ $DRY_RUN -eq 1 ]] && echo DRY-RUN || echo APPLY)"
echo

for rel in "${FILES[@]}"; do
  src="$OVERLAY_DIR/$rel"
  dst="$DEST_OMNI/$rel"
  if [[ ! -f "$src" ]]; then
    echo "ERROR: missing overlay file: $src" >&2
    exit 1
  fi
  if [[ ! -f "$dst" ]]; then
    echo "  [NEW]    $rel"
  elif ! cmp -s "$src" "$dst"; then
    echo "  [UPDATE] $rel"
  else
    echo "  [SAME]   $rel"
  fi
done

if [[ "$DRY_RUN" -eq 1 ]]; then
  echo
  echo "Dry-run finished. No files modified."
  exit 0
fi

mkdir -p "$BK"
for rel in "${FILES[@]}"; do
  dst="$DEST_OMNI/$rel"
  if [[ -f "$dst" ]]; then
    mkdir -p "$BK/$(dirname "$rel")"
    cp -a "$dst" "$BK/$rel"
  fi
done
echo
echo "Backed up existing files to: $BK"

for rel in "${FILES[@]}"; do
  mkdir -p "$DEST_OMNI/$(dirname "$rel")"
  cp -a "$OVERLAY_DIR/$rel" "$DEST_OMNI/$rel"
done

echo "Applied overlay successfully."
echo "Rollback command:"
echo "  $0 --target \"$TARGET_COMFY\" --rollback \"$BK\""
