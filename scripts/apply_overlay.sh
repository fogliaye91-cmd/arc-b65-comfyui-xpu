#!/usr/bin/env bash
# Safely apply or rollback the merged ComfyUI-OmniXPU Python overlay.
# NEVER modifies anything unless explicitly invoked without --dry-run.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib/common.sh disable=SC1091
source "$SCRIPT_DIR/lib/common.sh"

REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
OVERLAY_DIR="$REPO_ROOT/overlays/ComfyUI-OmniXPU"
BACKUP_ROOT="$REPO_ROOT/backups"

TARGET_COMFY="${COMFYUI_ROOT:-${COMFY_DIR:-}}"
DRY_RUN=0
ROLLBACK_DIR=""

usage() {
  cat <<EOF
Usage:
  $(basename "$0") [--target <ComfyUI-dir>] [--dry-run]
  $(basename "$0") [--target <ComfyUI-dir>] [--dry-run] --rollback <backup-dir>

Options:
  --target <dir>     Target ComfyUI root (default: \$COMFYUI_ROOT, \$COMFY_DIR, or auto-detected local ComfyUI dir)
  --dry-run          Print what would change without modifying any files
  --rollback <dir>   Restore ComfyUI-OmniXPU files from a previous backup directory
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --target)   require_arg_value "$1" "$#" "${2:-}"; TARGET_COMFY="$2"; shift 2 ;;
    --dry-run)  DRY_RUN=1; shift ;;
    --rollback) require_arg_value "$1" "$#" "${2:-}"; ROLLBACK_DIR="$2"; shift 2 ;;
    -h|--help)  usage; exit 0 ;;
    *) usage_error "Unknown argument: $1" ;;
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
require_dir "$DEST_OMNI" "Target ComfyUI-OmniXPU ($DEST_OMNI) — pass --target <ComfyUI-dir> or set COMFYUI_ROOT / COMFY_DIR"

MANIFEST_NAME=".overlay-manifest"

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

if [[ -n "$ROLLBACK_DIR" ]]; then
  require_dir "$ROLLBACK_DIR" "Backup dir ($ROLLBACK_DIR)"
  if [[ "$DRY_RUN" -ne 1 ]]; then
    require_cmd cp rm
  fi

  ROLLBACK_FILES=()
  if [[ -f "$ROLLBACK_DIR/$MANIFEST_NAME" ]]; then
    while IFS= read -r rel || [[ -n "$rel" ]]; do
      if [[ -n "$rel" ]]; then
        ROLLBACK_FILES+=("$rel")
      fi
    done < "$ROLLBACK_DIR/$MANIFEST_NAME"
  else
    ROLLBACK_FILES=("${FILES[@]}")
  fi

  echo "Target  : $DEST_OMNI"
  echo "Backup  : $ROLLBACK_DIR"
  echo "Mode    : $([[ $DRY_RUN -eq 1 ]] && echo DRY-RUN || echo ROLLBACK)"
  echo

  for rel in "${ROLLBACK_FILES[@]}"; do
    src="$ROLLBACK_DIR/$rel"
    dst="$DEST_OMNI/$rel"
    if [[ -f "$src" ]]; then
      echo "  [RESTORE] $rel"
      if [[ "$DRY_RUN" -ne 1 ]]; then
        mkdir -p "$(dirname "$dst")"
        cp -a "$src" "$dst"
      fi
    elif [[ -f "$dst" ]]; then
      echo "  [REMOVE]  $rel"
      if [[ "$DRY_RUN" -ne 1 ]]; then
        rm -f "$dst"
      fi
    fi
  done

  echo
  if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "Dry-run finished. No files modified."
  else
    echo "Rollback complete."
  fi
  exit 0
fi

require_cmd cmp cp
require_dir "$OVERLAY_DIR" "Overlay dir ($OVERLAY_DIR)"

STAMP="$(date +%Y%m%d-%H%M%S)"
BK="$BACKUP_ROOT/omnixpu-$STAMP"

echo "Target : $DEST_OMNI"
echo "Overlay: $OVERLAY_DIR"
echo "Backup : $BK"
echo "Mode   : $([[ $DRY_RUN -eq 1 ]] && echo DRY-RUN || echo APPLY)"
echo

for rel in "${FILES[@]}"; do
  src="$OVERLAY_DIR/$rel"
  dst="$DEST_OMNI/$rel"
  require_file "$src" "Overlay file ($src)"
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
printf '%s\n' "${FILES[@]}" > "$BK/$MANIFEST_NAME"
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
