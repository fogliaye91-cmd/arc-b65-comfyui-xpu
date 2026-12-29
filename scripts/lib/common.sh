# shellcheck shell=bash
# Shared defensive helpers for argument validation and upfront prechecks.
# Dependency-free: uses only POSIX/bash built-ins (command -v, [[ ... ]], printf).

die() {
  printf 'ERROR: %s\n' "$*" >&2
  exit 1
}

usage_error() {
  printf 'ERROR: %s\n' "$*" >&2
  if declare -F usage >/dev/null 2>&1; then
    usage >&2
  fi
  exit 2
}

require_arg_value() {
  local opt="$1"
  local argc="$2"
  if [[ "$argc" -lt 2 ]] || { [[ $# -ge 3 ]] && [[ -z "${3:-}" ]]; }; then
    usage_error "Option $opt requires a value"
  fi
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

require_file() {
  local path="$1"
  local label="${2:-$1}"
  if [[ -z "$path" || ! -f "$path" ]]; then
    die "Missing required file: $label"
  fi
}

require_dir() {
  local path="$1"
  local label="${2:-$1}"
  if [[ -z "$path" || ! -d "$path" ]]; then
    die "Missing required directory: $label"
  fi
}
