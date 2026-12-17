#!/bin/bash
set -euo pipefail
base="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
if [[ "$(uname -s)" != Darwin || "$(sysctl -n hw.optional.x86_64 2>/dev/null || true)" != 1 || "$(sysctl -n sysctl.proc_translated 2>/dev/null || true)" == 1 ]]; then
    printf '%s\n' 'Эта сборка предназначена для Mac с процессором Intel.' >&2
    exit 1
fi
export XDG_DATA_HOME="${XDG_DATA_HOME:-$HOME/Library/Application Support}"
cd "$base/app"
exec "$base/runtime/bin/python3.13" -E -s -B -X utf8 "$base/app/macos_intel_entry.py" "$@"
