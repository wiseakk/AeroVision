#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
if [[ ! -x .venv/bin/python ]]; then
    printf '%s\n' 'Подготовьте окружение командой ./scripts/install.sh.' >&2
    exit 1
fi
export OPENCV_IO_MAX_IMAGE_PIXELS=16777216
exec .venv/bin/python -m aerovision serve "$@"
