#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export UV_CACHE_DIR="${UV_CACHE_DIR:-$PWD/.cache/uv}"
python_version=3.14.10
if [[ ! -x .venv-train/bin/python ]]; then
    uv venv --python "$python_version" .venv-train
fi
if [[ "$(.venv-train/bin/python -V)" != "Python $python_version" ]]; then
    printf 'Для .venv-train требуется Python %s.\n' "$python_version" >&2
    exit 1
fi
uv pip sync --python .venv-train/bin/python --only-binary=:all: requirements/train.txt
uv pip check --python .venv-train/bin/python
