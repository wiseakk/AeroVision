#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

edition=cpu
fetch_models=true
for argument in "$@"; do
    case "$argument" in
        --cuda) edition=cuda ;;
        --without-models) fetch_models=false ;;
        -h|--help)
            printf '%s\n' 'Использование: ./scripts/install.sh [--cuda] [--without-models]'
            exit 0 ;;
        *) printf 'Неизвестный параметр: %s\n' "$argument" >&2; exit 2 ;;
    esac
done
if ! command -v uv >/dev/null || ! command -v curl >/dev/null; then
    printf '%s\n' 'Требуются uv и curl. В Arch Linux: sudo pacman -S --needed uv curl' >&2
    exit 1
fi

export UV_CACHE_DIR="${UV_CACHE_DIR:-$PWD/.cache/uv}"
python_version=3.14.10
if [[ ! -x .venv/bin/python ]]; then
    uv venv --python "$python_version" .venv
fi
if [[ "$(.venv/bin/python -V)" != "Python $python_version" ]]; then
    printf 'Для установки требуется Python %s. Выберите для AeroVision отдельное окружение .venv.\n' "$python_version" >&2
    exit 1
fi
uv pip sync --python .venv/bin/python --only-binary=:all: "requirements/$edition.txt"
uv pip check --python .venv/bin/python
if [[ "$fetch_models" == true ]]; then
    model_dir="$(.venv/bin/python -c 'from aerovision.config import Settings; print(Settings.load().model_dir)')"
    ./scripts/fetch_models.sh "$model_dir"
fi
printf '%s\n' 'Установка завершена. Запуск: ./scripts/run.sh'
