#!/usr/bin/env bash
# Optional local CPU build for Linux x86_64 with glibc. Run after install.sh.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
[[ "$(uname -sm)" == "Linux x86_64" ]]
mkdir -p dist
work="$(mktemp -d)"
trap 'rm -rf -- "$work"' EXIT
app="$work/AeroVision"
mkdir -p "$app"
uv python install --no-bin --install-dir "$work/python" 3.14.10
mv "$work/python/cpython-3.14.10-linux-x86_64-gnu" "$app/runtime"
lib="$app/runtime/lib/python3.14/site-packages"
rm -rf -- "$lib/pip" "$lib"/pip-*.dist-info "$app/runtime/lib/python3.14/ensurepip"
find "$app/runtime/bin" -mindepth 1 ! -name 'python3.14' -delete
uv pip install --python "$app/runtime/bin/python3.14" --target "$lib" --only-binary=:all: -r requirements/cpu.txt
.venv/bin/python - "$app" "$lib" <<'PY'
from pathlib import Path
import sys
from scripts.windows_build import stage, stage_capture_runtime, trim_wheels

stage(Path(sys.argv[1]) / "app", "requirements/cpu.txt")
trim_wheels(Path(sys.argv[2]))
stage_capture_runtime(Path(sys.argv[1]) / "runtime")
PY
find "$app/runtime" -type d -name __pycache__ -prune -exec rm -rf -- {} +
cat > "$app/AeroVision.sh" <<'LAUNCH'
#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/app"
exec ../runtime/bin/python3.14 -E -s -B -X utf8 -m aerovision.portable "$@"
LAUNCH
chmod +x "$app/AeroVision.sh"
cat > "$app/README.txt" <<'TXT'
AeroVision 0.8 CPU • Linux x86_64, glibc. Проверено на CachyOS.
Запуск в терминале из распакованной папки — ./AeroVision.sh
Завершение — Enter. Данные — $XDG_DATA_HOME/AeroVision/data
(по умолчанию ~/.local/share/AeroVision/data). Лицензии — app/THIRD_PARTY.md,
runtime/lib/python3.14/LICENSE.txt и runtime/lib/python3.14/site-packages.
Используйте только согласованные учебные материалы. USB FPV — NOT RUN.
TXT
archive=dist/AeroVision-0.8-Linux-x64-CPU-Portable.tar.gz
tar -C "$work" -czf "$archive" AeroVision
target="$work/Проверка Linux"
mkdir -p "$target"
tar -C "$target" -xzf "$archive"
.venv/bin/python -m scripts.windows_smoke "$target/AeroVision"
sha256sum "$archive"
