#!/bin/bash
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
cd "$root"
[[ "$(uname -sm)" == "Darwin x86_64" ]]
work="$(mktemp -d)"
trap 'rm -rf -- "$work"' EXIT
package="$work/AeroVision"
mkdir -p "$package/runtime" dist
archive=dist/AeroVision-0.8.0-macOS-Intel-CPU-Portable.zip
[[ ! -e "$archive" ]] || { echo "Refusing to overwrite $archive" >&2; exit 1; }

url='https://github.com/astral-sh/python-build-standalone/releases/download/20261210/cpython-3.13.18%2B20261210-x86_64-apple-darwin-install_only.tar.gz'
hash='0507f9185a86ce1178326d63eb55464fc042e27fcdcafab3c0cbbcb3d9adf5b4'
curl --fail --location --silent --show-error --retry 2 "$url" -o "$work/python.tar.gz"
printf '%s  %s\n' "$hash" "$work/python.tar.gz" | shasum -a 256 -c -
tar -xzf "$work/python.tar.gz" --strip-components=1 -C "$package/runtime"
py="$package/runtime/bin/python3.13"
"$py" -I -c 'import platform, sys; assert platform.machine() == "x86_64"; assert sys.version_info[:3] == (3, 13, 18)'
"$py" -I -m pip --isolated install --disable-pip-version-check --no-compile --require-hashes --only-binary=:all: -r requirements/macos-intel.txt
"$py" -I -m pip --isolated check

# fetch_models.sh uses GNU sha256sum and mktemp.
PATH="$(brew --prefix coreutils)/libexec/gnubin:$PATH" bash scripts/fetch_models.sh
"$py" -E -s -B - "$package/app" <<'PY'
from pathlib import Path
import shutil
import sys
from scripts.windows_build import manifest, stage

app = Path(sys.argv[1])
stage(app, "requirements/macos-intel.txt")
shutil.copyfile("packaging/macos-intel/entry.py", app / "macos_intel_entry.py")
(app / "SHA256SUMS.txt").unlink()
manifest(app, (path for path in app.rglob("*") if path.is_file()))
PY

install -m 755 packaging/macos-intel/AeroVision.command "$package/AeroVision.command"
install -m 755 packaging/macos-intel/AeroVision.sh "$package/AeroVision.sh"
cp docs/MACOS_INTEL.md "$package/README.md"
ditto -c -k --keepParent "$package" "$root/$archive"
(cd dist && shasum -a 256 "${archive##*/}" > SHA256SUMS.txt)
