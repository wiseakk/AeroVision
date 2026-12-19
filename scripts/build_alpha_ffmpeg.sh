#!/usr/bin/env bash
# Build the audited Linux/macOS/Windows capture binary with no external codec libraries.
set -euo pipefail
version=7.1.3
hash=f0bf043299db9e3caacb435a712fc541fbb07df613c4b893e8b77e67baf3adbe
host="$(uname -s)"
platform_flags=()
case "$host" in
  Linux) device=v4l2; binary=ffmpeg ;;
  Darwin) device=avfoundation; binary=ffmpeg; platform_flags=(--enable-avfoundation) ;;
  MINGW*|UCRT*) device=dshow; binary=ffmpeg.exe; platform_flags=(--extra-ldflags=-static) ;;
  *) echo "Unsupported build host: $host" >&2; exit 1 ;;
esac
[[ "$(uname -m)" == x86_64 ]]
mkdir -p .alpha-ffmpeg
output="$(cd .alpha-ffmpeg && pwd -P)"
archive="ffmpeg-$version.tar.xz"
work="$(mktemp -d)"
trap 'rm -rf -- "$work"' EXIT
cd "$work"
curl --fail --location --silent --show-error --retry 2 "https://ffmpeg.org/releases/$archive" -o "$archive"
if [[ "$host" == Darwin ]]; then
  printf '%s  %s\n' "$hash" "$archive" | /usr/bin/shasum -a 256 -c -
elif command -v sha256sum >/dev/null; then
  printf '%s  %s\n' "$hash" "$archive" | sha256sum -c -
else
  printf '%s  %s\n' "$hash" "$archive" | shasum -a 256 -c -
fi
tar -xf "$archive"
cd "ffmpeg-$version"
flags=(--disable-autodetect --disable-shared --enable-static --disable-network
       --disable-doc --disable-debug --disable-ffprobe --disable-ffplay --disable-x86asm
       --disable-everything --enable-protocol=pipe --enable-protocol=file
       "--enable-indev=$device" --enable-decoder=rawvideo,mjpeg --enable-parser=mjpeg
       --enable-demuxer=rawvideo --enable-muxer=rawvideo --enable-encoder=rawvideo
       --enable-filter=format,scale,pad --enable-swscale)
./configure "${flags[@]}" "${platform_flags[@]}"
make -j 4
devices="$("./$binary" -hide_banner -nostdin -devices)"
printf '%s\n' "$devices"
grep -Eq "^[[:space:]]*D[[:space:]]+([[:alnum:]_]+,)*$device(,|[[:space:]])" <<< "$devices"
install -m 755 "$binary" "$output/$binary"
mkdir -p "$output/ffmpeg-source"
cp "../$archive" COPYING.LGPLv2.1 LICENSE.md "$output/ffmpeg-source/"
printf '%s\n' 'FFmpeg is provided under LGPL 2.1 or later. This runtime carries the exact corresponding unmodified upstream source and build configuration; you may rebuild or replace the separate executable.' > "$output/ffmpeg-source/NOTICE.txt"
printf '%q ' ./configure "${flags[@]}" "${platform_flags[@]}" > "$output/ffmpeg-source/CONFIGURE.txt"
printf '\nmake -j 4\n' >> "$output/ffmpeg-source/CONFIGURE.txt"
