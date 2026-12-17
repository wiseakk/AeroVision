#!/usr/bin/env bash
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
target="${1:-$root/models}"
mkdir -p -- "$target"
target="$(cd -- "$target" && pwd)"
staging="$(mktemp -d "$target/.fetch.XXXXXXXX")"
trap 'rm -rf -- "$staging"' EXIT

# macOS ships shasum; neither hashes nor their verification need Homebrew.
if [[ "$OSTYPE" == darwin* ]]; then
    checksum=(/usr/bin/shasum -a 256 -c -)
elif command -v sha256sum >/dev/null; then
    checksum=(sha256sum -c -)
elif command -v shasum >/dev/null; then
    checksum=(shasum -a 256 -c -)
else
    printf '%s\n' 'No SHA-256 checker (sha256sum or shasum).' >&2
    exit 1
fi

fetch() {
    local url="$1" name="$2" hash="$3"
    if (cd "$target" && printf '%s  %s\n' "$hash" "$name" | "${checksum[@]}") >/dev/null 2>&1; then
        printf '%s уже проверен\n' "$name"
        return
    fi
    curl --fail --location --silent --show-error --retry 2 --connect-timeout 15 --max-time 300 \
        --output "$staging/$name" "$url"
    (cd "$staging" && printf '%s  %s\n' "$hash" "$name" | "${checksum[@]}")
    mv -f -- "$staging/$name" "$target/$name"
}

yolox=https://huggingface.co/faisalthaheem/open-lpr-models
yolox_revision=aed0df35ec2891c5a90437041ebeadb592cc516b
paddle=https://huggingface.co/PaddlePaddle/eslav_PP-OCRv5_mobile_rec_onnx
paddle_revision=9a32171fc5718746875e1a261818884517975013

fetch "$yolox/resolve/$yolox_revision/onnx/plate_yolox_tiny_640.onnx" plate_yolox_tiny_640.onnx e5350bb2152eb44fa129b2438d1e39bbbf3c27accfe51cd893ce6e17d028d0b9
fetch "$yolox/raw/$yolox_revision/NOTICE" YOLOX-NOTICE.txt 8fe7b8450e295ba3a1aae6359cee0cbe69142d2a8b8a395b4ddfb28ad8154fd2
fetch "$yolox/raw/$yolox_revision/LICENSE" YOLOX-LICENSE.txt c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4
fetch "$paddle/resolve/$paddle_revision/inference.onnx" eslav.onnx b3018ef2b09a0250b6e0c8e871c927098363e5fd4df890cc68e8358eb0aaf1bd
fetch "$paddle/resolve/$paddle_revision/inference.yml" eslav.yml 025039bac23eb4a308efcefa4d58eab3af440767815c6ba6938468bf6353ee5a
