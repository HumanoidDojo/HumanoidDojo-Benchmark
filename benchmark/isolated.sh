#!/bin/bash
set -euo pipefail
base=$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
mode=${1:-verify}
case "$mode" in verify|verify-scenes|verify-numbering|score|data|scene) ;; *) echo 'usage: isolated.sh [verify|verify-scenes|verify-numbering|score|data|scene] [output-directory]' >&2; exit 2;; esac
out=${2:-"$base/../reports"}
mkdir -p -- "$out"
out=$(CDPATH= cd -- "$out" && pwd -P)
case "$out/" in "$base/"*) echo 'Output must be outside the immutable bundle' >&2; exit 2;; esac
IFS= read -r image < "$base/runtime/image.txt"
# Never forward Python/Conda paths, home directories, caches, SSH agents or GPUs.
exec /usr/bin/docker --context default run --rm --pull never --network none --read-only \
 --cap-drop ALL --security-opt no-new-privileges --pids-limit 256 --memory 8g --cpus 4 \
 --user "$(id -u):$(id -g)" --tmpfs /tmp:rw,exec,nosuid,size=4g,mode=1777 \
 --mount "type=bind,src=$base,dst=/bundle,readonly" \
 --mount "type=bind,src=$out,dst=/output" \
 --workdir /tmp --env HOME=/tmp/home --env PYTHONNOUSERSITE=1 --env PYTHONDONTWRITEBYTECODE=1 \
 "$image" python -I -B /bundle/tools/bootstrap.py "$mode"
