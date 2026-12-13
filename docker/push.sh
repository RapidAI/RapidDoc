#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
repo=${IMAGE_REPO:-hzkitty/rapid-doc}
version=$(sed -n 's/^__version__ = "\([^"]*\)".*/\1/p' rapid_doc/version.py)
case "${1:-all}" in
    cpu|gpu|all) ;;
    *) echo "usage: $0 [cpu|gpu|all]" >&2; exit 2 ;;
esac
if [ "${1:-all}" != gpu ]; then
    docker buildx build --platform linux/amd64,linux/arm64 -f docker/Dockerfile \
        -t "$repo:${version:?}" --push .
    docker buildx imagetools inspect "$repo:$version"
fi
if [ "${1:-all}" != cpu ]; then
    docker buildx build --platform linux/amd64 -f docker/DockerfileGPU \
        -t "$repo:${version:?}-gpu" --push .
fi
