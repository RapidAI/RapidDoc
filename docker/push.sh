#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
repo=${IMAGE_REPO:-hzkitty/rapid-doc}
version=$(sed -n 's/^__version__ = "\([^"]*\)".*/\1/p' rapid_doc/version.py)
case "${1:-auto}" in
    auto|gpu|all) ;;
    *) echo "usage: $0 [auto|gpu|all]" >&2; exit 2 ;;
esac
if [ "${1:-auto}" != gpu ]; then
    image="$repo:${version:?}"
    verify_auto() (
        set -eu
        arch=$1
        container=$(docker run -d --network none --platform "linux/$arch" "$image-$arch")
        trap 'docker rm -f "$container" >/dev/null' EXIT
        docker cp demo/pdfs/示例1-论文模板.pdf "$container:/tmp/thesis.pdf"
        docker cp demo/pdfs/small_ocr.pdf "$container:/tmp/scan.pdf"
        docker exec -i "$container" python -u - "$arch" "$version" < docker/verify_auto.py ||
            { docker logs --tail 50 "$container"; exit 1; }
    )
    for arch in amd64 arm64; do
        docker buildx build --platform "linux/$arch" --load -f docker/Dockerfile \
            -t "$image-$arch" .
        verify_auto "$arch"
    done
    # Push the exact images tested above, then publish the multi-arch tag.
    docker push "$image-amd64"
    docker push "$image-arm64"
    docker buildx imagetools create -t "$image" "$image-amd64" "$image-arm64"
    docker buildx imagetools inspect "$image"
fi
if [ "${1:-auto}" != auto ]; then
    docker buildx build --platform linux/amd64 -f docker/DockerfileGPU \
        -t "$repo:${version:?}-gpu" --push .
fi
