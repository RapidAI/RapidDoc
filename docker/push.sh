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
    # Both Auto tags must resolve to the same tested multi-architecture manifest.
    docker push "$image-amd64"
    docker push "$image-arm64"
    docker buildx imagetools create -t "$image" -t "$repo:latest" "$image-amd64" "$image-arm64"
    manifest_digest() {
        manifest=$(docker buildx imagetools inspect "$1") || return 1
        printf '%s\n' "$manifest" >&2
        printf '%s\n' "$manifest" | awk '
            $1 == "Digest:" { digest = $2 }
            $1 == "Platform:" { platforms[$2] = 1 }
            END {
                if (digest !~ /^sha256:/ || !platforms["linux/amd64"] || !platforms["linux/arm64"]) exit 1
                print digest
            }'
    }
    version_digest=$(manifest_digest "$image")
    latest_digest=$(manifest_digest "$repo:latest")
    if [ "$version_digest" != "$latest_digest" ]; then
        echo "$image and $repo:latest have different manifest digests" >&2
        exit 1
    fi
fi
if [ "${1:-auto}" != auto ]; then
    docker buildx build --platform linux/amd64 -f docker/DockerfileGPU \
        -t "$repo:${version:?}-gpu" --push .
fi
