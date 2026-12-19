#!/usr/bin/env bash
set -euo pipefail

if (( $# < 3 || $# > 5 )) || [[ ! -f $1 || ! -d $2 ]]; then
    echo "Usage: bash $0 GT.json PREDICTIONS RESULTS [forkserver|spawn] [MATCH_WORKERS]" >&2
    exit 2
fi
mkdir -p -- "$3"
launcher="$(dirname "$(realpath "$0")")/docker_score.py"
exec docker run --rm --entrypoint python --cpus=6 --memory=12g \
    -v "$launcher:/workspace/docker_score.py:ro" \
    -v "$(realpath "$1"):/workspace/gt/OmniDocBench.json:ro" \
    -v "$(realpath "$2"):/workspace/data_md/predictions:ro" \
    -v "$(realpath "$3"):/workspace/result" \
    ghcr.io/zeng-weijun/omnidocbench-eval:repro-ubuntu2204 \
    /workspace/docker_score.py "${4:-forkserver}" "${5:-4}"
