#!/usr/bin/env bash
# Optional GPU decoder. CUDA 12, Linux, Ada (RTX 4090) by default.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
out=${1:-"$PWD/librapidformula_cuda.so"}
opts=()
if [[ -n ${CXX:-} ]]; then opts+=(-ccbin "$CXX"); fi
"${NVCC:-nvcc}" "${opts[@]}" -O3 --shared -std=c++17 -Xcompiler=-fPIC \
  -arch="${CUDA_ARCH:-sm_89}" --cudart shared -lcublas "$here/rapidformula_cuda.cu" -o "$out"
printf 'RAPIDDOC_RAPIDFORMULA_CUDA_LIBRARY=%s\n' "$(realpath "$out")"
