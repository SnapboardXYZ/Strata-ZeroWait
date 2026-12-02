#!/usr/bin/env bash
set -euo pipefail

BUILD_DIR="${1:-build-sm70}"

cmake -S engine -B "${BUILD_DIR}" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES="70;86" \
  -DSTRATA_ENABLE_CUDA=ON \
  -DSTRATA_BUILD_INKLING=ON \
  -DSTRATA_BUILD_INKLING2=ON \
  -DSTRATA_NATIVE_EXPERTS=ON \
  -DSTRATA_EXPERIMENTAL_SM60=ON \
  -DSTRATA_GEOMETRY=flash_next \
  -DSTRATA_BUILD_SPLIT=OFF \
  -DSTRATA_BUILD_TESTS=OFF

cmake --build "${BUILD_DIR}" -j"$(nproc)"
mkdir -p terminal/engine-cuda12
cp -f "${BUILD_DIR}/strata" terminal/engine-cuda12/strata
echo "Built Zero-Wait engine -> terminal/engine-cuda12/strata"
