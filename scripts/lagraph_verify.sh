#!/usr/bin/env bash
# Apply the lagraph verification patch (LG_CHECK_RESULT=1 + ANSWER_DUMP),
# rebuild the 4 benchmark demos, and run graphbench verify --tool lagraph.
# Usage: lagraph_verify.sh <host-id>
set -eu
HOST_ID=$1
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT/deps/lagraph"
if ! grep -q "define LG_CHECK_RESULT 1" src/benchmark/LAGraph_demo.h; then
  echo "applying lagraph-answer-check.patch"
  patch -p1 < ../../patches/lagraph-answer-check.patch
fi
cd build_git
# Drop a stale CMake cache: it encodes the source directory, so a tree that
# was moved to a different location makes the
# build system believe everything is up to date and silently skip the
# rebuild. Reconfigure + incremental build is cheap (only the patched files
# recompile); the GraphBLAS library is reused from deps/graphblas/build.
rm -f CMakeCache.txt
cmake .. -DGRAPHBLAS_INCLUDE_DIR=../../graphblas/Include \
         -DGRAPHBLAS_LIBRARY=../../graphblas/build/libgraphblas.so
cmake --build . --target bfs_demo sssp_demo tc_demo gappagerank_demo -j"$(nproc)"
cd "$ROOT"
python3 -m graphbench verify --host "$HOST_ID" --device host-cpu --tool lagraph --niters 1
