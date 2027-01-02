#!/usr/bin/env bash
set -euo pipefail

kit=$(dirname "$(realpath "$0")")
source_dir=$(realpath "${1:?pass the cuda-emulator source tree}")
out=$(realpath -m "${2:?pass a fresh results directory}")
if [[ -e "$out" ]]; then
  echo "results directory already exists: $out" >&2
  exit 2
fi
mkdir -p "$out"

cmake -G "Unix Makefiles" -S "$source_dir" -B "$out/build" -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF
cmake --build "$out/build" --parallel 4
cmake --install "$out/build" --prefix "$out/install-prefix"

# Consume only the moved prefix; the original install path must be absent.
mv "$out/install-prefix" "$out/relocated-prefix"
if [[ -e "$out/install-prefix" ]]; then
  echo "original install prefix still exists after relocation" >&2
  exit 1
fi
prefix="$out/relocated-prefix"
installed="$prefix/include/cuda-emulator/include/driver_types.h"
if [[ ! -f "$installed" || ! -f "$prefix/include/cuda-emulator/include/cuda.h" ]]; then
  echo "relocated CUDA headers are missing below: $prefix" >&2
  exit 1
fi

cuda_include=${CUDA13_INCLUDE:-}
if [[ -z "$cuda_include" ]]; then
  for candidate in /usr/local/cuda-13.5/targets/*/include; do
    [[ -f "$candidate/driver_types.h" && -f "$candidate/cuda.h" ]] || continue
    if [[ -n "$cuda_include" ]]; then
      echo "multiple CUDA 13.5 include directories; set CUDA13_INCLUDE" >&2
      exit 2
    fi
    cuda_include=$candidate
  done
fi
if [[ -z "$cuda_include" || ! -f "$cuda_include/driver_types.h" || ! -f "$cuda_include/cuda.h" ]]; then
  echo "pass CUDA13_INCLUDE with the local CUDA 13.5 host headers" >&2
  exit 2
fi

python3 -IB "$kit/check.py" "$prefix" "$cuda_include" "$out"
