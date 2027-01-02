#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# usage: installed.sh BUILD CONFIG SECTION   The installed runtime's cudaGetLastError, cudaPeekAtLastError, cudaDeviceGetAttribute and cudaGetDeviceProperties
# by CUDA's names, against GB10 records already in the tree.
set -euo pipefail
build=$(realpath "$1")
config=$2
section=$3
here=$(cd "$(dirname "$0")" && pwd)
tests=$(cd "$here/.." && pwd)
work=$(mktemp -d)
trap 'cmake -E rm -rf "$work"' EXIT
prefix="$work/relocated package"
cmake --install "$build" --config "$config" --prefix "$work/staging" > "$work/install.log"
mv "$work/staging" "$prefix"
archive=$(find "$prefix" -name libcuda_emulator_sim.a -print -quit)
include="$prefix/include/cuda-emulator/include"
case "$section" in
  probe)  # the unchanged GB10 probe of tests/device_queries by CUDA's names, and its checker with three seeded faults
    c++ -std=c++17 -DCUDA_EMU_INSTALLED_RUNTIME -I"$include" "$tests/device_queries/probe.cpp" "$archive" -pthread -o "$work/probe"
    python3 -IB "$tests/device_queries/check.py" "$work/probe" ;;
  symbols)  # C linkage: a C object references the four names, and the archive defines them
    cc -std=c11 -Wall -Werror -I"$include" -c "$here/consumer.c" -o "$work/consumer.o"
    for symbol in cudaGetLastError cudaPeekAtLastError cudaDeviceGetAttribute cudaGetDeviceProperties; do
      nm -u "$work/consumer.o" | awk -v sym="$symbol" '$NF == sym { found=1 } END { exit !found }'
      nm --defined-only "$archive" 2>/dev/null | awk -v sym="$symbol" '$2 == "T" && $3 == sym { found=1 } END { exit !found }'
    done
    if nm -u "$work/consumer.o" | grep -q 'cuda_emu_names_'; then echo "the C consumer took the opt-in names" >&2; exit 1; fi
    echo "$config symbols: the four names are referenced by C code and defined by the installed archive" ;;
  layout|errors|last)
    case "$section" in
      layout) pattern='^(layout |totalGlobalMem |sharedMemPerBlock |warpSize |maxGridSize |major |minor |multiProcessorCount |attr (1|10|16) 0 0 )'
        { grep -E "^(layout|totalGlobalMem|sharedMemPerBlock|warpSize|maxGridSize|major|minor|multiProcessorCount) " "$tests/device_queries/gb10.txt"; grep -E '^attr (1|10|16) 0 0 ' "$tests/device_queries/gb10.txt"; } \
          | grep -E "$pattern" > "$work/expected.txt" ;;
      errors) pattern='^(wrong device|wrong attribute|then a device attribute)'
        grep -E "$pattern" "$tests/device_names/gb10.txt" | sort > "$work/expected.txt" ;;  # in the order of consumer.c
      last) pattern='^set device 1:'
        cp "$here/gb10-2405-set-device.txt" "$work/expected.txt" ;;
    esac
    cc -std=c11 -Wall -Werror -I"$include" -c "$here/consumer.c" -o "$work/consumer.o"
    c++ "$work/consumer.o" "$archive" -pthread -o "$work/consumer"
    "$work/consumer" | grep -E "$pattern" | { [[ $section == errors ]] && sort || cat; } > "$work/observed.txt"
    diff -u "$work/expected.txt" "$work/observed.txt"
    "$work/consumer" --wrong | grep -E "$pattern" | { [[ $section == errors ]] && sort || cat; } > "$work/wrong.txt" || true
    if cmp -s "$work/expected.txt" "$work/wrong.txt"; then echo "the wrong control was not detected in $section" >&2; exit 1; fi
    echo "$config $section: $(wc -l < "$work/expected.txt") GB10 lines matched, the wrong control differs" ;;
  *) echo "unknown section $section" >&2; exit 2 ;;
esac
