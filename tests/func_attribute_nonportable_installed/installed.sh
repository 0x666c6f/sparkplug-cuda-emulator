#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# usage: installed.sh BUILD CONFIG PART   Installs the package to a relocated folder and builds program.cu against it as C++.
#   replay:  its output must equal gb10.txt (GPU gate 2576), and program.cu --wrong must differ.
#   refusal: a cluster of 12 blocks after the attribute is 0 again, which a GB10 refuses with error 912 (gb10-refused.txt), must stop the emulator.
set -euo pipefail
build=$(realpath "$1")
config=$2
part=$3
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
work=$(mktemp -d)
trap 'cmake -E rm -rf "$work"' EXIT
prefix="$work/relocated package"
cmake --install "$build" --config "$config" --prefix "$work/staging" > "$work/install.log"
mv "$work/staging" "$prefix"
python3 -IB "$root/tools/check_core.py" --package "$prefix" > /dev/null
archive=$(find "$prefix" -name libcuda_emulator_sim.a -print -quit)
headers="$prefix/include/cuda-emulator"
c++ -std=c++17 -I"$headers" -I"$headers/include" -x c++ "$here/program.cu" -x none "$archive" -pthread -o "$work/program"
case "$part" in
  replay)
    "$work/program" > "$work/observed.txt"
    diff -u "$here/gb10.txt" "$work/observed.txt"
    "$work/program" --wrong > "$work/wrong.txt"
    if cmp -s "$here/gb10.txt" "$work/wrong.txt"; then echo "the wrong control was not detected" >&2; exit 1; fi
    echo "$config replay: $(wc -l < "$here/gb10.txt") GB10 lines matched, the wrong control differs" ;;
  refusal)
    grep -q '^disallow: error 0, last 0$' "$here/gb10.txt"
    grep -q '^set 0: error 0, last 0, launch 12: error 912,' "$here/gb10-refused.txt"
    if stdbuf -oL "$work/program" refused launch > "$work/out.txt" 2> "$work/err.txt"; then echo "the emulator launched 12 blocks that were not allowed" >&2; exit 1; fi
    grep -F "a larger cluster than the 8 blocks of a portable one" "$work/err.txt" > /dev/null || { cat "$work/err.txt" >&2; exit 1; }
    grep -q '^disallow: error 0, last 0$' "$work/out.txt"
    echo "$config refusal: the emulator stops where a GB10 refuses with 912" ;;
  *) echo "unknown part $part" >&2; exit 2 ;;
esac
