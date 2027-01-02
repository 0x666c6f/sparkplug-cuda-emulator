#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# usage: installed.sh BUILD CONFIG SECTION   Installs the package, builds replay.cpp against it and compares SECTION with gb10.txt.
set -euo pipefail
build=$(realpath "$1")
config=$2
section=$3
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
work=$(mktemp -d)
trap 'cmake -E rm -rf "$work"' EXIT
case "$section" in
  refusals) pattern='^mode [1-5]( out)?:'
    grep -E "$pattern" "$here/gb10.txt" > "$work/expected.txt" ;;
  buffer) pattern='^buffer mode'
    sed -n -E 's/^mode ([0-5]): .*; (buffer [0-9]+ align [0-9]+)$/buffer mode \1: \2/p' "$here/gb10.txt" > "$work/expected.txt" ;;
  isolation) pattern='^host error first'
    sed -n -E 's/^host error first: host error 1 .*; (device peek [0-9]+ last [0-9]+) launch [0-9]+$/host error first: \1/p' "$here/gb10.txt" > "$work/expected.txt" ;;
  *) echo "unknown section $section" >&2; exit 2 ;;
esac
test -s "$work/expected.txt"
prefix="$work/relocated package"
cmake --install "$build" --config "$config" --prefix "$work/staging" > "$work/install.log"
mv "$work/staging" "$prefix"
python3 -IB "$root/tools/check_core.py" --package "$prefix" > /dev/null
archive=$(find "$prefix" -name libcuda_emulator_sim.a -print -quit)
include="$prefix/include/cuda-emulator"
c++ -std=c++17 -I"$include" -I"$include/include" -c "$here/replay.cpp" -o "$work/replay.o"
for symbol in cudaGetParameterBuffer cudaLaunchDevice; do
  nm -u "$work/replay.o" | awk -v sym="$symbol" '$NF == sym { found=1 } END { exit !found }'
done
c++ "$work/replay.o" "$archive" -pthread -o "$work/replay"
"$work/replay" 2> "$work/stderr.txt" | grep -E "$pattern" > "$work/observed.txt"
diff -u "$work/expected.txt" "$work/observed.txt"
grep -Fxq 'cuda-emulator: cudaLaunchDevice: a child grid cannot run while its parent grid runs (cudaErrorNotSupported)' "$work/stderr.txt"
"$work/replay" --wrong 2> /dev/null | grep -E "$pattern" > "$work/wrong.txt" || true
if cmp -s "$work/expected.txt" "$work/wrong.txt"; then
  echo "the wrong control was not detected in $section" >&2
  exit 1
fi
echo "$config $section: $(wc -l < "$work/expected.txt") GB10 lines matched, the wrong control differs"
